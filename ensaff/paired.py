r"""ONGORU SINAMASI: gurultu tabani hipotezinin kendi tahminini test eder.

Makale (Bolum 6.9) sunu one suruyor: uc sinir agi geometriden olculebilir bir
sey kazanmiyor, cunku geometrik sinyalin tamami ~0.0238 pK ve bu, her agin
kendi tohumdan tohuma standart sapmasiyla ayni buyuklukte (cift gosterimde
0.0170, esdegisken agda 0.0183, vokselde 0.0249 pK). Ormanda ise sapma 0.0026,
yani sinyal/gurultu 9.2.

Bu bir hipotez ve test edilebilir bir ONGORU iceriyor: AGIN VARYANSINI
DUSURURSEK, ~0.024 pK'lik sinyal GORUNUR HALE GELMELIDIR. Bu modul tam olarak
o ongoruyu sinar.

Varyans uc kaynaktan azaltilir:

1. ORTAK RASTGELE SAYILAR (common random numbers). Ayni tohumda iki kol da
   ayni baslangic agirliklarindan baslar ve ayni parti sirasini gorur. Daha da
   oteye gidiyoruz: tek bir veri kumesi kuruluyor ve B kolu icin partideki
   `const` bayragi ceviriliyor. Yani iki kol BIREBIR ayni tensorleri goruyor,
   aralarindaki tek fark mesafe degerlerinin silinmesi. Iki kolun gurultusu
   boylece buyuk olcude ortak olur ve FARKTA birbirini goturur.

2. ERKEN DURDURMA YOK. train_one'daki ReduceLROnPlateau + sabir-6 erken durdurma
   her kolu farkli bir devirde kesiyor; bu, olcmek istedigimiz farka karisan bir
   gurultu kaynagi. Burada devir sayisi sabit.

3. AGIRLIK ORTALAMASI (SWA). Son `swa_last` devrin agirliklari ortalaniyor,
   boylece egitimin bittigi noktanin salinimi siliniyor. Agda LayerNorm var,
   BatchNorm yok, bu yuzden ortalama sonrasi istatistik guncellemesi gerekmiyor.

ONCEDEN BELIRLENEN KARAR KURALI (bakiniz prespecification.md):
  d = RMSE(mesafeler sabit) - RMSE(gercek geometri), tohum basina eslesmis.
  d > 0 ise geometri ise yariyor demektir.
    guven araligi 0'i DISLIYOR ve 0.0238'i ICERIYOR -> ongoru dogrulandi
    0'i disliyor, 0.0238'i disliyor               -> geometri kullaniliyor, boyut farkli
    0'i iceriyor, 0.0238'i disliyor               -> ongoru curutuldu
    ikisini de iceriyor                           -> sonucsuz, daha cok tohum gerek
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .equiv import EquivNet, EquivDataset, collate, beta_nll, build_sets
from .evaluate import regression_metrics

# Ormanda olculen geometrik sinyal (v16 kabuk merdiveni, 0 kabuk - 5 kabuk).
# Kural 14: bu sayi makaledeki "shells" tablosundan gelir, burada hesaplanmaz.
PREDICTED = 0.0238


# --------------------------------------------------------------------- yardimci
def _loader(ds, bs, seed, shuffle, workers):
    """Parti sirasini tohuma baglar. Modelin RNG tuketiminden bagimsizdir."""
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=shuffle,
                      generator=g if shuffle else None, num_workers=workers,
                      collate_fn=collate, pin_memory=torch.cuda.is_available())


def _avg_states(states):
    out = copy.deepcopy(states[0])
    for k in out:
        if out[k].is_floating_point():
            out[k] = torch.stack([s[k].float() for s in states]).mean(0).to(out[k].dtype)
    return out


def _run(model, loader, dev, const, opt=None):
    model.train() if opt is not None else model.eval()
    tot, n, P, Y = 0.0, 0, [], []
    for b in loader:
        b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        if const:                      # B kolu: ayni parti, mesafeler silinir
            b["const"] = torch.ones_like(b["const"])
        else:
            b["const"] = torch.zeros_like(b["const"])
        with torch.set_grad_enabled(opt is not None):
            mu, logvar = model(b)
            loss = beta_nll(mu, logvar, b["y"])
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        tot += float(loss) * len(b["y"])
        n += len(b["y"])
        P.append(mu.detach().cpu().numpy())
        Y.append(b["y"].detach().cpu().numpy())
    return tot / max(n, 1), np.concatenate(P), np.concatenate(Y)


# --------------------------------------------------------------------- tek kol
def train_arm(seed, const, tr, va, te, dev, epochs, swa_last, bs, lr, dim, workers):
    """Ogrenme orani programi BELIRLENIMCI olmali.

    equiv.train_one ReduceLROnPlateau kullanir; o program dogrulama RMSE'sine
    bakar, yani iki kolda FARKLI calisir ve eslestirmeyi bozar. Burada bunun
    yerine kosinus sonumlemesi var: yalnizca devir sayisina bagli, iki kolda
    birebir ayni, ve ogrenme oranini dusurmenin faydasini koruyor.
    """
    torch.manual_seed(seed)            # ayni tohum -> ayni baslangic agirliklari
    np.random.seed(seed)
    model = EquivNet(dim=dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ltr = _loader(tr, bs, seed, True, workers)     # ayni tohum -> ayni parti sirasi
    lva = _loader(va, bs, seed, False, workers)
    lte = _loader(te, bs, seed, False, workers)

    tail = []
    for ep in range(epochs):
        t0 = time.time()
        trl, _, _ = _run(model, ltr, dev, const, opt)
        _, vp, vy = _run(model, lva, dev, const)
        vr = float(np.sqrt(((vp - vy) ** 2).mean()))
        if ep >= epochs - swa_last:    # son devirlerin agirliklari ortalanir
            tail.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        cur_lr = opt.param_groups[0]["lr"]
        sch.step()
        print(f"    [tohum {seed} kol {'B(sabit)' if const else 'A(gercek)'}] "
              f"devir {ep + 1}/{epochs} egitim {trl:.4f} dogrulama {vr:.4f} "
              f"lr {cur_lr:.2e} ({time.time() - t0:.0f} sn)", flush=True)

    model.load_state_dict(_avg_states(tail))
    _, p, y = _run(model, lte, dev, const)
    m = regression_metrics(y, p)
    return float(m["rmse"]), p.astype(np.float32), y.astype(np.float32)


# --------------------------------------------------------------------- cift
def run_pairs(seeds, tr, va, te, out, dev, epochs=36, swa_last=10, bs=16, lr=3e-4,
              dim=128, workers=2):
    """Her tohum icin iki kolu da egitir. Yeniden calistirilabilir: bitmis
    tohumlari atlar, boylece Colab oturumu kesilirse kaldigi yerden devam eder."""
    os.makedirs(out, exist_ok=True)
    done = []
    for s in seeds:
        f = os.path.join(out, f"pair_{s}.json")
        if os.path.exists(f):
            print(f"[cift] tohum {s} zaten bitmis, atlaniyor")
            done.append(json.load(open(f)))
            continue
        print(f"\n[cift] tohum {s} basliyor ({len(done)}/{len(seeds)} bitti)")
        t0 = time.time()
        ra, pa, yv = train_arm(s, False, tr, va, te, dev, epochs, swa_last, bs, lr, dim, workers)
        rb, pb, _ = train_arm(s, True, tr, va, te, dev, epochs, swa_last, bs, lr, dim, workers)
        rec = {"seed": s, "rmse_real": ra, "rmse_const": rb, "d": rb - ra,
               "minutes": (time.time() - t0) / 60.0}
        np.savez(os.path.join(out, f"pred_{s}.npz"), y=yv, p_real=pa, p_const=pb)
        json.dump(rec, open(f, "w"), indent=2)
        print(f"[cift] tohum {s}: gercek {ra:.4f}  sabit {rb:.4f}  d = {rec['d']:+.4f} pK "
              f"({rec['minutes']:.0f} dk)")
        done.append(rec)
    return done


# --------------------------------------------------------------------- rapor
def _t_crit(df):
    """%95 iki yanli t, kucuk df icin tablo; scipy'siz calisir."""
    tab = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
           8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
           15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
           24: 2.064, 29: 2.045, 39: 2.023, 59: 2.001}
    if df in tab:
        return tab[df]
    ks = sorted(tab)
    if df < ks[0]:
        return tab[ks[0]]
    if df > ks[-1]:
        return 1.96
    lo = max(k for k in ks if k <= df)
    hi = min(k for k in ks if k >= df)
    if lo == hi:
        return tab[lo]
    w = (df - lo) / (hi - lo)
    return tab[lo] * (1 - w) + tab[hi] * w


def report(out, predicted=PREDICTED):
    recs = [json.load(open(os.path.join(out, f)))
            for f in sorted(os.listdir(out)) if f.startswith("pair_")]
    if len(recs) < 2:
        print("[rapor] en az 2 tohum gerek.")
        return None
    d = np.array([r["d"] for r in recs], dtype=float)
    a = np.array([r["rmse_real"] for r in recs], dtype=float)
    b = np.array([r["rmse_const"] for r in recs], dtype=float)
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    t = _t_crit(n - 1)
    lo, hi = mean - t * se, mean + t * se

    print("\n" + "=" * 68)
    print("ONGORU SINAMASI: gurultu tabani hipotezi")
    print("=" * 68)
    print(f"eslesmis tohum       : {n}")
    print(f"A kolu (gercek)      : {a.mean():.4f} +/- {a.std(ddof=1):.4f} pK")
    print(f"B kolu (sabit)       : {b.mean():.4f} +/- {b.std(ddof=1):.4f} pK")
    # Eslestirmenin ise yarayip yaramadigi: eslesmemis fark sd'si sqrt(sdA^2+sdB^2)'dir,
    # tek bir kolun sd'si DEGILDIR. (Bu satir once yanlis yaziliyordu.)
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    sd_unpaired = float(np.sqrt(sa ** 2 + sb ** 2))
    rho = (sa ** 2 + sb ** 2 - sd ** 2) / (2 * sa * sb) if sa > 0 and sb > 0 else float("nan")
    print(f"eslesmis fark d      : {mean:+.4f} pK")
    print(f"eslesmis sd          : {sd:.4f}")
    print(f"eslesmemis olsaydi   : {sd_unpaired:.4f}  (sqrt(sdA^2+sdB^2))")
    print(f"kollar arasi korelasyon r = {rho:+.3f} -> varyans dususu "
          f"{100 * (1 - sd / sd_unpaired):.0f}%")
    print(f"%95 guven araligi    : [{lo:+.4f}, {hi:+.4f}]")
    print(f"ongorulen deger      : {predicted:+.4f} pK (ormandaki geometrik sinyal)")

    exc0 = not (lo <= 0.0 <= hi)
    incp = lo <= predicted <= hi
    if exc0 and incp:
        verdict = "ONGORU DOGRULANDI: aralik 0'i disliyor ve ongorulen degeri iceriyor."
    elif exc0 and hi < predicted:
        verdict = ("ETKI GERCEK AMA ONGORUDEN KUCUK: aralik 0'i disliyor, ongorulen "
                   "degerin tamami altinda kaliyor.")
    elif exc0 and lo > predicted:
        verdict = ("ETKI ONGORUDEN BUYUK: aralik 0'i disliyor ve ongorulen degerin "
                   "tamami ustunde.")
    elif not incp:
        verdict = "ONGORU CURUTULDU: aralik 0'i iceriyor, ongorulen degeri disliyor."
    else:
        verdict = "SONUCSUZ: aralik hem 0'i hem ongoruyu iceriyor, daha cok tohum gerek."
    print(f"\nKARAR: {verdict}")

    # ESLESMIS tasarim: n = (sd * z / etki)^2. Iki orneklem formulundeki 2 katsayisi
    # buraya girmez; once yanlislikla giriyordu ve gereken n'i iki katina cikariyordu.
    z = 2.8                       # z(0.025) + z(0.20)
    need_pred = int(np.ceil((sd * z / predicted) ** 2)) if sd > 0 else 0
    need_obs = int(np.ceil((sd * z / abs(mean)) ** 2)) if sd > 0 and mean != 0 else 0
    print(f"\nOngorulen {predicted:.4f} etkiyi %80 guc ile ayirmak icin: ~{max(need_pred, 2)} tohum "
          f"(elde {n}) -> ongoru/se = {predicted / se:.2f} sigma")
    print(f"Gozlenen {mean:+.4f} etkiyi %80 guc ile ayirmak icin: ~{max(need_obs, 2)} tohum "
          f"-> gozlenen/se = {mean / se:.2f} sigma")

    # kompleks duzeyinde eslesmis bootstrap, tohumlar havuzlanmis
    P = [np.load(os.path.join(out, f"pred_{r['seed']}.npz")) for r in recs]
    y = P[0]["y"]
    pr = np.mean([p["p_real"] for p in P], axis=0)
    pc = np.mean([p["p_const"] for p in P], axis=0)
    rng = np.random.RandomState(0)
    bs_d = []
    for _ in range(2000):
        i = rng.randint(0, len(y), len(y))
        bs_d.append(np.sqrt(((pc[i] - y[i]) ** 2).mean()) - np.sqrt(((pr[i] - y[i]) ** 2).mean()))
    blo, bhi = np.percentile(bs_d, [2.5, 97.5])
    print(f"\ntopluluk duzeyi (tohumlar havuzlanmis, kompleks bootstrap 2000):")
    print(f"  d = {np.mean(bs_d):+.4f} pK, %95 [{blo:+.4f}, {bhi:+.4f}]")
    print("=" * 68)

    res = {"n": n, "mean_d": mean, "sd_d": sd, "sd_unpaired": sd_unpaired, "rho": float(rho),
           "ci": [lo, hi], "predicted": predicted, "verdict": verdict,
           "need_seeds_predicted": max(need_pred, 2), "need_seeds_observed": max(need_obs, 2),
           "boot_d": float(np.mean(bs_d)), "boot_ci": [float(blo), float(bhi)],
           "rmse_real": float(a.mean()), "rmse_const": float(b.mean())}
    json.dump(res, open(os.path.join(out, "report.json"), "w"), indent=2)
    return res


# --------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description="Gurultu tabani ongorusunun sinanmasi")
    p.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9,10,11")
    p.add_argument("--out", default="runs/paired")
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--swa_last", type=int, default=10)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--splits", default="LP_PDBBind.csv")
    p.add_argument("--clean_level", default="CL1")
    p.add_argument("--protein_pattern", default="pdb/{id}/{id}_protein.pdb")
    p.add_argument("--ligand_pattern", default="pdb/{id}/{id}_ligand.sdf")
    p.add_argument("--cutoff", type=float, default=10.0)
    p.add_argument("--max_res", type=int, default=64)
    p.add_argument("--cache", default="cache_eq")
    p.add_argument("--report_only", action="store_true")
    a = p.parse_args(argv)

    if a.report_only:
        report(a.out)
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[cift] cihaz = {dev}")
    if dev.type != "cuda":
        print("[cift] !! UYARI: GPU yok, bu deney CPU'da makul surede bitmez.")
    # TEK veri kumesi: iki kol da ayni tensorleri gorur, sadece const bayragi degisir
    tr, va, te = build_sets(a, "eq")
    seeds = [int(s) for s in a.seeds.split(",")]
    run_pairs(seeds, tr, va, te, a.out, dev, a.epochs, a.swa_last, a.bs, a.lr,
              a.dim, a.workers)
    report(a.out)


if __name__ == "__main__":
    main()
