r"""AYRIM TESTI: aglar geometriyi KULLANAMIYOR mu, INSA EDEMIYOR mu?

Bu calisma su ana kadar sunu gosterdi: uc sinir agi ham koordinatlardan
olculebilir bir sey cikarmiyor, ama ayni mesafe matrisinden kurulmus 125
ozellikli bir orman cikariyor ve agi yeniyor. Geriye tek bir soru kaliyor ve
simdiye kadar hic ayirmadik:

    (A) Sinir ogrenicileri bu geometrik bilgiyi KULLANAMIYOR mu?
    (B) Yoksa kullanabiliyor da koordinatlardan INSA mi edemiyor?

Ayrim testi basit: ormana verdigimiz 125 ozelligin AYNISINI bir sinir agina
elle verelim. Iki okumasi var ve ikisi de gerekli:

  1. DOGRULUK: MLP ormanin seviyesine cikiyor mu?
  2. GEOMETRI KULLANIMI: MLP'nin KENDI kabuk merdiveni (125 ozellik yerine
     25 ozellikli sifir-kabuk surumu) bir fark gosteriyor mu?

Dort sonuc da yorumlanabilir:
  - MLP ormana yetisir VE geometriden yararlanir -> sinir ogrenicileri bu
    bilgiyi kullanabiliyor; basarisizlik KOORDINATLARDAN OZET INSASINDA.
    Iddia "aglar geometriyi kullanmiyor"dan "aglar sinyali tasiyan ozeti
    insa edemiyor"a daralir: daha dar, daha yararli, ve uygulamaciya
    soyleyecek sozu olan bir sonuc.
  - MLP ormana yetisemez VE geometriden yararlanmaz -> sorun ozellik
    insasi degil, ogrenici ailesinin kendisi.
  - Arada kalan iki durum da payi boler ve yine bilgi verir.

ADALET SARTI: "MLP daha kotu" demek, ancak MLP'ye makul bir sans verildiyse
bir sey ifade eder. Bu yuzden yapilandirma DOGRULAMA bolmesinde secilir,
test bolmesinde degil, ve ozellikler olceklenir (orman olceklemeye
duyarsizdir, MLP degildir; olceklemeden kiyaslamak MLP'yi sabote etmek olur).
"""
import json
import os

import numpy as np

from .ccdyn import featurize, fit_predict, paired_bootstrap

# Dogrulama bolmesinde denenen yapilandirmalar. Test bolmesi SECIMDE
# kullanilmaz; yalnizca kazananin bes tohumu test uzerinde raporlanir.
GRID = [
    {"hidden_layer_sizes": (256, 128), "alpha": 1e-4},
    {"hidden_layer_sizes": (256, 128), "alpha": 1e-3},
    {"hidden_layer_sizes": (512, 256), "alpha": 1e-4},
    {"hidden_layer_sizes": (512, 256), "alpha": 1e-3},
    {"hidden_layer_sizes": (256, 128, 64), "alpha": 1e-4},
    {"hidden_layer_sizes": (1024, 512), "alpha": 1e-3},
]


def _rmse(y, p):
    return float(np.sqrt(((p - y) ** 2).mean()))


def _mlp(cfg, seed):
    from sklearn.neural_network import MLPRegressor
    return MLPRegressor(random_state=seed, max_iter=1500, early_stopping=True,
                        n_iter_no_change=20, validation_fraction=0.1,
                        learning_rate_init=1e-3, **cfg)


def _scaled(Xtr, others):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), [sc.transform(X) for X in others]


def select(Xtr, ytr, Xva, yva, grid=GRID, seed=0, log=print):
    """Yapilandirmayi DOGRULAMA bolmesinde secer. Test hic gorulmez."""
    Xs, (Xv,) = _scaled(Xtr, [Xva])
    best, best_rmse = None, float("inf")
    for cfg in grid:
        m = _mlp(cfg, seed).fit(Xs, ytr)
        r = _rmse(yva, m.predict(Xv))
        log(f"    {str(cfg['hidden_layer_sizes']):<18} alpha {cfg['alpha']:<7} "
            f"dogrulama RMSE {r:.4f}")
        if r < best_rmse:
            best, best_rmse = cfg, r
    log(f"    secilen: {best} (dogrulama {best_rmse:.4f})")
    return best, best_rmse


def run(tr_recs, va_recs, te_recs, out, shells=(0, 5), seeds=(0, 1, 2, 3, 4), log=print):
    os.makedirs(out, exist_ok=True)
    res, preds = {}, {}

    for k in shells:
        Xtr, ytr, _ = featurize(tr_recs, n_shell=k)
        Xva, yva, _ = featurize(va_recs, n_shell=k)
        Xte, yte, ite = featurize(te_recs, n_shell=k)
        log(f"\n  --- {k} kabuk, {Xtr.shape[1]} ozellik ---")

        # orman: makaledeki referans kol, ayni ozelliklerle
        Pf = fit_predict(Xtr, ytr, {"test": (Xte, yte, ite)}, seeds=seeds)["test"]
        f_ens, f_per = Pf.mean(0), [_rmse(yte, p) for p in Pf]

        # MLP: yapilandirma dogrulamada secilir, sonra bes tohum
        log("    [MLP yapilandirma secimi, DOGRULAMA bolmesinde]")
        cfg, va_rmse = select(Xtr, ytr, Xva, yva, log=log)
        Xs, (Xt,) = _scaled(Xtr, [Xte])
        Pm = np.stack([_mlp(cfg, s).fit(Xs, ytr).predict(Xt) for s in seeds])
        m_ens, m_per = Pm.mean(0), [_rmse(yte, p) for p in Pm]

        res[k] = {
            "n_feat": int(Xtr.shape[1]),
            "forest": {"ens_rmse": _rmse(yte, f_ens), "seed_mean": float(np.mean(f_per)),
                       "seed_sd": float(np.std(f_per, ddof=1)),
                       "seeds": [float(x) for x in f_per]},
            "mlp": {"ens_rmse": _rmse(yte, m_ens), "seed_mean": float(np.mean(m_per)),
                    "seed_sd": float(np.std(m_per, ddof=1)),
                    "seeds": [float(x) for x in m_per],
                    "config": {kk: (list(v) if isinstance(v, tuple) else v)
                               for kk, v in cfg.items()},
                    "val_rmse": va_rmse},
        }
        preds[k] = {"y": yte, "forest": f_ens, "mlp": m_ens, "ids": ite}
        np.savez(os.path.join(out, f"handoff_shell{k}.npz"),
                 y=yte, forest=f_ens, mlp=m_ens, ids=ite)
        log(f"    orman topluluk {res[k]['forest']['ens_rmse']:.4f} | "
            f"MLP topluluk {res[k]['mlp']['ens_rmse']:.4f}")

    a, b = min(shells), max(shells)
    y = preds[b]["y"]

    # 1) DOGRULUK: MLP ormana yetisiyor mu (tam geometriyle)
    acc = paired_bootstrap(y, preds[b]["forest"], preds[b]["mlp"])   # MLP - orman
    # 2) GEOMETRI KULLANIMI: her ogrenicinin KENDI kabuk merdiveni
    geo_f = paired_bootstrap(y, preds[b]["forest"], preds[a]["forest"])
    geo_m = paired_bootstrap(y, preds[b]["mlp"], preds[a]["mlp"])

    summary = {"shells": {str(k): v for k, v in res.items()},
               "mlp_minus_forest": acc, "geometry_forest": geo_f, "geometry_mlp": geo_m,
               "shell_low": a, "shell_high": b}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    return summary


def verdict(s, log=print):
    acc, gf, gm = s["mlp_minus_forest"], s["geometry_forest"], s["geometry_mlp"]
    hi, lo = s["shell_high"], s["shell_low"]
    log("\n" + "=" * 70)
    log("AYRIM TESTI: kullanamiyor mu, insa edemiyor mu")
    log("=" * 70)
    log(f"  1) DOGRULUK  MLP eksi orman ({hi} kabuk): {acc['diff']:+.4f} pK "
        f"[{acc['ci95'][0]:+.4f}, {acc['ci95'][1]:+.4f}] "
        f"{'ANLAMLI' if acc['significant'] else 'fark yok'}")
    log(f"  2) GEOMETRI  orman, {lo} eksi {hi} kabuk : {gf['diff']:+.4f} pK "
        f"[{gf['ci95'][0]:+.4f}, {gf['ci95'][1]:+.4f}] "
        f"{'ANLAMLI' if gf['significant'] else 'fark yok'}")
    log(f"     GEOMETRI  MLP,   {lo} eksi {hi} kabuk : {gm['diff']:+.4f} pK "
        f"[{gm['ci95'][0]:+.4f}, {gm['ci95'][1]:+.4f}] "
        f"{'ANLAMLI' if gm['significant'] else 'fark yok'}")

    matches = not acc["significant"] or acc["diff"] <= 0
    uses = gm["significant"] and gm["diff"] > 0
    if matches and uses:
        v = ("INSA EDEMIYOR. MLP ozellikler elle verilince ormana yetisiyor ve "
             "geometriden yararlaniyor; yani sinir ogrenicileri bu bilgiyi "
             "KULLANABILIYOR. Basarisizlik koordinatlardan OZET INSASINDA.")
    elif not matches and not uses:
        v = ("KULLANAMIYOR. MLP ozellikler elle verilse bile ne ormana yetisiyor "
             "ne de geometriden yararlaniyor; sorun ozellik insasi degil, "
             "ogrenici ailesinin kendisi.")
    elif matches and not uses:
        v = ("KARISIK: MLP ormanin dogruluguna yetisiyor ama geometriden "
             "yararlanmiyor, yani ayni dogruluga bilesim uzerinden variyor.")
    else:
        v = ("KARISIK: MLP geometriden yararlaniyor ama ormanin dogruluguna "
             "yetisemiyor; pay ikiye bolunuyor.")
    log(f"\n  KARAR: {v}")
    log("=" * 70)
    return v
