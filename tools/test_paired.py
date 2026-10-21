r"""paired.py dogrulamasi.

Sinanan sey ONGORUNUN SONUCU DEGIL, deneyin ADIL olup olmadigidir:

1. Ortak rastgele sayilar gercekten calisiyor mu? Iki kol ayni baslangic
   agirliklarindan mi basliyor ve ayni parti sirasini mi goruyor?
2. Iki kol arasindaki TEK fark const bayragi mi? (Ayni tensorler, silinen
   tek sey mesafe.)
3. Agirlik ortalamasi (SWA) dogru ortalama aliyor mu?
4. Karar kuralinin dort dali da dogru sonucu veriyor mu?

Bu dosya gercek veriyle calismaz; kucuk sentetik bir veri kumesi kullanir.
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ensaff import paired            # noqa: E402
from ensaff.equiv import EquivNet    # noqa: E402

OK = True


def check(name, cond, extra=""):
    global OK
    print(f"  {'GECTI ' if cond else 'KALDI '} {name}" + (f"  {extra}" if extra else ""))
    OK = OK and bool(cond)


class Toy(Dataset):
    """equiv.EquivDataset ile ayni sozlugu uretir, ama sentetik."""

    def __init__(self, n=40, seed=0):
        r = np.random.RandomState(seed)
        self.items = []
        for i in range(n):
            k = r.randint(8, 14)
            self.items.append({
                "id": f"c{i}", "y": np.float32(r.uniform(2, 11)),
                "xyz": r.uniform(-8, 8, (k, 3)).astype(np.float32),
                "cls": r.randint(0, 9, k), "is_lig": (r.rand(k) > 0.6).astype(np.float32),
                "const": False})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


print("1) ortak rastgele sayilar: baslangic agirliklari ayni mi")
torch.manual_seed(7)
w1 = [p.detach().clone() for p in EquivNet(dim=16).parameters()]
torch.manual_seed(7)
w2 = [p.detach().clone() for p in EquivNet(dim=16).parameters()]
check("ayni tohum -> birebir ayni baslangic",
      all(torch.equal(x, y) for x, y in zip(w1, w2)))
torch.manual_seed(8)
w3 = [p.detach().clone() for p in EquivNet(dim=16).parameters()]
check("farkli tohum -> farkli baslangic",
      not all(torch.equal(x, y) for x, y in zip(w1, w3)))

print("\n2) parti sirasi: iki kol ayni sirayi mi goruyor")
ds = Toy(40)
o1 = [b["ids"] for b in paired._loader(ds, 4, 11, True, 0)]
o2 = [b["ids"] for b in paired._loader(ds, 4, 11, True, 0)]
o3 = [b["ids"] for b in paired._loader(ds, 4, 12, True, 0)]
check("ayni tohum -> birebir ayni parti sirasi", o1 == o2)
check("farkli tohum -> farkli parti sirasi", o1 != o3)
# Modelin RNG tuketiminden bagimsiz mi: arada model kurup tekrar deneyelim
torch.manual_seed(99)
_ = EquivNet(dim=16)
o4 = [b["ids"] for b in paired._loader(ds, 4, 11, True, 0)]
check("global RNG oynasa da sira degismiyor (generator'a bagli)", o1 == o4)

print("\n3) iki kol arasindaki tek fark const mu")
dev = torch.device("cpu")
seen = {"A": [], "B": []}
orig_run = paired._run


def spy(model, loader, dev, const, opt=None):
    tag = "B" if const else "A"
    for b in loader:
        rec = {k: (v.clone() if torch.is_tensor(v) else list(v)) for k, v in b.items()}
        seen[tag].append(rec)
    return orig_run(model, loader, dev, const, opt)


paired._run = spy
for const in (False, True):
    torch.manual_seed(3)
    m = EquivNet(dim=16)
    paired._run(m, paired._loader(ds, 4, 3, True, 0), dev, const)
paired._run = orig_run

same_keys = seen["A"][0].keys() == seen["B"][0].keys()
diffs = set()
for ba, bb in zip(seen["A"], seen["B"]):
    for k in ba:
        if k == "const":
            continue
        same = (ba[k] == bb[k]) if not torch.is_tensor(ba[k]) else torch.equal(ba[k], bb[k])
        if not same:
            diffs.add(k)
check("partilerin anahtarlari ayni", same_keys)
check("const disinda HICBIR alan farkli degil", not diffs, f"farklilar: {diffs or '-'}")

print("\n4) const bayragi modelin ciktisini gercekten degistiriyor mu")
torch.manual_seed(5)
m = EquivNet(dim=16).eval()
b = next(iter(paired._loader(ds, 8, 5, False, 0)))
with torch.no_grad():
    b["const"] = torch.zeros_like(b["const"])
    muA, _ = m(b)
    b["const"] = torch.ones_like(b["const"])
    muB, _ = m(b)
check("mesafe silinince cikti degisiyor", not torch.allclose(muA, muB, atol=1e-6),
      f"ortalama |fark| = {float((muA - muB).abs().mean()):.4f}")

print("\n5) agirlik ortalamasi dogru mu")
s1 = {"w": torch.tensor([0.0, 2.0]), "i": torch.tensor([1])}
s2 = {"w": torch.tensor([2.0, 4.0]), "i": torch.tensor([3])}
av = paired._avg_states([s1, s2])
check("kayan noktali alanlar ortalaniyor", torch.allclose(av["w"], torch.tensor([1.0, 3.0])))
check("tam sayi alanlari bozulmuyor", av["i"].dtype == torch.int64)

print("\n6) karar kuralinin dort dali")


def verdict_for(ds_vals):
    d = tempfile.mkdtemp()
    for i, v in enumerate(ds_vals):
        json.dump({"seed": i, "rmse_real": 1.5, "rmse_const": 1.5 + v, "d": v},
                  open(os.path.join(d, f"pair_{i}.json"), "w"))
        np.savez(os.path.join(d, f"pred_{i}.npz"), y=np.zeros(5, np.float32),
                 p_real=np.zeros(5, np.float32), p_const=np.zeros(5, np.float32))
    import io
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        r = paired.report(d)
    return r["verdict"].split(":")[0]


def centred(target, sd, n, seed):
    """Ornek ortalamasi tam olarak target olan n deger: test belirlenimci olsun."""
    v = np.random.RandomState(seed).normal(0, sd, n)
    return list(target + v - v.mean())

v_conf = verdict_for(centred(0.0238, 0.004, 8, 1))
v_ref = verdict_for(centred(0.0000, 0.004, 8, 2))
v_big = verdict_for(centred(0.0800, 0.004, 8, 3))
v_sml = verdict_for(centred(0.0040, 0.0008, 8, 4))
v_inc = verdict_for(centred(0.0120, 0.030, 4, 5))
check("0.0238 civarinda dar -> DOGRULANDI", v_conf == "ONGORU DOGRULANDI", v_conf)
check("0 civarinda, 0'i iceren aralik -> CURUTULDU", v_ref == "ONGORU CURUTULDU", v_ref)
check("0.080 dar -> ONGORUDEN BUYUK", v_big == "ETKI ONGORUDEN BUYUK", v_big)
check("0.004 dar, 0'i dislayan -> ONGORUDEN KUCUK", v_sml == "ETKI GERCEK AMA ONGORUDEN KUCUK", v_sml)
check("genis aralik -> SONUCSUZ", v_inc == "SONUCSUZ", v_inc)

print("\n7) eslestirme gercekten varyans dusuruyor mu (sentetik kanit)")
# Ortak tohum gurultusu c_s, kola ozgu gurultu e; gercek etki 0.024
r2 = np.random.RandomState(1)
c = r2.normal(0, 0.018, 500)                      # tohumun ortak gurultusu
A = 1.55 + c + r2.normal(0, 0.004, 500)
B = 1.55 + c + r2.normal(0, 0.004, 500) + 0.024
unpaired = np.sqrt(A.std(ddof=1) ** 2 + B.std(ddof=1) ** 2)   # DOGRU karsilastirma
check("eslesmis sd, ESLESMEMIS fark sd'sinden cok kucuk",
      (B - A).std(ddof=1) < 0.5 * unpaired,
      f"eslesmis {(B - A).std(ddof=1):.4f} / eslesmemis {unpaired:.4f}")

print("\n8) gerileme testi: raporun iki eski kusuru geri gelmesin")
# (a) 'eslesmemis olsaydi' tek kolun sd'si DEGIL, sqrt(sdA^2+sdB^2) olmali
# (b) gereken tohum sayisi ESLESMIS formulle hesaplanmali (2 katsayisi yok)
# Gercek kosudan gelen degerlerle: sdA=0.0219 sdB=0.0304 sdD=0.0218 n=12 d=0.0106
import contextlib, io, tempfile, json as _json
dd = tempfile.mkdtemp()
rs = np.random.RandomState(7)
# istenen sdA/sdB/sdD/ortalamayi tam tutturan 12 cift kur
cs = rs.normal(0, 1, 12); cs = (cs - cs.mean()) / cs.std(ddof=1)
es = rs.normal(0, 1, 12); es = (es - es.mean()) / es.std(ddof=1)
es = es - es.dot(cs) / cs.dot(cs) * cs                      # cs'ye dik yap
es = (es - es.mean()) / es.std(ddof=1)
rho_t = 0.697
Aa = 1.5813 + 0.0219 * cs
Bb = 1.5919 + 0.0304 * (rho_t * cs + np.sqrt(1 - rho_t ** 2) * es)
for i, (x, y) in enumerate(zip(Aa, Bb)):
    _json.dump({"seed": i, "rmse_real": float(x), "rmse_const": float(y), "d": float(y - x)},
               open(os.path.join(dd, f"pair_{i}.json"), "w"))
    np.savez(os.path.join(dd, f"pred_{i}.npz"), y=np.zeros(5, np.float32),
             p_real=np.zeros(5, np.float32), p_const=np.zeros(5, np.float32))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rr = paired.report(dd)
out = buf.getvalue()
check("rapor 'eslesmemis olsaydi' satirini sqrt(sdA^2+sdB^2) ile yaziyor",
      abs(rr["sd_unpaired"] - np.sqrt(Aa.std(ddof=1) ** 2 + Bb.std(ddof=1) ** 2)) < 1e-9,
      f"{rr['sd_unpaired']:.4f}")
check("rapor kollar arasi korelasyonu veriyor ve pozitif",
      0.5 < rr["rho"] < 0.9, f"r = {rr['rho']:.3f}")
need_paired = int(np.ceil((rr["sd_d"] * 2.8 / rr["predicted"]) ** 2))
check("gereken tohum ESLESMIS formulle (iki orneklem 2 katsayisi yok)",
      rr["need_seeds_predicted"] == max(need_paired, 2),
      f"{rr['need_seeds_predicted']} (eslesmis {need_paired}, iki orneklem {2 * need_paired})")
check("gozlenen etki icin de ayri bir n veriliyor", rr["need_seeds_observed"] > rr["need_seeds_predicted"],
      f"gozlenen icin {rr['need_seeds_observed']}, ongoru icin {rr['need_seeds_predicted']}")

print("\n" + ("TUM KONTROLLER GECTI" if OK else "BAZI KONTROLLER KALDI"))
sys.exit(0 if OK else 1)
