r"""handoff.py dogrulamasi.

Sinanan sey deneyin SONUCU degil, ADIL olup olmadigidir:

1. Yapilandirma secimi DOGRULAMA bolmesinde mi yapiliyor, test gorulmuyor mu?
2. Ozellikler olcekleniyor mu? (Olceksiz MLP sabote edilmis olur; orman
   olceklemeye duyarsiz oldugu icin karsilastirma adaletsiz olurdu.)
3. Olcekleyici YALNIZCA egitimde mi uyduruluyor? (Testte de uydurulursa
   test bilgisi egitime sizar.)
4. Iki ogrenici AYNI ozellikleri ve AYNI kompleksleri mi goruyor?
5. Karar kuralinin dort dali dogru mu?
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ensaff import handoff            # noqa: E402

OK = True


def check(name, cond, extra=""):
    global OK
    print(f"  {'GECTI ' if cond else 'KALDI '} {name}" + (f"  {extra}" if extra else ""))
    OK = OK and bool(cond)


def recs(n, seed, signal=True):
    """build_records ciktisiyla ayni sekilde kayitlar.

    DIKKAT: ilk surumde etiket (D < 4).sum() idi, yani YAKIN CIFT SAYISI.
    O sayi kabaca cep boyutu carpi ligand boyutudur ve sifir kabuk ozellikleri
    (iki bilesimin dis carpimi) onu zaten biliyor; yani "geometri sinyali"
    diye ektigim sey bilesimle karisikti ve sifir kabuk modeli onu tam olarak
    yakaliyordu. Tam da bu makalenin uyardigi hata.

    Dogrusu: etiket yakin ciftlerin ORANINA baglanir ve her kompleks kendi
    sikiligini alir. Oran, cep ve ligand boyutundan bagimsizdir, yani
    bilesimden okunamaz; yalnizca mesafe dagilimindan okunur.
    """
    r = np.random.RandomState(seed)
    out = []
    for i in range(n):
        P_, N_ = r.randint(18, 34), r.randint(9, 18)
        tight = r.uniform(0.6, 3.0)                 # komplekse ozgu sikilik
        D = (2.0 + 10.0 * r.beta(tight, 2.0, size=(P_, N_))).astype(np.float32)
        rc, lc = r.randint(0, 5, P_), r.randint(0, 5, N_)
        frac = float((D < 4.0).mean())              # boyuttan BAGIMSIZ
        y = 6.0 + (6.0 * frac if signal else 0.0) + r.normal(0, 0.4)
        out.append({"id": f"c{seed}_{i}", "y": float(y), "rc": rc, "lc": lc,
                    "D": D, "Dk": D[None], "n_sib": 0, "rmsf": None})
    return out


print("1) olcekleyici yalnizca egitimde mi uyduruluyor")
Xtr = np.array([[0.0, 10.0], [2.0, 20.0], [4.0, 30.0]])
Xte = np.array([[100.0, 1000.0]])
Xs, (Xt,) = handoff._scaled(Xtr, [Xte])
check("egitim ortalamasi ~0, sd ~1", abs(Xs.mean()) < 1e-9 and abs(Xs.std() - 1) < 0.2,
      f"ort {Xs.mean():.2e}, sd {Xs.std():.3f}")
check("test, EGITIM istatistigiyle donusturulmus (kendi ortalamasina cekilmemis)",
      abs(Xt.mean()) > 10, f"test ort {Xt.mean():.1f}")

print("\n2) yapilandirma secimi dogrulamada, test gorulmuyor")
tr, va, te = recs(160, 1), recs(70, 2), recs(70, 3)
seen = {}
orig = handoff._mlp
def spy(cfg, seed):
    seen.setdefault("cfgs", []).append(tuple(cfg["hidden_layer_sizes"]))
    return orig(cfg, seed)
handoff._mlp = spy
from ensaff.ccdyn import featurize            # noqa: E402
Xa, ya, _ = featurize(tr, n_shell=5)
Xb, yb, _ = featurize(va, n_shell=5)
small = handoff.GRID[:2]
cfg, vr = handoff.select(Xa, ya, Xb, yb, grid=small, log=lambda *a, **k: None)
handoff._mlp = orig
check("grid'deki her yapilandirma denendi", len(seen["cfgs"]) == len(small),
      f"{len(seen['cfgs'])} uyum")
check("secim bir yapilandirma dondurdu", cfg in small)
check("secim dogrulama RMSE'sine dayaniyor", np.isfinite(vr), f"{vr:.4f}")

print("\n3) iki ogrenici ayni ozellikleri goruyor mu")
d = tempfile.mkdtemp()
handoff.GRID = handoff.GRID[:1]          # test hizli olsun; amac sonuc degil, veri yolu
s = handoff.run(tr, va, te, d, shells=(0, 5), seeds=(0, 1), log=lambda *a, **k: None)
check("sifir kabuk 25, bes kabuk 125 ozellik",
      s["shells"]["0"]["n_feat"] == 25 and s["shells"]["5"]["n_feat"] == 125)
z0 = np.load(os.path.join(d, "handoff_shell0.npz"))
z5 = np.load(os.path.join(d, "handoff_shell5.npz"))
check("iki ogrenici ayni kompleksler uzerinde", list(z5["ids"]) == list(z0["ids"]))
check("ayni y vektoru", np.allclose(z5["y"], z0["y"]))
check("orman ve MLP tahminleri ayni uzunlukta", len(z5["forest"]) == len(z5["mlp"]))
check("ozet dosyasi yazildi", os.path.exists(os.path.join(d, "summary.json")))

print("\n4) sinyal tasiniyor mu: ozellik yolu + orman (MLP'siz, hizli)")
# NOT: bu iki kontrol once 220 ornekle kurulmustu ve kaldi. Kusur kodda
# degildi: 220 ornekle 125 ozellikli bir model asiri ogrenir ve sonuc
# ektigimiz sinyali degil asiri ogrenme gurultusunu olcer. Ogrenici
# karsilastirmasi degil, OZELLIK YOLUNUN sinyali tasiyip tasimadigi
# sinaniyor; o yuzden burada yalnizca orman var ve ornek buyuk.
from ensaff.ccdyn import fit_predict as _fp                    # noqa: E402

def forest_gap(n_tr, n_te, seed, signal):
    tr_, te_ = recs(n_tr, seed, signal), recs(n_te, seed + 100, signal)
    g = {}
    for k in (0, 5):
        Xa, ya, _ = featurize(tr_, n_shell=k)
        Xb, yb, ib = featurize(te_, n_shell=k)
        P = _fp(Xa, ya, {"test": (Xb, yb, ib)}, seeds=(0, 1, 2))["test"]
        g[k] = (P.mean(0), yb)
    y = g[5][1]
    from ensaff.ccdyn import paired_bootstrap as _pb
    return _pb(y, g[5][0], g[0][0])          # sifir kabuk eksi bes kabuk

gs = forest_gap(1500, 500, 21, True)
check("sinyal VARKEN sifir kabuk anlamli sekilde daha kotu",
      gs["diff"] > 0 and gs["significant"],
      f"{gs['diff']:+.4f} [{gs['ci95'][0]:+.4f}, {gs['ci95'][1]:+.4f}]")

print("\n5) sinyal YOKKEN etki kayboluyor mu")
gn = forest_gap(1500, 500, 31, False)
check("sinyal yokken etki sifirdan ayrilamiyor veya cok kucuk",
      (not gn["significant"]) or abs(gn["diff"]) < 0.25 * gs["diff"],
      f"{gn['diff']:+.4f} [{gn['ci95'][0]:+.4f}, {gn['ci95'][1]:+.4f}]  "
      f"(sinyalli {gs['diff']:+.4f})")

print("\n6) karar kuralinin dort dali")
def mk(acc, accsig, gm_, gmsig):
    return {"mlp_minus_forest": {"diff": acc, "ci95": [acc-0.01, acc+0.01], "significant": accsig},
            "geometry_forest": {"diff": 0.024, "ci95": [0.01, 0.04], "significant": True},
            "geometry_mlp": {"diff": gm_, "ci95": [gm_-0.005, gm_+0.005], "significant": gmsig},
            "shell_high": 5, "shell_low": 0}
q = lambda *a: handoff.verdict(mk(*a), log=lambda *x, **k: None)
check("yetisir + yararlanir -> INSA EDEMIYOR", q(0.000, False, 0.024, True).startswith("INSA"))
check("yetisemez + yararlanmaz -> KULLANAMIYOR", q(0.040, True, 0.001, False).startswith("KULLANAMIYOR"))
check("yetisir + yararlanmaz -> KARISIK", q(0.000, False, 0.001, False).startswith("KARISIK"))
check("yetisemez + yararlanir -> KARISIK", q(0.040, True, 0.024, True).startswith("KARISIK"))

print("\n" + ("TUM KONTROLLER GECTI" if OK else "BAZI KONTROLLER KALDI"))
sys.exit(0 if OK else 1)
