r"""HiQBind yukleyicisi ve kabuk merdiveni tekrarinin dogrulamasi.

Sinanan sey tekrarin SONUCU degil, tekrarin ADIL ve DOGRU kurulup
kurulmadigidir:

1. Suzgecler gercekten istenen satirlari birakiyor mu (Kd/Ki, "=" isareti,
   PDBID basina tek kayit, UniProt zorunlulugu)?
2. Bolme PROTEIN duzeyinde mi, yani bir UniProt kimligi iki bolmede birden
   bulunabiliyor mu?
3. LP-PDBBind kimlikleri gercekten atiliyor mu?
4. Kabuk merdiveni sifir kabukta geometriyi TAMAMEN kaldiriyor mu?
5. Welch testi bes tohumluk ornekte t dagilimini mi kullaniyor, normal
   yaklasikligi mi (bu bir kez yanlis yazildi)?
6. Karar kuralinin dort dali dogru mu?
"""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ensaff import hiqbind, hq_shells          # noqa: E402
from ensaff.ccdyn import counts, featurize, edges_for, fit_predict  # noqa: E402

OK = True


def check(name, cond, extra=""):
    global OK
    print(f"  {'GECTI ' if cond else 'KALDI '} {name}" + (f"  {extra}" if extra else ""))
    OK = OK and bool(cond)


def toy_csv(path):
    rows = []
    def add(pdb, meas, sign, logaff, uni, res, chain="A", lig="LIG"):
        rows.append({"PDBID": pdb, "Resolution": res, "Year": 2010,
                     "Ligand Name": lig, "Ligand Chain": chain,
                     "Ligand Residue Number": 1,
                     "Binding Affinity Measurement": meas,
                     "Binding Affinity Sign": sign,
                     "Binding Affinity Value": 1.0, "Binding Affinity Unit": "uM",
                     "Log Binding Affinity": logaff, "Binding Affinity Source": "MOAD",
                     "Binding Affinity Annotation": "x",
                     "Protein UniProtID": uni, "Protein UniProtName": "N",
                     "Ligand SMILES": "c1ccccc1"})
    add("1aaa", "kd", "=", -7.0, "P1", 1.8)
    add("1aaa", "kd", "=", -7.0, "P1", 2.4, chain="B")      # ayni giris, ikinci zincir
    add("2bbb", "ki", "=", -6.0, "P1", 2.0)
    add("3ccc", "ic50", "=", -8.0, "P2", 1.5)               # olcum turu elenmeli
    add("4ddd", "kd", ">", -5.0, "P2", 1.5)                 # sansurlu, elenmeli
    add("5eee", "kd", "=", -9.0, np.nan, 1.9)               # UniProt yok, elenmeli
    add("6fff", "ki", "=", -6.5, "P3", 1.7)
    add("7ggg", "kd", "=", -7.5, "P4", 1.6)
    add("8hhh", "kd", "=", -5.5, "P5", 1.4)
    pd.DataFrame(rows).to_csv(path, index=False)


print("1) suzgecler")
d = tempfile.mkdtemp()
csv = os.path.join(d, "t.csv")
toy_csv(csv)
sp = hiqbind.load_hiqbind(csv, test_frac=0.25, seed=0)
ids = set(sp["full"]["id"])
check("ic50 elendi", "3ccc" not in ids)
check("sansurlu olcum (>) elendi", "4ddd" not in ids)
check("UniProt'suz kayit elendi", "5eee" not in ids)
check("PDBID basina tek kayit kaldi", list(sp["full"]["id"]).count("1aaa") == 1)
r = sp["full"][sp["full"]["id"] == "1aaa"]
check("tekillestirme en iyi cozunurlugu sectı", float(r["res"].iloc[0]) == 1.8,
      f"res = {float(r['res'].iloc[0])}")
check("pK isareti dogru (-log)", abs(float(r["y"].iloc[0]) - 7.0) < 1e-9,
      f"y = {float(r['y'].iloc[0])}")

print("\n2) bolme protein duzeyinde mi")
inter = set(sp["train"]["seq"]) & set(sp["test"]["seq"])
check("UniProt kesisimi bos", not inter, f"kesisim: {inter or '-'}")
check("hic kompleks kaybolmadi", len(sp["train"]) + len(sp["test"]) == len(sp["full"]))

print("\n3) LP-PDBBind kimlikleri atiliyor mu")
sp2 = hiqbind.load_hiqbind(csv, exclude_ids=["1AAA", "6fff"], test_frac=0.25, seed=0)
ids2 = set(sp2["full"]["id"])
check("buyuk harfli LP kimligi de atildi", "1aaa" not in ids2)
check("kucuk harfli LP kimligi atildi", "6fff" not in ids2)
check("digerleri duruyor", {"2bbb", "7ggg", "8hhh"} <= ids2)

print("\n4) sifir kabuk geometriyi tamamen kaldiriyor mu")
rng = np.random.RandomState(0)
P, N = 7, 5
D = rng.uniform(2.0, 11.0, (P, N)).astype(np.float32)
rc = rng.randint(0, 5, P)
lc = rng.randint(0, 5, N)
f0 = counts(D, rc, lc, edges_for(0))
# sifir kabukta ozellik = iki bilesimin dis carpimi olmali
outer = np.outer(np.bincount(rc, minlength=5), np.bincount(lc, minlength=5)).ravel()
check("sifir kabuk ozellik sayisi 25", f0.size == 25, f"{f0.size}")
check("sifir kabuk = bilesimlerin dis carpimi", np.allclose(f0, outer),
      f"maks fark {np.abs(f0 - outer).max():.3g}")
D2 = D * 1.7 + 0.5                      # geometriyi degistir, bilesimi degistirme
check("geometri degisince sifir kabuk DEGISMIYOR",
      np.allclose(f0, counts(D2, rc, lc, edges_for(0))))
check("geometri degisince bes kabuk DEGISIYOR",
      not np.allclose(counts(D, rc, lc, edges_for(5)), counts(D2, rc, lc, edges_for(5))))
check("bes kabuk ozellik sayisi 125", counts(D, rc, lc, edges_for(5)).size == 125)

print("\n5) Welch testi t dagilimini mi kullaniyor")
a = [1.4606, 1.4612, 1.4598, 1.4621, 1.4633]
b = [1.4854, 1.4861, 1.4842, 1.4849, 1.4866]
t, p, df = _ = hq_shells._welch(a, b)
from scipy import stats                                     # noqa: E402
ref = stats.ttest_ind(b, a, equal_var=False)
check("t degeri scipy ile ayni", abs(t - ref.statistic) < 1e-9, f"t = {t:.2f}")
check("p degeri scipy ile ayni", abs(p - ref.pvalue) < 1e-12, f"p = {p:.2g}")
from math import erfc, sqrt                                 # noqa: E402
check("p, normal yaklasikliktan BUYUK (iyimser degil)", p > erfc(abs(t) / sqrt(2.0)),
      f"t: {p:.2g} / normal: {erfc(abs(t)/sqrt(2.0)):.2g}")
check("serbestlik derecesi 10'un altinda (bes tohum)", df < 10, f"df = {df:.1f}")
t0, p0, _ = hq_shells._welch([1.5] * 3, [1.5] * 3)
check("ayni orneklerde p = 1", p0 == 1.0)

print("\n6) karar kuralinin dort dali")
v1 = hiqbind.compare(0.0251, 0.0118, 0.0390)
v2 = hiqbind.compare(0.0030, -0.0040, 0.0100)
v3 = hiqbind.compare(0.0800, 0.0700, 0.0900)
v4 = hiqbind.compare(0.0200, -0.0100, 0.0500)
check("0'i dislar + referansi icerir -> TEKRARLANDI", v1.startswith("TEKRARLANDI"), v1[:28])
check("0'i icerir + referansi dislar -> TEKRARLANMADI", v2.startswith("TEKRARLANMADI"), v2[:28])
check("0'i dislar + referansi dislar -> BOYUT FARKLI", "BOYUT FARKLI" in v3, v3[:34])
check("ikisini de icerir -> SONUCSUZ", v4.startswith("SONUCSUZ"), v4[:28])

print("\n7) uctan uca: orman kabuk merdiveninde egitilebiliyor mu")
def fake_recs(n, seed):
    r = np.random.RandomState(seed)
    out = []
    for i in range(n):
        P_, N_ = r.randint(20, 40), r.randint(10, 20)
        Dm = r.uniform(2.0, 12.0, (P_, N_)).astype(np.float32)
        out.append({"id": f"c{seed}_{i}", "y": float(r.uniform(3, 11)),
                    "rc": r.randint(0, 5, P_), "lc": r.randint(0, 5, N_),
                    "D": Dm, "Dk": Dm[None], "n_sib": 0, "rmsf": None})
    return out
tr, te = fake_recs(120, 1), fake_recs(40, 2)
sizes = {}
for k in (0, 1, 5):
    Xtr, ytr, _ = featurize(tr, n_shell=k)
    Xte, yte, ite = featurize(te, n_shell=k)
    Pp = fit_predict(Xtr, ytr, {"test": (Xte, yte, ite)}, seeds=(0, 1))["test"]
    sizes[k] = Xtr.shape[1]
    check(f"kabuk {k}: orman egitildi, {Xtr.shape[1]} ozellik, tahmin sekli dogru",
          Pp.shape == (2, len(te)))
check("ozellik sayilari 25 / 25 / 125", [sizes[0], sizes[1], sizes[5]] == [25, 25, 125],
      str([sizes[0], sizes[1], sizes[5]]))

print("\n8) arsiv indeksleme: gercek duzen uzerinde")
# v23'un A bolumu arsivin duzenini kesfedip hata verdi ve duzen soyleymis:
#   <kok>/raw_data_hiq_sm/<pdbid>/<stem>/<stem>_protein.pdb
#   <kok>/raw_data_hiq_sm/<pdbid>/<stem>/<stem>_ligand_refined.sdf
# Burada o duzen taklit edilip indeksleme sinaniyor.
import glob as _glob
aroot, aflat = tempfile.mkdtemp(), tempfile.mkdtemp()
specs = [("10gs","VWW","A","210"), ("1abc","LIG","B","5"), ("2def","XYZ","A","1"),
         ("3ghi","ABC","C","77")]
for pid, lg, ch, rs in specs:
    stem = f"{pid}_{lg}_{ch}_{rs}"
    dd = os.path.join(aroot, "raw_data_hiq_sm", pid, stem); os.makedirs(dd)
    for suf in ("_protein.pdb", "_protein_refined.pdb", "_protein_hetatm.pdb",
                "_hetatm.pdb", "_ligand.pdb", "_ligand_refined.sdf"):
        open(os.path.join(dd, stem + suf), "w").close()
# peptit alt kumesi de olsun; KULLANILMAMALI
pd_ = os.path.join(aroot, "raw_data_hiq_poly", "6ghj", "6ghj_PHE-GLN_B_1-3"); os.makedirs(pd_)
for suf in ("_protein.pdb", "_ligand_refined.sdf"):
    open(os.path.join(pd_, "6ghj_PHE-GLN_B_1-3" + suf), "w").close()

IDX = hiqbind.index_archive(aroot, aflat, min_complexes=4)
check("dort kucuk molekul kompleksi baglandi", len(IDX) == 4, f"{len(IDX)}")
check("peptit alt kumesi DAHIL EDILMEDI", "6ghj" not in set(IDX["pdbid"]),
      f"pdbid'ler: {sorted(IDX['pdbid'])}")
tgt = os.path.realpath(os.path.join(aflat, "10gs_VWW_A_210", "protein.pdb"))
check("protein olarak _protein.pdb secildi (refined/hetatm DEGIL)",
      os.path.basename(tgt) == "10gs_VWW_A_210_protein.pdb", os.path.basename(tgt))
ltg = os.path.realpath(os.path.join(aflat, "10gs_VWW_A_210", "ligand.sdf"))
check("ligand olarak SDF secildi (_ligand.pdb degil)",
      ltg.endswith(".sdf"), os.path.basename(ltg))
PPa = os.path.join(aflat, "{id}", "protein.pdb")
LPa = os.path.join(aflat, "{id}", "ligand.sdf")
check("duz desen hattin bekledigi bicimde cozuluyor",
      os.path.exists(PPa.format(id="1abc_LIG_B_5")) and
      os.path.exists(LPa.format(id="1abc_LIG_B_5")))

print("\n9) meta veri ile arsiv eslestirmesi")
meta = pd.DataFrame([{"id": "10gs", "smiles": "c", "seq": "P1", "y": 6.4, "lig": "VWW", "chain": "A"},
                     {"id": "1abc", "smiles": "c", "seq": "P2", "y": 7.0, "lig": "LIG", "chain": "B"},
                     {"id": "9zzz", "smiles": "c", "seq": "P3", "y": 5.0, "lig": "QQQ", "chain": "A"}])
joined = hiqbind.attach_stems(meta, IDX)
check("arsivde olmayan PDB girisi dusuruldu", "9zzz" not in set(joined["id"]),
      f"{sorted(joined['id'])}")
check("kimlik artik kompleks klasoru (stem)", "10gs_VWW_A_210" in set(joined["id"]))
check("eslesen satir sayisi 2", len(joined) == 2, f"{len(joined)}")
check("kimlikler duz dizinde gercekten var",
      all(os.path.exists(PPa.format(id=i)) for i in joined["id"]))

print("\n" + ("TUM KONTROLLER GECTI" if OK else "BAZI KONTROLLER KALDI"))
sys.exit(0 if OK else 1)
