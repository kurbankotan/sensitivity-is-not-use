# =====================================================================
# 7/12 BOLME + GRAF URETIMI | Donanim: CPU, High-RAM onerilir | Sure: 45-90 dk
# Bolmeyi KENDI KURAR: LP-PDBBind CSV'sini indirir ve makaledeki ayni
# suzgecleri uygular (CL1, kovalent olanlar atilir, val dengeleme satirlari
# atilir). Elinizde hazir lp_cl1_splits.json varsa o kullanilir.
# Kesilirse: tamamlanmis .pkl dosyalari atlanir, yeniden calistirin.
# =====================================================================
import os, sys, json, pickle, importlib
sys.path.insert(0, "/content/aevx_run/aevx")
os.chdir("/content/AEV-PLIG")          # AEV-PLIG goreli yol okuyor
import featurize; importlib.reload(featurize)

WORK, STRUCT, REPO = "/content/aevx_run", "/content/pdbstruct", "/content/AEV-PLIG"
GRAPH_DIR = os.path.join(WORK, "graphs"); os.makedirs(GRAPH_DIR, exist_ok=True)
DRIVE_ROOT = "/content/drive/MyDrive/EnsAff"
SPLIT_JSON = os.path.join(DRIVE_ROOT, "lp_cl1_splits.json")

LP_URL = ("https://raw.githubusercontent.com/THGLab/LP-PDBBind/master/"
          "dataset/LP_PDBBind.csv")


def build_splits(clean_level="CL1", drop_covalent=True):
    # v23'teki ensaff.data.load_lp_pdbbind ile AYNI suzgecler.
    # Bolmeler orada train/val/test diye adlanir; burada val -> valid.
    import pandas as pd, urllib.request
    csv = "/content/LP_PDBBind.csv"
    if not os.path.exists(csv):
        print("[bolme] LP_PDBBind.csv indiriliyor...")
        urllib.request.urlretrieve(LP_URL, csv)
    d = pd.read_csv(csv).rename(columns={"Unnamed: 0": "id", "value": "y"})
    if clean_level:
        d = d[d[clean_level].astype(bool)]
    if drop_covalent:
        d = d[~d["covalent"].astype(bool)]
    d = d[~((d["new_split"] == "val") & d["remove_for_balancing_val"].astype(bool))]
    d = d.dropna(subset=["smiles", "seq", "y"])
    name = {"train": "train", "val": "valid", "test": "test"}
    out = {"labels": {}}
    for src, dst in name.items():
        sub = d[d["new_split"] == src]
        out[dst] = [str(i) for i in sub["id"]]
        out["labels"].update({str(r.id): float(r.y) for r in sub.itertuples()})
    return out


if os.path.exists(SPLIT_JSON):
    S = json.load(open(SPLIT_JSON))
    print("[bolme] hazir dosya kullaniliyor:", SPLIT_JSON)
else:
    S = build_splits()
    if os.path.isdir(DRIVE_ROOT):
        json.dump(S, open(SPLIT_JSON, "w"))
        print("[bolme] Drive'a yazildi:", SPLIT_JSON)

splits = {k: S[k] for k in ("train", "valid", "test")}
labels = {k: float(v) for k, v in S["labels"].items()}

# Makaledeki sayilarla karsilastir: bir sapma varsa hemen gorulsun.
BEKLENEN = {"train": 7393, "valid": 1370, "test": 4250}
print(f"[bolme] egitim={len(splits['train'])} dogrulama={len(splits['valid'])} "
      f"test={len(splits['test'])}")
for k, n in BEKLENEN.items():
    got = len(splits[k])
    print(f"   {k:6s} beklenen {n:5d}  bulunan {got:5d}  "
          f"{'TAMAM' if got == n else 'SAPMA VAR -- durun, bolme makaleyle ayni degil'}")

all_ids = [i for k in ("train", "valid", "test") for i in splits[k]]

# Yapilar YALNIZCA kurulacak bir kol varsa gerekir. Uc .pkl de hazirsa
# (1. adim Drive'dan geri yuklediyse) diskte yapi olup olmamasi onemsizdir.
NEED = [a for a in ("full", "far", "mismatch")
        if not os.path.exists(os.path.join(GRAPH_DIR, f"{a}.pkl"))]
if NEED:
    have = sum(os.path.exists(os.path.join(STRUCT, i, "ligand.sdf"))
               for i in all_ids)
    print(f"[yapi] {len(all_ids)} kimlikten {have} tanesinin yapisi diskte "
          f"({100.0 * have / max(1, len(all_ids)):.1f}%)  "
          f"kurulacak kol: {', '.join(NEED)}")
    if 0 < have < 0.9 * len(all_ids):
        print("[yapi] UYARI: yapilarin onemli bir kismi eksik. 2. adimi tekrar "
              "calistirmak indirilemeyenleri yeniden dener.")
    if have == 0:
        raise FileNotFoundError(
            f"{', '.join(NEED)} kolu icin graf uretmek gerekiyor ama diskte "
            "hic yapi yok. 2. adimi calistirin; Drive'da pdbstruct.tar varsa "
            "oradan acar, yoksa RCSB'den indirir.")
else:
    print("[graf] uc .pkl de hazir; yapi onbellegine gerek yok, dogrudan "
          "yukleniyor.")

# Kollar sirayla kurulur. Bir kolun ilk 50 kompleksi de basarisiz olursa
# featurize.build calistirmayi orada durdurur ve sebebi yazar; saatlerce
# bekleyip sifir graf gormek yerine hemen gorunur.
for arm in ("full", "far", "mismatch"):
    out = os.path.join(GRAPH_DIR, f"{arm}.pkl")
    if os.path.exists(out):
        print(f"[{arm}] zaten var, atlaniyor"); continue
    graphs, _ = featurize.build(all_ids, STRUCT, REPO, intervention=arm,
                                seed=0, out=out)
    if not graphs:
        raise RuntimeError(f"[{arm}] hic graf uretilemedi; yukaridaki sebep "
                           "dokumune bakin.")

# Graflari Drive'a yedekle: bu adim 45-90 dakika suruyor ve oturum her
# koptugunda yeniden kosulmasinin anlami yok. Yedek varsa 1. adim onu geri
# yukler ve 2-3. adimlar tamamen atlanir.
GRAPH_TAR = os.path.join(DRIVE_ROOT, "graphs.tar")
if os.path.isdir(DRIVE_ROOT) and not os.path.exists(GRAPH_TAR):
    import subprocess
    tmp = GRAPH_TAR + ".yeni"
    print("[graf] graphs.tar Drive'a yaziliyor (birkac dakika, ~3-4 GB)...")
    r = subprocess.run(f"tar -cf {tmp} -C {WORK} graphs", shell=True)
    if r.returncode == 0:
        subprocess.run(f"mv -f {tmp} {GRAPH_TAR}", shell=True)
        print("[graf] yedeklendi:", GRAPH_TAR)
    else:
        subprocess.run(f"rm -f {tmp}", shell=True)
        print("[graf] UYARI: yedek alinamadi (muhtemelen Drive'da yer yok).")

G = {}
for arm in ("full", "far", "mismatch"):
    with open(os.path.join(GRAPH_DIR, f"{arm}.pkl"), "rb") as fh:
        G[arm] = pickle.load(fh)["graphs"]
    print(f"[{arm}] {len(G[arm])} graf")

# --- UC KOLU AYNI KOMPLEKSLERE INDIR -------------------------------------
# Esli tasarimin sarti budur: bir kompleks uc kolun hepsinde yoksa hicbirinde
# kullanilmamalidir. Aksi halde "aradaki fark" kismen farkli komplekslerden
# gelir. Kalan sayilar makalede oldugu gibi raporlanacak.
common = set(G["full"]) & set(G["far"]) & set(G["mismatch"])
for arm in G:
    G[arm] = {k: v for k, v in G[arm].items() if k in common}
splits = {k: [i for i in v if i in common] for k, v in splits.items()}
print(f"[ortak] uc kolda da bulunan kompleks: {len(common)}/{len(all_ids)}")
print(f"[ortak] egitim={len(splits['train'])} dogrulama={len(splits['valid'])} "
      f"test={len(splits['test'])}  <-- makalede BU sayilar raporlanacak")

# --- SAGLAMA: mudahale gercekten istenen seyi yapti mi? -------------------
# AEV duzeni: 22 tur kanali x 16 radyal kabuk = 352 sutun.
# AEV-PLIG'in torchani_mod'undaki trim_neighbor_pairs YALNIZCA
# ligand<->protein ciftlerini tutuyor; ligand ici ciftler atiliyor. Oyleyse
# protein hic yokken AEV blogu TAM OLARAK sifir olmalidir. far kolu bu
# yuzden modeli "sadece ligand grafi" durumuna indirger. Bu, mudahalenin
# tanimini dogrudan sinar; yazdirmakla birakmak yerine durduruyoruz.
import numpy as np
N_SHELL = 16
probe_ids = [k for k in list(G["full"])[:200]]
for arm in ("full", "far", "mismatch"):
    cols = np.zeros(featurize.N_AEV, dtype=bool)
    dims = set()
    for k in probe_ids:
        g = G[arm].get(k)
        if g is None:
            continue
        x = np.asarray(g[1], dtype=float)
        dims.add(x.shape[1])
        cols |= (x[:, featurize.AEV_SLICE] != 0).any(0)
    nz = int(cols.sum())
    print(f"  {arm:9s} dugum boyutu {sorted(dims)}  sifir olmayan AEV sutunu {nz}")
    assert dims, (
        f"{arm} kolunda hic graf yok. Yukaridaki sebep dokumune bakin; "
        "once o hatayi duzeltmek gerekir.")
    assert dims == {featurize.N_NODE_FEATS}, (
        f"{arm}: dugum boyutu {sorted(dims)}, beklenen "
        f"{featurize.N_NODE_FEATS} (15 ligand ozniteligi + 352 AEV)")
    if arm == "far":
        assert nz == 0, (
            f"far kolunda {nz} sutun dolu; sifir olmaliydi. Protein "
            "atomlari AEV'ye hala katki veriyor demektir.")
    else:
        assert nz > N_SHELL, (
            f"{arm} kolunda yalnizca {nz} sutun dolu; protein katkisi "
            "kaybolmus gorunuyor.")
print("[saglama] mudahaleler tanimladiklari seyi yapiyor")

# --- POZITIF KONTROL KOLU: ligzero -------------------------------------
# Simdiye kadarki her kol "etki kucuk" dedi. Hakem hakli olarak soracak:
# bu alet buyuk bir etkiyi gorebiliyor mu? Bu kol onu sinar ve `far`in
# tam aynasidir: orada 352 AEV sutunu (protein cevresi) sifirlaniyordu,
# burada 15 ligand betimleyicisi sifirlaniyor. Kenarlar, yani ligandin
# bag yapisi, degismiyor.
#
# full.pkl TAZE okunuyor; bellekteki G["full"] kopyalanmiyor ki yanlislikla
# bozulmasin. Bozulursa butun kiyas sessizce gecersiz olurdu.
N_LIG = featurize.N_LIGAND_FEATS          # 15
with open(os.path.join(GRAPH_DIR, "full.pkl"), "rb") as fh:
    _raw = pickle.load(fh)["graphs"]
Gz = {}
for pid in common:
    n, feats, ei, ea = _raw[pid]
    f2 = [np.asarray(v, dtype=float).copy() for v in feats]
    for v in f2:
        v[:N_LIG] = 0.0
    Gz[pid] = (n, f2, ei, ea)
del _raw
G["ligzero"] = Gz
print(f"[ligzero] pozitif kontrol kolu kuruldu: {len(Gz)} graf")

_zer = np.zeros(N_LIG, dtype=bool); _aev_ok = True; _full_ok = True
for k in probe_ids:
    xz = np.asarray(G["ligzero"][k][1], dtype=float)
    xf = np.asarray(G["full"][k][1], dtype=float)
    _zer |= (xz[:, :N_LIG] != 0).any(0)
    _aev_ok &= np.allclose(xz[:, featurize.AEV_SLICE], xf[:, featurize.AEV_SLICE])
    _full_ok &= bool((xf[:, :N_LIG] != 0).any())
assert not _zer.any(), "ligzero kolunda ligand sutunlari sifirlanmamis"
assert _aev_ok, "ligzero kolunda AEV blogu da degismis; mudahale temiz degil"
assert _full_ok, "G['full'] bozulmus: ligand sutunlari sifirlanmis"
print("[saglama] ligzero: 15 ligand sutunu sifir, 352 AEV sutunu degismemis, "
      "full kolu saglam")
