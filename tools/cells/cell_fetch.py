# =====================================================================
# ADIM X/Y YAPI ONBELLEGI | Donanim: CPU | Sure: 45-90 dk (ilk kez)
#
# LP-PDBBind yalnizca ustveri dagitiyor; 3B dosyalar normalde PDBbind
# kaydi ister. Ayni yapilar RCSB'de PDB kimligiyle acik, bu yuzden
# buradan indirilip iki dosya uretiliyor:
#     <out>/<id>/protein.pdb    standart kalinti ATOM kayitlari
#     <out>/<id>/ligand.sdf     bagli ligand, bag duzenleri SMILES'tan
#
# Hangi HETATM grubunun ligand oldugu, agir atom sayisinin LP-PDBBind
# SMILES'iyle eslestirilmesiyle seciliyor (v23'teki ayni yontem).
#
# DISK: tam zincirli protein dosyalari yer kaplar, 10-20 GB bekleyin.
# Bu hucre kaldigi yerden devam eder: var olan klasorler atlanir.
# Bitince pdbstruct.tar olarak Drive'a yazilir, bir daha indirmezsiniz.
# =====================================================================
import os, sys, glob, subprocess, shutil

STRUCT     = "/content/pdbstruct"
DRIVE_ROOT = "/content/drive/MyDrive/EnsAff"
TAR_DRIVE  = os.path.join(DRIVE_ROOT, "pdbstruct.tar")
sys.path.insert(0, "/content/aevx_run/aevx")
os.makedirs(STRUCT, exist_ok=True)

def n_ready():
    return len(glob.glob(os.path.join(STRUCT, "*", "ligand.sdf")))

# 0) Graflar zaten hazirsa yapiya hic gerek yok: bu adim tamamen atlanir.
GRAPH_DIR = "/content/aevx_run/graphs"
_have_graphs = all(os.path.exists(os.path.join(GRAPH_DIR, f"{a}.pkl"))
                   for a in ("full", "far", "mismatch"))


if _have_graphs:
    print("[yapi] uc graf dosyasi da hazir; yapi onbellegine gerek yok.")
    print("[yapi] Bu adim atlandi. 3. adimla devam edin.")
else:
    # 1) Drive'da hazir tar varsa once onu dene
    n_from_tar = 0
    if n_ready() == 0 and os.path.exists(TAR_DRIVE):
        print("[yapi] Drive'daki pdbstruct.tar aciliyor...")
        subprocess.run(f"tar -xf {TAR_DRIVE} -C /content", shell=True)
        n_from_tar = n_ready()
        print(f"[yapi] acildi, {n_from_tar} kompleks")
        if n_from_tar == 0:
            print("[yapi] tar bos cikti. Indirme yapilacak ve bu tar sonunda")
            print("       yenisiyle DEGISTIRILECEK.")

    # 2) Hala yoksa RCSB'den kur
    if n_ready() == 0:
        free_gb = shutil.disk_usage("/content").free / 1e9
        print(f"[disk] bos alan {free_gb:.0f} GB")
        if free_gb < 25:
            print("[disk] UYARI: 25 GB'tan az bos alan var. Calisma ortasinda")
            print("       dolabilir. Daha buyuk diskli bir calisma zamani secin.")
        print("[yapi] RCSB'den indiriliyor. Bu adim uzun surer; kesilirse")
        print("       bu hucreyi tekrar calistirin, indirilmis olanlar atlanir.")
        os.chdir("/content/aevx_run/aevx")
        import fetchstruct
        fetchstruct.main(["--out", STRUCT, "--workers", "12",
                          "--csv", "/content/LP_PDBBind.csv"])
    else:
        print(f"[yapi] {n_ready()} kompleks zaten hazir")

    n = n_ready()
    print(f"\n[yapi] kullanilabilir kompleks: {n}")
    if n == 0:
        raise RuntimeError("Yapi onbellegi kurulamadi; yukaridaki hata dokumune bakin.")

    # 3) Drive'a yedekle ki bir daha indirilmesin.
    # Kosul "tar yoksa" degil "tar'dan gelenden fazlasi varsa" olmali: Drive'da
    # bos ya da eksik bir tar duruyorsa eskisi yedeklemeyi sonsuza kadar
    # engelliyordu. Once gecici ada yazilir, sonra yerine konur; yarim bir tar
    # geride kalmaz.
    if os.path.isdir(DRIVE_ROOT) and n > 1000 and n > n_from_tar:
        tmp = TAR_DRIVE + ".yeni"
        print("[yapi] pdbstruct.tar Drive'a yaziliyor (birkac dakika)...")
        r = subprocess.run(f"tar -cf {tmp} -C /content pdbstruct", shell=True)
        if r.returncode == 0:
            subprocess.run(f"mv -f {tmp} {TAR_DRIVE}", shell=True)
            print(f"[yapi] yedeklendi ({n} kompleks):", TAR_DRIVE)
        else:
            subprocess.run(f"rm -f {tmp}", shell=True)
            print("[yapi] UYARI: tar yazilamadi, yedek alinamadi.")
    elif n_from_tar >= n:
        print("[yapi] Drive yedegi zaten guncel.")
