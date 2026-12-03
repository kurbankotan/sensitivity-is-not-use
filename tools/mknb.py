# -*- coding: utf-8 -*-
"""EnsAff_Colab_v29: AEV-PLIG dis dogrulamasi, tam defter.

v24'ten farki: onceki kosu Drive'dan geri yuklenir (egitim bir daha
kosulmaz), graflar Drive'a yedeklenir, IG iki taban noktasiyla hesaplanir.
"""
import json, pathlib, re

AEVX = pathlib.Path("/home/claude/work/aevx")
COMMIT = "3ccac4b84d6fc1fb372cb623e705837fbf280f15"

def md(t):   return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "source": t.splitlines(True),
                     "execution_count": None, "outputs": []}

cells = []

cells.append(md(r"""# EnsAff v29 — Protokolun dis dogrulamasi: AEV-PLIG

Bu defter, makalenin protokolunu **baskasinin yayimlanmis modeline** uygular.
Besinci masa reddinin ortak gerekcesi "ozgunluk ve onem acik degil" idi; bu
defter o itirazin yapisal karsiligidir. Sonuc artik bu calismanin kendi
modeli hakkinda degil, alanin kullandigi bir model hakkindadir.

**Model.** AEV-PLIG (Valsson, Warren, Deane, Magarkar, Morris, Biggin,
*Communications Chemistry* 2025, 8:41, doi 10.1038/s42004-025-01428-y).
Depo BSD 3-Clause, commit `%s`. Yayimlanmis 10 modelli topluluk depoda.

**Neden tam da bu model.** Dugum oznitelik vektoru temiz ayrisiyor:
ilk 15 sutun ligandin kendi betimleyicileri (element, komsu sayilari,
valans, aromatiklik, halka), kalan 352 sutun radyal AEV blogu
(22 atom tipi kanali x 16 kabuk, kesme 5.1 A). Protein grafa dugum olarak
GIRMIYOR; kenarlar yalnizca ligand baglaridir. Yani protein-ligand
geometrisinin modele ulastigi TEK yol AEV blogudur. Bu ayrisma yayimlanmis
agirligin ilk katman boyutundan dogrulanmistir: `(768, 367)`, 367 = 15 + 352.

**AEV blogu yalnizca protein cevresini tasiyor.** Depodaki `torchani_mod`
icinde `trim_neighbor_pairs`, yalnizca ligand-protein atom ciftlerini
tutuyor; ligandin kendi ic ciftleri atiliyor. Bunun olculebilir sonucu sudur:
protein kaldirildiginda AEV blogu **tam olarak sifir** olur, yani `far` kolu
modeli "yalnizca ligand grafi + 15 ligand ozniteligi" durumuna indirger.
Defter bunu her kosuda sinar (`sifir olmayan AEV sutunu = 0`); tutmazsa durur.

**Mudahaleler koordinat uzayinda tanimlidir, oznitelik uzayinda degil.**
AEV'de ligand atomlari atom numarasi 6 ile kodlaniyor ve bu, protein atom
tipi tablosunun 6. kanaliyla (CH2) ayni kanala dusuyor. "Protein
kanallarini sifirla" demek bu yuzden temiz bir mudahale olmazdi.

| kol | ne yapilir | makaledeki karsiligi |
|---|---|---|
| `full` | degistirilmemis | yapi modeli |
| `far` | protein kesmenin otesine tasinir | butun mesafeleri 8 A yapmak |
| `mismatch` | ligand BASKA kompleksin proteininde | rastgele cep kolu |
| `ligzero` | 15 ligand betimleyicisi sifirlanir, AEV durur | **pozitif kontrol** |

`mismatch` kolu onemlidir: cikarim aninda hasara en bilinen itiraz girdinin
dagilim disina dusmesidir. Bu kolda ozellik dagilimi alan ici kalir,
yalnizca eslesme yanlistir.

`ligzero` kolu **pozitif kontroldur** ve `far`in tam aynasidir: orada protein
cevresi (352 AEV sutunu) kaldiriliyordu, burada ligand kimligi (15 betimleyici)
kaldiriliyor; ligandin bag yapisi iki kolda da duruyor. Bir alet her soruya
"etki kucuk" diyorsa olcmuyor demektir. Bu kolda yeniden egitim buyuk bir
kayip verirse aletin gercek bagimliligi gorebildigi gosterilmis olur.
Hicbir yon onceden kodlanmamistir; kucuk kayip cikarsa o da bulgudur.

**Her mudahale iki bicimde uygulanir** — yalnizca degerlendirmede (sonda) ve
egitimde de (yeniden egitilmis kol). Olculen sey, iki aletin ayni hasar
uzerinde ayni yaniti verip vermedigidir.

---

## Donanim ve sure

| adim | donanim | sure |
|---|---|---|
| 1. kurulum | CPU | 5-10 dk |
| 2. yapi onbellegi (RCSB) | CPU, 12 paralel indirme | 45-90 dk, 10-20 GB disk |
| 3. bolme + graf uretimi (3 kol) | CPU, **High-RAM onerilir** | 45-90 dk |
| 4. yayimlanmis topluluk kontrolu | GPU (T4 yeter) | 5 dk |
| 5. kollarin egitimi | **A100 onerilir** | 200 devir / 5 tohum / 4 kol: 7-12 saat<br>onceki 15 kosu hazirsa yalnizca ligzero: 1,5-3 saat |
| 6-7. sonda + atif | GPU | 20-30 dk |
| 8. rapor | CPU | 1 dk |

## Onceki kosudan sonra bu defteri calistirmak

Her adim kaldigi yerden devam eder ve 1. adim onceki kosuyu Drive'dan geri
yukler. Elinizde `MyDrive/EnsAff/aevx_runs` varsa **egitim bir daha
kosulmaz**; 15 kosunun hepsi "zaten var, atlaniyor" der.

| durum | ne kosar | sure |
|---|---|---|
| `graphs.tar` ve onceki 15 kosu Drive'da | 1 -> 8; yalnizca ligzero egitimi, sonda ve rapor | 2-4 saat |
| Yalnizca `graphs.tar` var | 1 -> 8; dort kol bastan egitilir | 8-13 saat |
| Hicbiri yok | yapi + graf + egitim, bastan | 10-15 saat |

Son durumda bile **egitim yeniden kosulmaz**; pahali olan 5-9 saat gider,
geri kalani graf uretimidir. Graf uretimi bittiginde bu surum graflari
`graphs.tar` olarak Drive'a yazar, boylece bir daha gerekmez.

v26'da yeni olan: dorduncu kol `ligzero` (pozitif kontrol) ve IG'nin iki
taban noktasiyla hesaplanmasi. Onceki kosunun 15 egitimi Drive'dan geri
yuklenir, yalnizca yeni kol kosar.
L4 ile egitim kabaca iki-uc kat uzar; T4 ile bu is makul surede bitmez.

---

## Sonucun ne cikacagini bilmiyoruz

Bunu acikca yaziyorum: `far` kolu **buyuk bir kayip** verebilir. Verirse
makalenin sonucu mimariye ozgu demektir ve iddianin kapsami daralir. Bu bir
basarisizlik degil bulgudur, ve oyle raporlanmalidir. Defter her iki sonucu
da ayni bicimde yazar; hicbir yerde "beklenen" yon kodlanmamistir.
""" % COMMIT))

cells.append(code(r'''# =====================================================================
# 1/12 KURULUM + KURTARMA | Donanim: CPU yeterli
# Oturum koparsa YALNIZCA bu hucreyi tekrar calistirin, sonra kaldiginiz
# hucreden devam edin. Tamamlanmis egitim kosulari atlanir.
# =====================================================================
import os
os.chdir("/content")
BUILD = "v29-aevplig-dis-dogrulama"
AEVPLIG_COMMIT = "3ccac4b84d6fc1fb372cb623e705837fbf280f15"

import subprocess, glob, shutil, sys, time
print("BUILD:", BUILD)
subprocess.run("nvidia-smi -L", shell=True)

WORK       = "/content/aevx_run"          # yerel disk: FUSE kopmasindan etkilenmez
STRUCT     = "/content/pdbstruct"         # v23'teki yapi onbellegi
REPO       = "/content/AEV-PLIG"
DRIVE_ROOT = "/content/drive/MyDrive/EnsAff"
for d in (WORK, STRUCT):
    os.makedirs(d, exist_ok=True)

def drive_ok():
    try:
        os.listdir(DRIVE_ROOT); return True
    except Exception:
        return False

def drive_mount(force=False):
    try: os.chdir("/content")
    except Exception: pass
    try:
        from google.colab import drive
    except Exception as e:
        print("[drive] Colab disi ortam:", e); return False
    if force:
        try: drive.flush_and_unmount()
        except Exception as e: print("[drive] unmount:", e)
    try:
        drive.mount("/content/drive", force_remount=force)
        os.makedirs(DRIVE_ROOT, exist_ok=True)
    except Exception as e:
        print("[drive] baglanamadi:", e); return False
    return drive_ok()

HAS_DRIVE = drive_ok() or drive_mount() or drive_mount(force=True)
print("[drive]", "bagli" if HAS_DRIVE else "YOK -> sonuclar yalnizca yerel diskte")

# --- ONCEKI KOSUYU GERI YUKLE ------------------------------------------
# Pahali olan sey egitim: 3 kol x 5 tohum, 5-9 saat. Egitim ciktilari her
# kolun sonunda Drive'a kopyalanmisti; burada geri aliniyor. 5. adim
# tamamlanmis kosulari kontrol noktasi dosyalarindan taniyip atlar, yani
# egitim BIR DAHA KOSULMAZ. Ayni sey graflar icin de gecerli.
RUNS       = os.path.join(WORK, "runs")
GRAPHS     = os.path.join(WORK, "graphs")
DRIVE_RUNS = os.path.join(DRIVE_ROOT, "aevx_runs")
GTAR       = os.path.join(DRIVE_ROOT, "graphs.tar")
ARMS       = ("full", "far", "mismatch", "ligzero", "yshuffle")
SEEDS_ALL  = range(5)
for d in (RUNS, GRAPHS):
    os.makedirs(d, exist_ok=True)


def kosu_envanteri(d):
    """Tamamlanmis kosular: .json ustverisi yazilmissa kosu bitmis demektir."""
    if not os.path.isdir(d):
        return set()
    return {f"{a}_s{s}" for a in ARMS for s in SEEDS_ALL
            if os.path.exists(os.path.join(d, f"{a}_s{s}.json"))}


# Geri yukleme ARTIK DENETLENIYOR. Onceki surumde kopyalama sessizce
# basarisiz olabiliyordu ve 5. adim yirmi kosuyu bastan egitmeye
# basliyordu: saatlerce suren ve daha once raporlanan sayilari degistiren
# bir kayip. Simdi eksik kalirsa burada duruyoruz.
if HAS_DRIVE:
    istenen = kosu_envanteri(DRIVE_RUNS)
    print(f"[kosu] Drive'da tamamlanmis kosu: {len(istenen)}")
    if istenen:
        for deneme in (1, 2, 3):
            subprocess.run(f"cp -n {DRIVE_RUNS}/* {RUNS}/ 2>/dev/null", shell=True)
            eldeki = kosu_envanteri(RUNS)
            if istenen <= eldeki:
                break
            print(f"[kosu] kopyalama eksik ({len(eldeki & istenen)}/{len(istenen)}), "
                  f"{deneme}. deneme...", flush=True)
            time.sleep(5)
        # cp -n yarim kalmis bir dosyanin uzerine YAZMAZ. Onceki bir
        # oturumda kopyalama kesildiyse geride bozuk bir .pt kalir ve
        # varlik denetimini gecer. Bu yuzden boyutlar da karsilastirilip
        # uyusmayanlar zorla tazeleniyor.
        tazelenen = 0
        for _ad in sorted(os.listdir(DRIVE_RUNS)):
            _l = os.path.join(RUNS, _ad); _d = os.path.join(DRIVE_RUNS, _ad)
            if not os.path.isfile(_d):
                continue
            if not os.path.exists(_l) or os.path.getsize(_l) != os.path.getsize(_d):
                subprocess.run(f"cp -f '{_d}' '{_l}'", shell=True)
                tazelenen += 1
        if tazelenen:
            print(f"[kosu] boyutu uyusmayan {tazelenen} dosya tazelendi")

        eldeki = kosu_envanteri(RUNS)
        eksik = sorted(istenen - eldeki)
        print(f"[kosu] yerele gelen kosu: {len(eldeki)}")
        if eksik:
            raise RuntimeError(
                "Drive'daki su kosular yerele kopyalanamadi: "
                + ", ".join(eksik) + ".\n"
                "Bu haliyle devam ederseniz 5. adim onlari BASTAN egitir; "
                "saatler surer ve daha once raporlanan sayilar degisir.\n"
                "Drive baglantisini kontrol edip bu hucreyi tekrar calistirin.")

    if os.path.exists(GTAR) and not glob.glob(os.path.join(GRAPHS, "*.pkl")):
        boy = os.path.getsize(GTAR) / 1e9
        print(f"[graf] graphs.tar aciliyor ({boy:.1f} GB, birkac dakika)...",
              flush=True)
        r = subprocess.run(f"tar -xf {GTAR} -C {WORK}", shell=True)
        n = len(glob.glob(os.path.join(GRAPHS, "*.pkl")))
        if r.returncode != 0 or n < 3:
            print(f"[graf] UYARI: tar acilamadi (donus kodu {r.returncode}, "
                  f"{n} .pkl). 3. adim graflari yeniden uretecek; sonuc ayni "
                  "olur ama 45-90 dakika surer.")
    n_pkl = len(glob.glob(os.path.join(GRAPHS, "*.pkl")))
    print(f"[graf] hazir graf dosyasi: {n_pkl}/3")
else:
    print("[kosu] Drive yok: hicbir sey geri yuklenemez, her sey bastan kosar.")

n_struct = len(glob.glob(os.path.join(STRUCT, "*", "ligand.sdf")))
print(f"[yapi] {n_struct} komplekste ligand.sdf var "
      f"(yoksa 2. adim kurar; graflar hazirsa yapiya gerek kalmaz)")

# --- bagimliliklar
subprocess.run("pip -q install rdkit qcelemental torchani", shell=True)

# Surumleri yazdir. torchani 2.2.4 ile 2.15 arasinda SpeciesConverter'in
# donus tipi degisti; featurize.py iki imzayi da karsilar ve urettigi tur
# indislerini bagimsiz olarak sinar, ama surum ekranda gorunsun.
def _ver(mod):
    try:
        m = __import__(mod)
        return getattr(m, "__version__", "?")
    except Exception as e:
        return f"yok ({type(e).__name__})"
print("[surum] torch", _ver("torch"), "| torchani", _ver("torchani"),
      "| rdkit", _ver("rdkit"), "| qcelemental", _ver("qcelemental"))
try:
    import torch_geometric  # noqa
    print("[pyg] zaten kurulu")
except Exception:
    import torch
    v = torch.__version__.split("+")[0]
    cu = "cu124" if torch.version.cuda and torch.version.cuda.startswith("12") else "cpu"
    subprocess.run(f"pip -q install torch_geometric", shell=True)
    subprocess.run(f"pip -q install torch_scatter torch_sparse -f "
                   f"https://data.pyg.org/whl/torch-{v}+{cu}.html", shell=True)

# --- AEV-PLIG deposu, sabit commit'te
if not os.path.exists(REPO):
    subprocess.run(f"git clone -q https://github.com/oxpig/AEV-PLIG.git {REPO}", shell=True)
subprocess.run(f"cd {REPO} && git fetch -q --depth 50 origin && "
               f"git checkout -q {AEVPLIG_COMMIT}", shell=True)
print("[repo] commit:", subprocess.run(f"cd {REPO} && git rev-parse HEAD", shell=True,
      capture_output=True, text=True).stdout.strip())

W = len(glob.glob(os.path.join(REPO, "output/trained_models/*.model")))
print(f"[repo] yayimlanmis agirlik dosyasi: {W} (10 bekleniyor)")

# AEV-PLIG kendi dosyalarini goreli yollardan okuyor; cwd depo olmali
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(WORK, "aevx"))
os.makedirs(os.path.join(WORK, "aevx"), exist_ok=True)
os.chdir(REPO)
print("[cwd]", os.getcwd())
'''))

cells.append(md(r"""## Modul hucreleri

Bu yedi hucre yalnizca dosya yazar, hicbir sey calistirmaz. Hepsini sirayla
calistirin; ciktilari `Writing /content/aevx_run/aevx/<ad>.py` olmalidir.
`%%writefile` bir hucre sihirli komutudur, bu yuzden hucrenin ILK satiridir.
"""))

CELLS = pathlib.Path("/home/claude/work/cells")
for name in ("featurize.py", "arms.py", "probe.py", "attrib.py", "report.py"):
    body = (AEVX / name).read_text(encoding="utf-8")
    cells.append(code(f"%%writefile /content/aevx_run/aevx/{name}\n" + body))
# yapi onbellegi modulleri: v23'ten tasindi, defter kendi kendine yetsin diye
for src, dst in (("mod_pdbfetch_core.py", "pdbfetch_core.py"),
                 ("mod_fetchstruct.py", "fetchstruct.py")):
    body = (CELLS / src).read_text(encoding="utf-8")
    cells.append(code(f"%%writefile /content/aevx_run/aevx/{dst}\n" + body))

# yapi onbellegini kuran hucre, graf uretiminden once
cells.append(code((CELLS / "cell_fetch.py").read_text(encoding="utf-8")))

cells.append(code((CELLS / "cell07_graphs.py").read_text(encoding="utf-8")))

cells.append(code(r'''# =====================================================================
# 8/12 YAYIMLANMIS TOPLULUK KONTROLU | Donanim: GPU (T4 yeter) | Sure: 5 dk
# Yayimlanmis 10 modelli AEV-PLIG toplulugunu, degistirilmemis test
# komplekslerinde calistirir. Amac: boru hattinin modele dogru girdi
# verdigini gostermek. Bu sayi makalenin kendi modeliyle KARSILASTIRILAMAZ.
# Ortusme olculmustur: AEV-PLIG'in yayimlanmis PDBbind egitim kumesi
# (data/pdbbind_processed.csv, split_core == "train", 18027 kayit) bizim
# CL1 test bolmemizin 4250 kompleksinden 3912'sini iceriyor, yani %92.0.
# Dolayisiyla bu topluluk test kumesini buyuk olcude EZBERLEMIS durumda ve
# buradaki RMSE bir basari olcusu degildir. Sonda sayilari da bu yuzden
# yalnizca destekleyici olarak raporlanmalidir.
# =====================================================================
import os, sys, torch, importlib
sys.path.insert(0, "/content/aevx_run/aevx"); os.chdir("/content/AEV-PLIG")
import probe; importlib.reload(probe)
import numpy as np

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models, sc = probe.load_published("/content/AEV-PLIG", dev)
ym, ys = float(np.ravel(sc.mean_)[0]), float(np.ravel(sc.scale_)[0])
res = probe.evaluate(models, ym, ys, G["full"], labels, splits["test"], dev)
print(f"[yayimlanmis] test RMSE = {res['rmse']:.4f} pK   n = {res['n']}")
print("   (akil saglamasi; egitim kumeleri ortusuyor olabilir)")
'''))

cells.append(code(r'''# =====================================================================
# 9/12 KOLLARIN EGITIMI | Donanim: A100 ONERILIR | Sure: asagidaki ayara gore
#   EPOCHS=200, SEEDS=5 -> 5 kol x 5 tohum = 25 kosu, 9-15 saat (A100)
#   Onceki kosudan 15'i hazirsa yalnizca ligzero kolu kosar: 1,5-3 saat.
#   EPOCHS=100, SEEDS=3 -> 12 kosu, 2-4 saat (A100)   [ucuz surum]
# Tamamlanmis kosular atlanir; oturum koparsa 1. ve 9. hucreyi tekrar calistirin.
#
# Dorduncu kol `ligzero` POZITIF KONTROLDUR: 15 ligand betimleyicisi
# sifirlanir, AEV blogu durur. Yeniden egitimde buyuk bir kayip cikarsa
# aletin gercek bagimliligi gorebildigi gosterilmis olur.
#
# Tohum basina Welch sinavi 3 tohumla cok zayiftir. Makalenin protokolu
# 5 tohum kullaniyor; ucuz surumu yalnizca on deneme icin kullanin.
# =====================================================================
EPOCHS = 200
SEEDS  = (0, 1, 2, 3, 4)

import os, sys, importlib, torch
import numpy as np
sys.path.insert(0, "/content/aevx_run/aevx"); os.chdir("/content/AEV-PLIG")
import arms; importlib.reload(arms)

KOLLAR = ("full", "far", "mismatch", "ligzero", "yshuffle")

OUT = "/content/aevx_run/runs"; os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("[cihaz]", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

# --- GUVENLIK KILIDI ---------------------------------------------------
# Drive'da tamamlanmis ama yerelde bulunmayan bir kosu varsa egitime
# BASLAMIYORUZ. Aksi halde saatlerce surer ve zaten raporlanmis sayilari
# degistirirdi. 1. adim bunu zaten denetliyor; bu ikinci bir agdir.
_D = "/content/drive/MyDrive/EnsAff/aevx_runs"


def _env(d):
    if not os.path.isdir(d):
        return set()
    return {f"{a}_s{s}" for a in KOLLAR for s in range(5)
            if os.path.exists(os.path.join(d, f"{a}_s{s}.json"))}


_kayip = sorted(_env(_D) - _env(OUT))
if _kayip:
    raise RuntimeError(
        "Drive'da tamamlanmis ama yerelde olmayan kosular var: "
        + ", ".join(_kayip) + ".\n"
        "Once 1. adimi calistirip geri yuklemeyi tamamlayin; yoksa bu hucre "
        "o kollari BASTAN egitir.")
# Dosyalar gercekten acilabiliyor mu? Bozuk bir .pt varlik denetimini
# gecer ama 6. adimda EOFError ile patlar.
_bozuk = []
for _a in KOLLAR:
    for _s in range(5):
        _p = os.path.join(OUT, f"{_a}_s{_s}.pt")
        if os.path.exists(_p):
            try:
                torch.load(_p, map_location="cpu", weights_only=True)
            except Exception as _e:
                _bozuk.append(f"{_a}_s{_s}.pt ({type(_e).__name__})")
if _bozuk:
    raise RuntimeError(
        "Su kontrol noktasi dosyalari bozuk: " + ", ".join(_bozuk) + ".\n"
        "1. adimi tekrar calistirin; Drive'dan boyutu uyusmayanlari tazeler.")

_hazir = _env(OUT)
_todo = [f"{a}_s{s}" for a in KOLLAR
         for s in SEEDS if f"{a}_s{s}" not in _hazir]
print(f"[egitim] hazir {len(_hazir)} kosu, egitilecek {len(_todo)}: "
      f"{_todo if _todo else 'yok'}")

# --- POZITIF KONTROL 2: etiket karistirma -----------------------------
# Girdiler aynen durur, YALNIZCA egitim bolmesinin afinite degerleri kendi
# aralarinda karisir. Dogrulama ve test etiketlerine dokunulmaz, yoksa
# olcecek bir sey kalmaz. Ogrenilecek sinyal kalmadigi icin model en iyi
# ihtimalle ortalamayi tahmin edebilir; yeniden egitim o civara cikiyorsa
# alet buyuk etkiyi gorebiliyor demektir.
KARISTIRMA_TOHUMU = 20261203
_tr = list(splits["train"])
_eski = np.array([labels[p] for p in _tr], dtype=float)
_perm = np.random.default_rng(KARISTIRMA_TOHUMU).permutation(len(_tr))
labels_y = dict(labels)
for _i, _p in enumerate(_tr):
    labels_y[_p] = float(_eski[_perm[_i]])
assert np.allclose(np.sort(_eski),
                   np.sort([labels_y[p] for p in _tr])), "etiket kumesi degisti"
assert int((_perm == np.arange(len(_perm))).sum()) < 0.01 * len(_perm), \
    "karistirma zayif: cok sayida etiket yerinde kaldi"
for _k in ("valid", "test"):
    assert all(labels_y[p] == labels[p] for p in splits[_k]), \
        f"{_k} bolmesinin etiketleri degismis"
_te = np.array([labels[p] for p in splits["test"]], dtype=float)
_ort = float(np.mean([labels[p] for p in _tr]))
print(f"[karistirma] referans: egitim ortalamasini ({_ort:.3f}) tahmin eden "
      f"modelin test RMSE'si {float(np.sqrt(np.mean((_te - _ort) ** 2))):.4f} pK")

ETIKET = {a: labels for a in ("full", "far", "mismatch", "ligzero")}
ETIKET["yshuffle"] = labels_y

for arm in KOLLAR:
    GG = G["full"] if arm == "yshuffle" else G[arm]
    for s in SEEDS:
        arms.train_one(GG, GG, GG, ETIKET[arm], splits, seed=s, arm=arm,
                       out_dir=OUT, epochs=EPOCHS, device=dev)
    # her koldan sonra Drive'a yedekle
    if os.path.isdir("/content/drive/MyDrive/EnsAff"):
        os.system(f"mkdir -p /content/drive/MyDrive/EnsAff/aevx_runs && "
                  f"cp -r {OUT}/* /content/drive/MyDrive/EnsAff/aevx_runs/ 2>/dev/null")
        print(f"[yedek] {arm} kolu Drive'a kopyalandi")
'''))

cells.append(code(r'''# =====================================================================
# 10/12 CIKARIM ANINDA SONDA | Donanim: GPU | Sure: 15-20 dk
# Degistirilmemis veriyle egitilmis modellere, yalnizca degerlendirmede
# hasar verir. Ayrica yayimlanmis toplulugu da ayni sondadan gecirir.
# =====================================================================
import os, sys, importlib, json, torch
sys.path.insert(0, "/content/aevx_run/aevx"); os.chdir("/content/AEV-PLIG")
import probe; importlib.reload(probe)

# Daha once kosulduysa yeniden hesaplamaya gerek yok. Bastan istiyorsaniz
# ZORLA = True yapin.
ZORLA = False
PJ = "/content/aevx_run/runs/probe.json"


def _tam(d):
    """Eski bir probe.json'da ligzero kolu yoktur; o zaman yeniden hesaplanmali."""
    try:
        r = d["retrained_full"]
        return bool(r) and all("ligzero" in v for v in r.values())
    except Exception:
        return False


if os.path.exists(PJ) and not ZORLA and _tam(json.load(open(PJ))):
    probe_report = json.load(open(PJ))
    print("[sonda] probe.json zaten var ve ligzero kolunu iceriyor, geri"
          " yuklendi. Bastan hesaplamak icin ZORLA = True yapin.")
else:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe_report = probe.run("/content/aevx_run/runs", G, labels, splits["test"],
                             dev, repo_root="/content/AEV-PLIG", seeds=SEEDS)
'''))

cells.append(code(r'''# =====================================================================
# 11/12 ATIF YONTEMLERI
# GPU varsa butun test bolmesi (4185), CPU'da sabit tohumlu alt ornek.
# Sure: GPU 15-20 dk | CPU 1024 kompleks ile 10-25 dk
#
# Atif sayilari komplekslerin ORTALAMASIDIR; alt ornek ortalamayi
# kaydirmaz, yalnizca standart hatasini buyutur. Kullanilan n ciktiya ve
# attribution.json'a yazilir, makalede oyle raporlanacak.
#
# Her tohum bitince ara sonuc diske yazilir: kesilirse elde kalan kaybolmaz.
# =====================================================================
import os, sys, json, time, importlib
import numpy as np, torch
sys.path.insert(0, "/content/aevx_run/aevx")
os.chdir("/content/AEV-PLIG")
import attrib; importlib.reload(attrib)
from arms import to_data_list
from probe import load_checkpoint
from torch_geometric.loader import DataLoader

RUNS = "/content/aevx_run/runs"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_ORNEK = len(splits["test"]) if dev.type == "cuda" else 1024
IG_ADIM = 32

ids = list(splits["test"])
if N_ORNEK < len(ids):
    rng = np.random.default_rng(0)
    sel = sorted(rng.choice(len(ids), N_ORNEK, replace=False))
    ids = [ids[i] for i in sel]
print(f"[atif] cihaz={dev.type}  kompleks={len(ids)}/{len(splits['test'])}  "
      f"IG adimi={IG_ADIM}")

loader = DataLoader(to_data_list(G["full"], labels, ids),
                    batch_size=64, shuffle=False)

rows, t0 = {}, time.time()
for s in SEEDS:
    ck = os.path.join(RUNS, f"full_s{s}.pt")
    if not os.path.exists(ck):
        print(f"[atif] {ck} yok, atlaniyor"); continue
    m, _, ys = load_checkpoint(ck, dev)
    r = {"n": len(ids), "ig_steps": IG_ADIM, "device": dev.type}

    r["occlusion_pK"] = attrib.occlusion(m, loader, dev) * ys
    print(f"  seed {s}  occlusion            {r['occlusion_pK']:.4f} pK"
          f"   [{time.time()-t0:5.0f} sn]", flush=True)

    r["gxi_aev_share"] = attrib.grad_x_input(m, loader, dev)
    print(f"  seed {s}  grad x girdi payi    {r['gxi_aev_share']:.4f}"
          f"       [{time.time()-t0:5.0f} sn]", flush=True)

    r["ig_aev_share_zero"] = attrib.integrated_gradients(
        m, loader, dev, steps=IG_ADIM, baseline="zero")["aev_share"]
    print(f"  seed {s}  IG payi (tum sifir)  {r['ig_aev_share_zero']:.4f}"
          f"       [{time.time()-t0:5.0f} sn]  <- gercek olcum", flush=True)

    r["ig_aev_share_aevzero"] = attrib.integrated_gradients(
        m, loader, dev, steps=IG_ADIM, baseline="aev_zero")["aev_share"]
    print(f"  seed {s}  IG payi (AEV sifir)  {r['ig_aev_share_aevzero']:.4f}"
          f"       [{time.time()-t0:5.0f} sn]  <- tanimi geregi 1.000",
          flush=True)

    rows[s] = r
    json.dump(rows, open(os.path.join(RUNS, "attribution.json"), "w"), indent=1)
    print(f"  seed {s} bitti, ara sonuc yazildi\n", flush=True)

attribution = rows
print(f"[atif] {len(rows)} tohum, toplam {time.time()-t0:.0f} sn")
'''))

cells.append(code(r'''# =====================================================================
# 12/12 RAPOR | Donanim: CPU | Sure: 1 dk
# Eksik degiskenleri diskten tamamlar: 6. ve 7. adim ayri oturumlarda
# kosulmus olsa bile rapor uretilir.
# =====================================================================
import os, sys, json, importlib, shutil
sys.path.insert(0, "/content/aevx_run/aevx")
import report; importlib.reload(report)

RUNS = "/content/aevx_run/runs"
DRIVE = "/content/drive/MyDrive/EnsAff"

if "probe_report" not in globals() or probe_report is None:
    p = os.path.join(RUNS, "probe.json")
    probe_report = json.load(open(p)) if os.path.exists(p) else None
    print("[rapor] probe_report diskten okundu:", bool(probe_report))

if "attribution" not in globals() or not attribution:
    p = os.path.join(RUNS, "attribution.json")
    attribution = json.load(open(p)) if os.path.exists(p) else None
    print("[rapor] attribution diskten okundu:", bool(attribution))
    if not attribution:
        print("[rapor] UYARI: atif sonucu yok. 7. adimi calistirin; rapor "
              "atif bolumu olmadan uretilecek.")

res = report.compare(RUNS, seeds=SEEDS,
                     arms=("far", "mismatch", "ligzero", "yshuffle"))
text = report.summary(res, probe=probe_report, attribution=attribution)
print(text)

out = "/content/aevx_run/EnsAff_AEVPLIG_sonuc.txt"
open(out, "w").write(text)
zip_path = shutil.make_archive("/content/EnsAff_aevx_runs", "zip", RUNS)

if os.path.isdir(DRIVE):
    os.makedirs(os.path.join(DRIVE, "aevx_runs"), exist_ok=True)
    os.system(f"cp {out} {DRIVE}/ && "
              f"cp {RUNS}/*.json {DRIVE}/aevx_runs/ 2>/dev/null && "
              f"cp {RUNS}/*.npz {DRIVE}/aevx_runs/ 2>/dev/null && "
              f"cp {zip_path} {DRIVE}/ 2>/dev/null")
    print(f"\n[yedek] {DRIVE}/EnsAff_AEVPLIG_sonuc.txt")
    print(f"[yedek] {DRIVE}/EnsAff_aevx_runs.zip")

print("\n[dosya] " + out)
print("[dosya] " + zip_path)
try:
    from google.colab import files
    files.download(out)
    files.download(zip_path)
    print("\n[indirme] iki dosya da tarayiciya gonderildi.")
except Exception as e:
    print("\n[indirme] otomatik indirme calismadi:", e)
    print("Yukaridaki iki yolu sol paneldeki dosya gezgininden alin.")
'''))

# --- adim numaralarini otomatik duzelt -------------------------------------
steps = [i for i, c in enumerate(cells)
         if c["cell_type"] == "code" and not "".join(c["source"]).startswith("%%writefile")]
total = len(steps)
for k, i in enumerate(steps, 1):
    src = "".join(cells[i]["source"])
    src = re.sub(r'^# (?:ADIM )?\d+/\d+ ', f"# ADIM {k}/{total} ", src, count=1, flags=re.M)
    src = re.sub(r'^# ADIM X/Y ', f"# ADIM {k}/{total} ", src, count=1, flags=re.M)
    cells[i]["source"] = src.splitlines(True)
print("adim sayisi:", total)

nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 0}

p = "/mnt/user-data/outputs/EnsAff_Colab_v29.ipynb"
json.dump(nb, open(p, "w"), ensure_ascii=False, indent=1)
print("yazildi:", p, "| hucre:", len(cells))
