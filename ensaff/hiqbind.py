r"""BAGIMSIZ TEKRAR: HiQBind uzerinde kabuk merdiveni.

Bu calismanin iki duzeyde birden anlamli tek pozitif bulgusu, temas sayimi
modelinde kabuk sayisini sifira indirmenin 0.0238 pK'ye mal olmasidir. O bulgu
LP-PDBBind uzerinde olculdu, yani PDBbind'in kurasyonuna bagli. Bu modul ayni
olcumu BAGIMSIZ bir derlemde tekrarlar.

HiQBind (Wang ve ark. 2025) BioLiP2 ve Binding MOAD'dan toplanmis, baglanma
degerleri BindingDB'den gelen 32,275 kompleksluk bir kume ve yazarlari
"PDBbind ile hic ortusmuyor" diyor; PDBbind v2020 kayitlari kume disi
birakilmis. Yani bu bir GUNCELLIK testi degil (yil araligi 1982-2022),
BAGIMSIZLIK testidir: sonuc PDBbind'in secim ve temizleme kararlarinin bir
yan urunu mu, degil mi.

Suzme olculeri ve gerekceleri:
  - yalnizca Kd ve Ki. IC50 ve EC50 deney kosuluna bagli, termodinamik bir
    sabit degil; pK olarak ayni eksende okunamazlar.
  - yalnizca "=" isareti. ">" ve "<" sansurlu olcumler, regresyon etiketi olamaz.
  - PDBID basina tek kompleks, en iyi cozunurluklu olan. Ayni giriste birden
    fazla ligand kopyasi (zincir A ve B) ayni olcumun tekrari olur.
  - UniProt kimligi olmayanlar atilir, cunku bolme protein duzeyinde yapilir.

Bolme PROTEIN duzeyindedir: bir UniProt kimligi ya egitimde ya testtedir,
ikisinde birden degil. LP-PDBBind'in amaci da buydu.
"""
import argparse
import os

import numpy as np
import pandas as pd

URL = ("https://raw.githubusercontent.com/THGLab/HiQBind/main/figshare/"
       "hiqbind_metadata.csv")

# LP-PDBBind uzerinde olculen deger (v16 kabuk merdiveni, 0 kabuk - 5 kabuk).
# Kural 14: makaledeki "shells" tablosundan gelir, burada hesaplanmaz.
LP_SHELL_EFFECT = 0.0238


def load_hiqbind(csv, measurements=("kd", "ki"), sign="=", max_res=None,
                 test_frac=0.25, seed=0, exclude_ids=None, limit=None):
    """HiQBind meta verisinden id/smiles/seq/y semasinda train/test dondurur.

    `exclude_ids`: LP-PDBBind kimlikleri. Yazarlar ortusme yok diyor ama bu
    dogrulanir, varsayilmaz: kesisen her kimlik ATILIR ve kac tane oldugu
    yazilir. Sizinti kontrolu bu calismanin kimligidir.
    """
    d = pd.read_csv(csv)
    n0 = len(d)
    m = d["Binding Affinity Measurement"].astype(str).str.lower()
    d = d[m.isin([x.lower() for x in measurements])]
    n1 = len(d)
    d = d[d["Binding Affinity Sign"].astype(str) == sign]
    n2 = len(d)
    d = d.dropna(subset=["Log Binding Affinity", "Protein UniProtID", "Ligand SMILES"])
    d = d.copy()
    d["y"] = -d["Log Binding Affinity"].astype(float)
    d["res"] = pd.to_numeric(d["Resolution"], errors="coerce")
    if max_res is not None:
        d = d[d["res"].fillna(99.0) <= max_res]
    n3 = len(d)

    # PDBID basina tek kayit: en iyi cozunurluk, sonra zincir/kalinti sirasi
    d["_r"] = d["res"].fillna(9.9)
    d = d.sort_values(["PDBID", "_r", "Ligand Chain", "Ligand Residue Number"])
    d = d.drop_duplicates("PDBID", keep="first")
    n4 = len(d)

    d["id"] = d["PDBID"].astype(str).str.lower()
    d["smiles"] = d["Ligand SMILES"].astype(str)
    d["uni"] = d["Protein UniProtID"].astype(str).str.split(",").str[0]
    d["seq"] = d["uni"]            # dizi yok; kardes indeksi kapali calisir

    dropped = 0
    if exclude_ids:
        ex = {str(x).lower() for x in exclude_ids}
        before = len(d)
        d = d[~d["id"].isin(ex)]
        dropped = before - len(d)
    n5 = len(d)

    if limit:                      # yapi indirmeyi kisaltmak icin
        d = d.sample(n=min(limit, len(d)), random_state=seed)

    # protein duzeyinde bolme
    g = d.groupby("uni").size()
    unis = g.index.to_numpy().copy()
    np.random.RandomState(seed).shuffle(unis)
    cum = g.reindex(unis).cumsum()
    k = int((cum <= test_frac * len(d)).sum())
    test_unis = set(unis[:max(k, 1)])
    te = d[d["uni"].isin(test_unis)]
    tr = d[~d["uni"].isin(test_unis)]
    assert not (set(tr["uni"]) & set(te["uni"])), "protein bolmesi sizdiriyor"

    print(f"[hiqbind] {n0} satir -> olcum suzgeci {n1} -> isaret {n2} -> "
          f"deger/UniProt {n3} -> PDBID basina tek {n4} -> LP disi {n5}")
    if exclude_ids:
        print(f"[hiqbind] LP-PDBBind ile kesisen ve ATILAN kimlik: {dropped}")
    print(f"[hiqbind] egitim {len(tr)} ({tr['uni'].nunique()} protein), "
          f"test {len(te)} ({te['uni'].nunique()} protein), UniProt kesisimi 0")
    print(f"[hiqbind] pK medyan {d['y'].median():.2f}, sd {d['y'].std():.2f}, "
          f"cozunurluk medyan {d['res'].median():.2f} A")
    cols = ["id", "smiles", "seq", "y"]
    return {"train": tr[cols].reset_index(drop=True),
            "test": te[cols].reset_index(drop=True),
            "full": d[cols + ["uni", "res"]].reset_index(drop=True)}


def compare(effect, lo, hi, reference=LP_SHELL_EFFECT):
    """Tekrarin LP-PDBBind'deki olcumle ne ilgisi var, acikca yaz."""
    print("\n" + "=" * 66)
    print("BAGIMSIZ TEKRAR: kabuk merdiveninin geometri etkisi")
    print("=" * 66)
    print(f"  LP-PDBBind (bu calisma)  : {reference:+.4f} pK")
    print(f"  HiQBind (bagimsiz derlem): {effect:+.4f} pK  %95 [{lo:+.4f}, {hi:+.4f}]")
    exc0 = not (lo <= 0.0 <= hi)
    incr = lo <= reference <= hi
    if exc0 and incr:
        v = "TEKRARLANDI: aralik 0'i disliyor ve LP-PDBBind degerini iceriyor."
    elif exc0 and not incr:
        v = ("YON TEKRARLANDI, BOYUT FARKLI: aralik 0'i disliyor ama "
             "LP-PDBBind degerini dislyor.")
    elif not exc0 and not incr:
        v = "TEKRARLANMADI: aralik 0'i iceriyor, LP-PDBBind degerini disliyor."
    else:
        v = "SONUCSUZ: aralik hem 0'i hem referansi iceriyor."
    print(f"\n  KARAR: {v}")
    print("=" * 66)
    return v


def fetch_for(df, out, workers=12, report_every=500):
    """HiQBind kimlikleri icin RCSB'den yapi indirir.

    fetch_structures.main LP-PDBBind'i icinden okudugu icin dogrudan
    kullanilamaz; ama fetch_one(pdb_id, smiles, out_root) genel calisir ve
    ligandi SMILES ile esler, HiQBind de her kompleks icin SMILES veriyor.
    Zaten inmis yapilar atlanir, yani hucre yeniden calistirilabilir.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor
    from .fetch_structures import fetch_one
    os.makedirs(out, exist_ok=True)
    print(f"[hiqbind] {len(df)} kompleks -> {out} ({workers} paralel indirme)")
    t0, done = time.time(), []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_one, r.id, r.smiles, out) for r in df.itertuples()]
        for i, f in enumerate(futs):
            done.append(f.result())
            if (i + 1) % report_every == 0:
                print(f"  {i + 1}/{len(df)}  ({time.time() - t0:.0f}s)", flush=True)
    c = pd.Series([s for _, s in done]).value_counts()
    print("[hiqbind] indirme sonucu:")
    for k, v in c.items():
        print(f"  {k:<28} {v}")
    ok = sum(v for k, v in c.items() if str(k).startswith("tamam") or k == "zaten var")
    print(f"[hiqbind] kullanilabilir: {ok}/{len(df)} (%{100*ok/max(1,len(df)):.1f})")
    pd.DataFrame(done, columns=["id", "durum"]).to_csv(
        os.path.join(out, "_fetch_log.csv"), index=False)
    return c


def main(argv=None):
    p = argparse.ArgumentParser(description="HiQBind yukleyici")
    p.add_argument("--csv", default="hiqbind_metadata.csv")
    p.add_argument("--max_res", type=float, default=None)
    p.add_argument("--test_frac", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", default="hiqbind_split.csv")
    a = p.parse_args(argv)
    sp = load_hiqbind(a.csv, max_res=a.max_res, test_frac=a.test_frac,
                      seed=a.seed, limit=a.limit)
    sp["full"].to_csv(a.out, index=False)
    print(f"[hiqbind] {a.out} yazildi")


if __name__ == "__main__":
    main()
