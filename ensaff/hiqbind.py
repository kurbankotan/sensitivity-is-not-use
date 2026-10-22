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
    # lig ve chain, arsivdeki kompleks klasoruyle TAM eslestirme icin tasinir;
    # build_records yalnizca id ve y okur, fazladan sutun zarar vermez.
    d["lig"] = d["Ligand Name"].astype(str)
    d["chain"] = d["Ligand Chain"].astype(str)
    cols = ["id", "smiles", "seq", "y", "lig", "chain"]
    return {"train": tr.assign(lig=tr["Ligand Name"].astype(str),
                               chain=tr["Ligand Chain"].astype(str))[cols]
                      .reset_index(drop=True),
            "test": te.assign(lig=te["Ligand Name"].astype(str),
                              chain=te["Ligand Chain"].astype(str))[cols]
                     .reset_index(drop=True),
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


ARCHIVE = "https://ndownloader.figshare.com/files/52379345"   # hiqbind.tar.gz, ~8.07 GB


def discover_layout(root, max_probe=40):
    """Arsivin dosya duzenini KESFEDER, varsaymaz.

    HiQBind'in figshare paketindeki klasor ve dosya adlandirmasi belgelenmemis
    durumda; bu oturumdan README indirilemedi. Duzeni tahmin edip pp_pat/lp_pat
    yazmak yerine, burada gercekten bakip cikariyoruz. Bulunamazsa anlasilir
    bicimde duruyor ve gordugu dosyalari yaziyor, boylece desen elle duzeltilebilir.

    (pp_pat, lp_pat) dondurur; ikisi de "{id}" yer tutucusu icerir.
    """
    import collections
    root = os.path.abspath(root)
    # PDB kimligi gibi gorunen (4 karakter) klasorleri ara, her derinlikte
    cand = []
    for dirpath, dirnames, filenames in os.walk(root):
        base = os.path.basename(dirpath)
        if len(base) == 4 and base[0].isdigit() and filenames:
            cand.append((dirpath, base, filenames))
            if len(cand) >= max_probe:
                break
    if not cand:
        listing = []
        for dirpath, dirnames, filenames in os.walk(root):
            listing.append(f"{os.path.relpath(dirpath, root)}: "
                           f"{dirnames[:4]} {filenames[:6]}")
            if len(listing) >= 12:
                break
        raise RuntimeError("PDB kimligi gibi klasor bulunamadi. Gorulenler:\n  "
                           + "\n  ".join(listing))

    pro = collections.Counter()
    lig = collections.Counter()
    for dirpath, base, files in cand:
        for f in files:
            low = f.lower()
            tmpl = f.replace(base, "{id}").replace(base.upper(), "{id}")
            if low.endswith((".pdb", ".cif")) and "ligand" not in low:
                pro[tmpl] += 1
            if low.endswith((".sdf", ".mol2")) and "protein" not in low:
                lig[tmpl] += 1
    if not pro or not lig:
        raise RuntimeError(
            f"protein veya ligand dosyasi tanimlanamadi.\n"
            f"  ornek klasor: {cand[0][0]}\n  icindekiler: {sorted(cand[0][2])[:12]}")

    # Tercih sirasi onemli ve rastgele birakilamaz. Bu calismada cep, 10 A
    # kesme ve en fazla 64 kalinti ile BIZIM tarafimizdan tanimlaniyor; arsivde
    # hazir kesilmis bir "pocket" dosyasi varsa onu kullanmak cep tanimini
    # degistirir ve LP-PDBBind kolu ile karsilastirmayi bozar. Bu yuzden
    # "protein" iceren ad acikca tercih edilir, "pocket" en sona atilir.
    def _rank(t):
        low = t.lower()
        return (0 if "protein" in low else (2 if "pocket" in low else 1), -pro[t], t)
    pro_t = sorted(pro, key=_rank)[0]
    lig_t = sorted(lig, key=lambda t: (-lig[t], t))[0]
    if "pocket" in pro_t.lower():
        print("[hiqbind] !! UYARI: yalnizca hazir kesilmis cep dosyasi bulundu. "
              "Cep tanimi LP kolundan farkli olur, karsilastirma esdeger degildir.")
    rel = os.path.relpath(cand[0][0], root)
    depth = rel.replace(cand[0][1], "{id}")
    pp = os.path.join(root, depth, pro_t)
    lp = os.path.join(root, depth, lig_t)
    print(f"[hiqbind] duzen kesfedildi ({len(cand)} klasor incelendi)")
    print(f"[hiqbind]   protein: {pro_t}   ({pro.most_common(3)})")
    print(f"[hiqbind]   ligand : {lig_t}   ({lig.most_common(3)})")
    print(f"[hiqbind]   pp_pat = {pp}")
    print(f"[hiqbind]   lp_pat = {lp}")
    return pp, lp


def coverage(df, pp_pat, lp_pat):
    """Kac kompleksin HEM protein HEM ligand dosyasi var."""
    ok = [r.id for r in df.itertuples()
          if os.path.exists(pp_pat.format(id=r.id)) and os.path.exists(lp_pat.format(id=r.id))]
    print(f"[hiqbind] kapsama: {len(ok)}/{len(df)} (%{100*len(ok)/max(1,len(df)):.1f})")
    return set(ok)


def eq_datasets(split, pp_pat, lp_pat, cache_dir=None, cutoff=10.0, max_res=64,
                val_frac=0.15, seed=0, arm="eq"):
    """HiQBind bolmesinden esdegisken ag veri kumeleri. Dogrulama bolmesi
    PROTEIN duzeyinde ayrilir (seq sutunu UniProt kimligini tasiyor)."""
    from .equiv import EquivDataset
    tr_all = split["train"]
    unis = tr_all["seq"].astype(str).unique().copy()
    np.random.RandomState(seed).shuffle(unis)
    g = tr_all.groupby("seq").size().reindex(unis).cumsum()
    k = int((g <= val_frac * len(tr_all)).sum())
    vset = set(unis[:max(k, 1)])
    va = tr_all[tr_all["seq"].isin(vset)].reset_index(drop=True)
    tr = tr_all[~tr_all["seq"].isin(vset)].reset_index(drop=True)
    assert not (set(tr["seq"]) & set(va["seq"])), "dogrulama bolmesi sizdiriyor"
    print(f"[hiqbind] esdegisken bolmeler: egitim {len(tr)}, dogrulama {len(va)}, "
          f"test {len(split['test'])}")
    mk = lambda df, nm: EquivDataset(
        df, pp_pat, lp_pat, nm, arm=arm, cutoff=cutoff, max_res=max_res,
        cache=(os.path.join(cache_dir, f"hqeq_{arm}_{nm}.npz") if cache_dir else None))
    return mk(tr, "train"), mk(va, "val"), mk(split["test"], "test")


# Arsivin gercek duzeni (v23 A bolumunde kesfedildi):
#   <kok>/raw_data_hiq_sm/<pdbid>/<stem>/<stem>_protein.pdb
#   <kok>/raw_data_hiq_sm/<pdbid>/<stem>/<stem>_ligand_refined.sdf
# burada <stem> = <pdbid>_<LIGAND>_<ZINCIR>_<KALINTI> seklinde.
# Ayrica raw_data_hiq_poly var: ligandi PEPTIT olan kompleksler. Bu calisma
# kucuk molekul baglanmasi uzerine, o yuzden YALNIZCA _sm kullanilir.
SUBSET_DIR = {"sm": "raw_data_hiq_sm", "poly": "raw_data_hiq_poly"}

# Protein icin "_protein.pdb": LP-PDBBind kolunda da ham protein kullaniliyor.
# "_protein_refined" ve "_protein_hetatm" farkli islemlerden gecmis surumlerdir
# ve kullanilsalar iki kol esdeger olmaz.
PROTEIN_PREF = ("_protein.pdb",)
# Ligand icin SDF gerekir (hat SDF okuyor). "_ligand_refined.sdf" HiQBind'in
# duzelttigi surumdur ve veri kumesinin varlik sebebi odur.
LIGAND_PREF = ("_ligand.sdf", "_ligand_refined.sdf")


def index_archive(root, flat, subset="sm", limit=None, min_complexes=1000):
    """Arsivi tarar ve her kompleks icin DUZ bir dizin kurar.

    Hattin her yerinde yapi deseni `<kok>/{id}/protein.pdb` ve
    `<kok>/{id}/ligand.sdf` bicimindedir (RCSB getiricisinin cikti duzeni).
    Arsiv ise iki kademeli ve dosya adlari komplekse gore degisiyor. Tek bir
    `{id}` yer tutucusu bunu ifade edemez, o yuzden kopyalamak yerine
    SEMBOLIK BAGLANTI ile duz bir dizin kuruyoruz: disk maliyeti sifir,
    hattin geri kalani hic degismiyor.

    Kompleks kimligi (stem) `<pdbid>_<LIGAND>_<ZINCIR>_<KALINTI>` olur.
    DataFrame dondurur: stem, pdbid, lig, chain, resid.
    """
    import pandas as pd
    sub = os.path.join(root, SUBSET_DIR[subset])
    assert os.path.isdir(sub), (
        f"{SUBSET_DIR[subset]} bulunamadi. Kokte gorulenler: "
        f"{sorted(os.listdir(root))[:8]}")
    os.makedirs(flat, exist_ok=True)

    rows, miss_p, miss_l = [], 0, 0
    pdbdirs = sorted(d for d in os.listdir(sub) if os.path.isdir(os.path.join(sub, d)))
    for pdbid in pdbdirs:
        pdir = os.path.join(sub, pdbid)
        for stem in sorted(os.listdir(pdir)):
            cdir = os.path.join(pdir, stem)
            if not os.path.isdir(cdir):
                continue
            files = set(os.listdir(cdir))
            pf = next((stem + x for x in PROTEIN_PREF if (stem + x) in files), None)
            lf = next((stem + x for x in LIGAND_PREF if (stem + x) in files), None)
            if pf is None:
                miss_p += 1
                continue
            if lf is None:
                miss_l += 1
                continue
            d = os.path.join(flat, stem)
            os.makedirs(d, exist_ok=True)
            for src, dst in ((pf, "protein.pdb"), (lf, "ligand.sdf")):
                link = os.path.join(d, dst)
                if not os.path.exists(link):
                    try:
                        os.symlink(os.path.join(cdir, src), link)
                    except FileExistsError:
                        pass
            parts = stem.split("_")
            rows.append({"stem": stem, "pdbid": parts[0],
                         "lig": parts[1] if len(parts) > 1 else "",
                         "chain": parts[2] if len(parts) > 2 else "",
                         "resid": parts[3] if len(parts) > 3 else ""})
            if limit and len(rows) >= limit:
                break
        if limit and len(rows) >= limit:
            break

    df = pd.DataFrame(rows)
    print(f"[hiqbind] {SUBSET_DIR[subset]}: {len(pdbdirs)} PDB girisi, "
          f"{len(df)} kompleks baglandi")
    if miss_p or miss_l:
        print(f"[hiqbind]   atlanan: protein yok {miss_p}, ligand SDF yok {miss_l}")
    assert len(df) >= min_complexes, (
        f"beklenenden cok az kompleks baglandi: {len(df)} < {min_complexes}")
    return df


def attach_stems(split_df, index_df):
    """Meta veri satirlarini arsivdeki kompleks klasorleriyle eslestirir.

    Eslestirme once (pdbid, ligand, zincir) uclusuyle denenir; tutmazsa ayni
    PDB girisinin herhangi bir kompleksine dusulur. Kimlik, duz dizindeki
    klasor adi (stem) olur; boylece yapi deseni `{id}/protein.pdb` kalir.
    """
    by3, by1 = {}, {}
    for r in index_df.itertuples():
        by3.setdefault((r.pdbid.lower(), str(r.lig).upper(), str(r.chain)), r.stem)
        by1.setdefault(r.pdbid.lower(), r.stem)
    out, exact, fallback = [], 0, 0
    for r in split_df.itertuples():
        pid = str(r.id).lower()
        k = (pid, str(getattr(r, "lig", "")).upper(), str(getattr(r, "chain", "")))
        st = by3.get(k)
        if st:
            exact += 1
        else:
            st = by1.get(pid)
            if st:
                fallback += 1
        out.append(st)
    d = split_df.copy()
    d["stem"] = out
    d = d[d["stem"].notna()].copy()
    d["id"] = d["stem"]
    print(f"[hiqbind] eslestirme: tam {exact}, PDB girisine dusen {fallback}, "
          f"eslesmeyen {len(split_df) - len(d)}")
    return d.drop(columns=["stem"])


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
