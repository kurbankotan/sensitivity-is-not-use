r"""Defterlerin icine gomulu modul kopyalarini paket kaynagiyla esitler.

Neden var: Colab defterleri modulleri `%%writefile ensaff/x.py` hucreleriyle
kendi iclerine yaziyor. Yani her defter paketin BIR KOPYASINI tasiyor. Paket
dosyasini diskte degistirmek defterin icindekini degistirmez; defter eski kodu
yazmaya devam eder ve kullanici "module has no attribute ..." hatasi alir.
Tam olarak bu oldu: hq_shells.build() eklendi, v20 ve v21 eski kopyayi
tasimaya devam etti.

Kullanim:
    python tools/sync_notebooks.py --check     # yalnizca bildir, degistirme
    python tools/sync_notebooks.py             # esitle

--check sifirdan farkli donerse bir defter eski kopya tasiyor demektir.
Her defter teslimatindan once calistirilmalidir.
"""
import argparse
import glob
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG = ROOT / "ensaff"


def module_source(rel):
    """`ensaff/x.py` -> diskteki kaynak, yoksa None."""
    f = ROOT / rel
    return f.read_text(encoding="utf-8") if f.exists() else None


def process(path, write):
    nb = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    stale, checked, changed = [], 0, False
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c["source"])
        if not src.startswith("%%writefile "):
            continue
        first, _, body = src.partition("\n")
        rel = first.replace("%%writefile ", "").strip()
        disk = module_source(rel)
        if disk is None:
            continue
        checked += 1
        if body.strip() != disk.strip():
            stale.append(rel)
            if write:
                c["source"] = ("%%writefile " + rel + "\n" + disk).splitlines(keepends=True)
                changed = True
    name = os.path.basename(path)
    if stale:
        print(f"  {name}: {len(stale)}/{checked} ESKI -> {', '.join(stale)}"
              + ("  [esitlendi]" if write else ""))
    else:
        print(f"  {name}: {checked}/{checked} guncel")
    if changed:
        pathlib.Path(path).write_text(
            json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(stale)


# (desen, isaret, kapsam, aciklama)
#   kapsam "logic": yalnizca defter mantigi hucrelerinde ara. %%writefile
#   hucreleri modul KAYNAGIDIR, defter mantigi degil; onlarda aranirsa
#   modulun kendi belgesindeki ornek komut isareti karsilar ve kontrol
#   bos yere tatmin olur. Bu tuzaga iki kez dusuldu.
#   kapsam "any": modul yazma hucresinin VARLIGI aranir, orada bakilir.
PREREQ = [
    # f-string kaynaginda {id} iki parantezle durur: {{id}}. Tek parantez
    # arayan desen hicbir zaman eslesmez ve kontrol sessizce gecer.
    (r"\{STRUCT\}/\{\{?id\}\}?/protein\.pdb", "ensaff.fetch_structures", "logic",
     "LP-PDBBind yapi desenini kullaniyor ama yapi indirme CAGRISI yok"),
    (r"HQSTRUCT.*\{\{?id\}\}?/protein\.pdb|hiqbind\.fetch_for\(", "hiqbind.fetch_for(", "logic",
     "HiQBind yapi desenini RCSB yolundan kullaniyor ama indirme CAGRISI yok"),
    # Arsiv yolu: index_archive cagriliyorsa arsivin inmesi ve acilmasi gerekir.
    (r"hiqbind\.index_archive\(", "hiqbind.ARCHIVE", "logic",
     "index_archive cagriliyor ama arsiv indirme adimi yok"),
    (r"hiqbind\.attach_stems\(", "hiqbind.index_archive(", "logic",
     "attach_stems cagriliyor ama index_archive cagrilmamis"),
    (r"hq_shells\.", "%%writefile ensaff/hq_shells.py", "any",
     "hq_shells cagriliyor ama modul yazma hucresi yok"),
    (r"\bhiqbind\.", "%%writefile ensaff/hiqbind.py", "any",
     "hiqbind cagriliyor ama modul yazma hucresi yok"),
    (r"\bpaired\.(run_pairs|report|_loader)", "%%writefile ensaff/paired.py", "any",
     "paired cagriliyor ama modul yazma hucresi yok"),
    (r"\bdrive_push\(|\bdrive_pull\(", "def drive_push", "logic",
     "drive_push/drive_pull cagriliyor ama kurulum hucresi yok"),
]


def preflight(path):
    """Bir hucrenin cagirdigi seyi hazirlayan hucre deftere girmis mi.

    Bu kontrol iki kez lazim oldu: v21 ilk kurulusunda yapi indirme hucresi
    dilimin disinda kalmisti ve build_records butun kompleksleri sessizce
    atlayip anlamsiz bir sklearn hatasiyla patladi.
    """
    import re as _re
    nb = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    srcs = ["".join(c["source"]) for c in nb.get("cells", [])]
    logic = "\n".join(x for x in srcs if not x.startswith("%%writefile "))
    whole = "\n".join(srcs)
    missing = []
    for pat, marker, scope, why in PREREQ:
        hay = logic if scope == "logic" else whole
        if _re.search(pat, logic) and marker not in hay:
            missing.append(why)
    # Modullerin BIRBIRINE bagimliligi: bir %%writefile hucresi varsa, o
    # modulun "from .x import" ettigi her modulun yazma hucresi de olmali.
    # Elle liste tutmak yerine kaynagin kendi importlarindan cikarilir;
    # hq_shells hiqbind'i ice aktariyor ve bu baglanti elle gozden kacmisti.
    written = {}
    for x in srcs:
        if x.startswith("%%writefile ensaff/"):
            rel = x.split("\n", 1)[0].replace("%%writefile ", "").strip()
            written[pathlib.Path(rel).stem] = x
    for mod, body in written.items():
        for dep in set(_re.findall(r"^\s*from \.(\w+) import", body, _re.M)):
            if dep not in written:
                missing.append(f"ensaff/{mod}.py yaziliyor ama ice aktardigi "
                               f"ensaff/{dep}.py yazma hucresi yok")
    name = os.path.basename(path)
    if missing:
        print(f"  {name}: EKSIK ONKOSUL")
        for w in missing:
            print(f"      - {w}")
    else:
        print(f"  {name}: onkosullar tamam")
    return len(missing)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="degistirme, yalnizca bildir")
    ap.add_argument("--preflight", action="store_true", help="eksik onkosul hucresi ara")
    ap.add_argument("paths", nargs="*", help="defterler (bos ise notebooks/*.ipynb)")
    a = ap.parse_args(argv)
    paths = a.paths or sorted(glob.glob(str(ROOT / "notebooks" / "*.ipynb")))
    if not paths:
        print("defter bulunamadi")
        return 0
    if a.preflight:
        print("Onkosul hucreleri denetleniyor")
        miss = sum(preflight(p) for p in paths)
        print("\nEksik onkosul yok." if not miss else f"\n{miss} eksik onkosul.")
        return 1 if miss else 0
    print("Defterlere gomulu modul kopyalari denetleniyor"
          + (" (yalnizca bildirim)" if a.check else ""))
    total = sum(process(p, write=not a.check) for p in paths)
    if total and a.check:
        print(f"\n{total} eski kopya var. Esitlemek icin --check olmadan calistirin.")
    elif total:
        print(f"\n{total} kopya esitlendi.")
    else:
        print("\nHepsi guncel.")
    return 1 if (total and a.check) else 0


if __name__ == "__main__":
    sys.exit(main())
