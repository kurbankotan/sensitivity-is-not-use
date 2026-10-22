"""Makale ve destekleyici bilgi uzerinde makine ile dogrulanabilir her kurali sinar.

SI ayrimindan sonra iki belge var ve aralarinda capraz gondermeler oldugu icin
kontroller ikisini birlikte gormek zorunda: ana metin "Table S2" diyorsa o
tablo SI'da bulunmali, SI "Figure 12" diyorsa o sekil ana metinde bulunmali.
Tek belge denetleyen bir betik bu iki hatayi da goremez.
"""
import docx, re, sys

# Yollar argumanla verilebilir; varsayilanlar yazarin kendi cikti dizini.
# Depoya konan surumun calistirilabilir olmasi icin sabit yol birakilmadi.
_D = "/mnt/user-data/outputs"
MAIN = sys.argv[1] if len(sys.argv) > 1 else _D + "/EnsAff_Geometry_paper_EN.docx"
SI = sys.argv[2] if len(sys.argv) > 2 else _D + "/EnsAff_Supporting_Information.docx"

FAIL = []


def ck(name, ok, extra=""):
    print(("  GECTI  " if ok else "  KALDI  ") + name + ("  " + extra if extra else ""))
    if not ok:
        FAIL.append(name)


def read(path):
    d = docx.Document(path)
    paras = [p.text for p in d.paragraphs]
    alltxt = "\n".join(paras)
    for t in d.tables:
        for r in t.rows:
            for c in r.cells:
                alltxt += "\n" + c.text
    return d, paras, alltxt


dm, pm, tm = read(MAIN)
ds, pspar, ts = read(SI)
both = tm + "\n" + ts


def nums(paras, pref, s=""):
    """Baslik numaralari: pref='Table', s='' ana metin, s='S' destekleyici."""
    pat = rf"^{pref} {s}(\d+)\." if s else rf"^{pref} (\d+)\."
    return [int(x) for x in re.findall(pat, "\n".join(paras), re.M)]


print("A. Bicim")
ck("cozulmemis gonderme yok", not re.search(r"@[TFS]?\{", both),
   str(re.findall(r"@[TFS]?\{[a-z0-9_]+\}", both)[:4]))
bad = sorted({c for c in both if c in "—–"})
ck("Kural 13: uzun/orta tire yok", not bad, repr(bad))
nonascii = sorted({c for c in both if ord(c) > 127})
ck("yalnizca ASCII", not nonascii, repr(nonascii[:8]))

print("\nB. Ana metin numaralandirmasi")
tn, fn = nums(pm, "Table"), nums(pm, "Figure")
ck("tablo basliklari 1..n sirali", tn == list(range(1, len(tn) + 1)), str(tn))
ck("sekil basliklari 1..n sirali", fn == list(range(1, len(fn) + 1)), str(fn))
refs = [int(m) for m in re.findall(r"^\[(\d+)\] ", "\n".join(pm), re.M)]
ck("kaynaklar 1..n bitisik", refs == list(range(1, len(refs) + 1)), f"{len(refs)} kaynak")
ck("gomulu gorsel = sekil sayisi", len(dm.inline_shapes) == len(fn),
   f"{len(dm.inline_shapes)} gorsel / {len(fn)} baslik")

print("\nC. Destekleyici bilgi numaralandirmasi")
stn, sfn = nums(pspar, "Table", "S"), nums(pspar, "Figure", "S")
ck("SI tablo basliklari S1..Sn sirali", stn == list(range(1, len(stn) + 1)), str(stn))
ck("SI sekil basliklari S1..Sn sirali", sfn == list(range(1, len(sfn) + 1)), str(sfn))
ssec = [int(x) for x in re.findall(r"^S(\d+)\. ", "\n".join(pspar), re.M)]
ck("SI bolumleri S1..Sn sirali", ssec == list(range(1, len(ssec) + 1)), str(ssec))
ck("SI'da gomulu gorsel = SI sekil sayisi", len(ds.inline_shapes) == len(sfn),
   f"{len(ds.inline_shapes)} / {len(sfn)}")
ck("SI'da ana metnin tablo numaralandirmasi yok", not nums(pspar, "Table"),
   str(nums(pspar, "Table")))


def body(paras):
    """Baslik satirlarinin kendisi atif sayilmaz."""
    return "\n".join(p for p in paras
                     if not re.match(r"^(Table|Figure) S?\d+\.", p))


bm, bs = body(pm), body(pspar)
used_t = {int(x) for x in re.findall(r"\bTable (\d+)\b", bm + "\n" + bs)}
used_f = {int(x) for x in re.findall(r"\bFigure (\d+)\b", bm + "\n" + bs)}
used_st = {int(x) for x in re.findall(r"\bTable S(\d+)\b", bm + "\n" + bs)}
used_sf = {int(x) for x in re.findall(r"\bFigure S(\d+)\b", bm + "\n" + bs)}
used_ss = {int(x) for x in re.findall(r"\bSection S(\d+)\b", bm + "\n" + bs)}

print("\nD. Capraz gondermeler (iki belge birlikte)")
ck("her ana tabloya atif var", set(tn) <= used_t, str(set(tn) - used_t))
ck("her ana sekle atif var", set(fn) <= used_f, str(set(fn) - used_f))
ck("olmayan ana tabloya atif yok", used_t <= set(tn), str(used_t - set(tn)))
ck("olmayan ana sekle atif yok", used_f <= set(fn), str(used_f - set(fn)))
ck("her SI tablosuna atif var", set(stn) <= used_st, str(set(stn) - used_st))
ck("olmayan SI tablosuna atif yok", used_st <= set(stn), str(used_st - set(stn)))
ck("olmayan SI sekline atif yok", used_sf <= set(sfn), str(used_sf - set(sfn)))
ck("her SI bolumune atif var", set(ssec) <= used_ss, str(set(ssec) - used_ss))
ck("olmayan SI bolumune atif yok", used_ss <= set(ssec), str(used_ss - set(ssec)))

cited = {int(x) for m in re.findall(r"\[([\d, ]+)\]", both)
         for x in m.split(",") if x.strip().isdigit()}
ck("olmayan kaynaga atif yok", not (cited - set(refs)), str(sorted(cited - set(refs))[:5]))

secs = set(re.findall(r"^(\d+(?:\.\d+)?)[ .]", "\n".join(pm), re.M))
refsec = set(re.findall(r"Section (\d+\.\d+)", both))
ck("sarkan bolum gondermesi yok", refsec <= secs, str(sorted(refsec - secs)))

wm = len(re.findall(r"\b\w+\b", "\n".join(pm)))
ws = len(re.findall(r"\b\w+\b", "\n".join(pspar)))
print(f"\n  ana metin: {wm} kelime (kaynakca dahil), {len(tn)} tablo, {len(fn)} sekil, "
      f"{len(refs)} kaynak")
print(f"  destekleyici: {ws} kelime, {len(stn)} tablo, {len(sfn)} sekil, {len(ssec)} bolum")
print("\n" + ("TUM KONTROLLER GECTI" if not FAIL else f"KALAN: {FAIL}"))
sys.exit(1 if FAIL else 0)
