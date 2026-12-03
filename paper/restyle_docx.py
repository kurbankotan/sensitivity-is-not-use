# -*- coding: utf-8 -*-
"""Makale .docx dosyasini yeni stile cevirir:
   - 13 tablo uc cizgili akademik stile
   - gomulu sekiller yeni serif / mor-hardal render ile degistirilir
"""
import shutil, sys, zipfile, os
import docx
from PIL import Image
sys.path.insert(0, "/home/claude/work")
from tablestyle import three_line

FIGS = "/home/claude/work/figs"

# belge icindeki sira -> figures.py dosyasi
ORDER = ["fig1_design", "fig8_position", "fig7_resolution", "fig3_dose",
         "fig10_poscontrol", "fig12_shells", "fig5_controls", "fig2_decomposition",
         "fig4_forcing", "fig6_pose", "fig11_dissociation", "fig9_calibration",
         "fig13_noise"]


# kirik capraz atiflar: (aranan, yerine)
TEXT_FIXES = [
    ("Shell counts and features match Table 12 exactly.",
     "Shell counts and features match the leak-proof ladder of Figure 6 exactly."),
    # Sekil 1: bantlarin rengi artik anlam tasiyor
    ("Markers 1 and 2 change which residues are shown,",
     "The two stages that carry the distance channel are banded in gold and every "
     "other stage in purple. Markers 1 and 2 change which residues are shown,"),
    # Sekil 3: aralik rengi cozunurluk esigini kodluyor
    ("The shaded band is the magnitude of the effect under test.",
     "The shaded band is the magnitude of the effect under test, and the half-width "
     "of each interval is given at the right: intervals narrower than that effect "
     "are drawn in purple and wider ones in gold."),
]


def fix_text(d):
    """Paragraf metinlerindeki kirik atiflari duzeltir; run yapisini korur."""
    done = []
    for para in d.paragraphs:
        txt = para.text
        for old, new in TEXT_FIXES:
            if old in txt:
                # metni tek run'a toplamadan once hangi run'da oldugunu bul
                acc = ""
                spans = []
                for r in para.runs:
                    spans.append((len(acc), len(acc) + len(r.text), r))
                    acc += r.text
                i = acc.index(old); j = i + len(old)
                for a, b, r in spans:
                    if b <= i or a >= j:
                        continue
                    lo, hi = max(a, i) - a, min(b, j) - a
                    r.text = r.text[:lo] + (new if a <= i else "") + r.text[hi:]
                done.append(old)
    return done


def restyle(src, dst, replace_figs=True):
    shutil.copy(src, dst)
    d = docx.Document(dst)

    for t in d.tables:
        three_line(t._tbl)

    fix_text(d)

    if replace_figs:
        shapes = d.inline_shapes
        assert len(shapes) == len(ORDER), (len(shapes), len(ORDER))
        for sh, name in zip(shapes, ORDER):
            w, h = Image.open(f"{FIGS}/{name}.png").size
            cx = sh.width
            sh.height = int(round(cx * h / w))   # genislik sabit, yukseklik yeniden
    d.save(dst)

    if replace_figs:
        # medya baytlarini zip duzeyinde degistir
        tmp = dst + ".tmp"
        zin = zipfile.ZipFile(dst, "r")
        zout = zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED)
        swap = {f"word/media/image{i+1}.png": f"{FIGS}/{n}.png"
                for i, n in enumerate(ORDER)}
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename in swap:
                data = open(swap[it.filename], "rb").read()
            zout.writestr(it, data)
        zin.close(); zout.close()
        os.replace(tmp, dst)
    return dst


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    figs = "--nofigs" not in sys.argv
    restyle(src, dst, figs)
    print("yazildi:", dst)
