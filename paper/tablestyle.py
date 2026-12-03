# -*- coding: utf-8 -*-
"""Word tablolarini uc cizgili akademik (booktabs) stile cevirir.

Kalin ust cizgi, basligin altinda ince cizgi, kalin alt cizgi.
Dikey cizgi yok, dolgu yok, zebra yok.
"""
from docx.oxml.ns import qn
from lxml import etree

THICK = 8   # sekizde bir punto -> 1.0 pt
THIN  = 4   # 0.5 pt
PAD   = 60  # twip -> 3 pt hucre ici dusey bosluk


TBLPR_ORDER = ["w:tblStyle", "w:tblpPr", "w:tblOverlap", "w:bidiVisual",
               "w:tblStyleRowBandSize", "w:tblStyleColBandSize", "w:tblW", "w:jc",
               "w:tblCellSpacing", "w:tblInd", "w:tblBorders", "w:shd", "w:tblLayout",
               "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription"]

TCPR_ORDER = ["w:cnfStyle", "w:tcW", "w:gridSpan", "w:hMerge", "w:vMerge",
              "w:tcBorders", "w:shd", "w:noWrap", "w:tcMar", "w:textDirection",
              "w:tcFitText", "w:vAlign", "w:hideMark"]


def _reorder(parent, order):
    idx = {qn(t): i for i, t in enumerate(order)}
    kids = list(parent)
    kids.sort(key=lambda e: idx.get(e.tag, len(order)))
    for k in kids:
        parent.append(k)


def _mk(tag, **attr):
    e = etree.Element(qn(tag))
    for k, v in attr.items():
        e.set(qn("w:" + k), str(v))
    return e


def _drop(parent, *tags):
    for t in tags:
        for c in parent.findall(qn(t)):
            parent.remove(c)


def _get_or_add(parent, tag, index=0):
    e = parent.find(qn(tag))
    if e is None:
        e = _mk(tag)
        parent.insert(index, e)
    return e


def _borders(container, spec, tag="w:tcBorders"):
    """spec: {'top': sz or None, ...}; None -> nil"""
    _drop(container, tag)
    b = _mk(tag)
    order = ["top", "left", "bottom", "right", "insideH", "insideV"]
    for side in order:
        if side not in spec:
            continue
        sz = spec[side]
        e = _mk("w:" + side)
        if sz is None:
            e.set(qn("w:val"), "nil")
        else:
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:space"), "0")
            e.set(qn("w:color"), "000000")
        b.append(e)
    container.append(b)


def three_line(tbl, header_rows=1):
    tblPr = tbl.find(qn("w:tblPr"))
    if tblPr is None:
        tblPr = _mk("w:tblPr")
        tbl.insert(0, tblPr)

    # 1. Stilden gelen kosullu bicimlendirmeyi kapat (lacivert baslik, zebra)
    _drop(tblPr, "w:tblLook", "w:shd", "w:tblBorders", "w:tblCellMar")
    look = _mk("w:tblLook", val="0000", firstRow="0", lastRow="0",
               firstColumn="0", lastColumn="0", noHBand="1", noVBand="1")
    tblPr.append(look)

    # 2. Tablo duzeyinde yalniz ust ve alt cizgi
    _borders(tblPr, {"top": THICK, "left": None, "bottom": THICK,
                     "right": None, "insideH": None, "insideV": None},
             tag="w:tblBorders")

    # 3. Hucre ici dusey bosluk, cizgiler metne yapismasin
    mar = _mk("w:tblCellMar")
    for side, w in (("top", PAD), ("left", 108), ("bottom", PAD), ("right", 108)):
        e = _mk("w:" + side); e.set(qn("w:w"), str(w)); e.set(qn("w:type"), "dxa")
        mar.append(e)
    tblPr.append(mar)
    _reorder(tblPr, TBLPR_ORDER)

    rows = tbl.findall(qn("w:tr"))
    last = len(rows) - 1
    for ri, tr in enumerate(rows):
        # satir duzeyinde kosullu bicim izi birakma
        trPr = tr.find(qn("w:trPr"))
        if trPr is not None:
            _drop(trPr, "w:cnfStyle")
        for tc in tr.findall(qn("w:tc")):
            tcPr = _get_or_add(tc, "w:tcPr")
            _drop(tcPr, "w:cnfStyle", "w:shd")
            # dolguyu acikca temizle
            shd = _mk("w:shd", val="clear", color="auto", fill="auto")
            tcPr.append(shd)
            spec = {"top": None, "left": None, "bottom": None,
                    "right": None, "insideH": None, "insideV": None}
            if ri == header_rows - 1:
                spec["bottom"] = THIN          # basligin altinda ince cizgi
            if ri == 0:
                spec["top"] = THICK            # kalin ust cizgi
            if ri == last:
                spec["bottom"] = THICK         # kalin alt cizgi
            _borders(tcPr, spec)
            _reorder(tcPr, TCPR_ORDER)
            # hucre metni sola hizali olsun; iki yana yaslama cirkin bosluk yapiyor
            for p in tc.findall(qn("w:p")):
                pPr = _get_or_add(p, "w:pPr")
                _drop(pPr, "w:jc")
                pPr.append(_mk("w:jc", val="left"))
                rPr = pPr.find(qn("w:rPr"))
                if rPr is not None:
                    pPr.append(rPr)        # rPr pPr icinde en sonda durmali
            # baslik satirinin yazi rengini acikca siyah yap
            if ri < header_rows:
                for p in tc.findall(qn("w:p")):
                    for r in p.findall(qn("w:r")):
                        rPr = _get_or_add(r, "w:rPr")
                        _drop(rPr, "w:color")
                        rPr.append(_mk("w:color", val="000000"))
    # baslik satirini sayfa basinda tekrarla
    for tr in rows[:header_rows]:
        trPr = _get_or_add(tr, "w:trPr")
        _drop(trPr, "w:tblHeader")
        trPr.append(_mk("w:tblHeader"))
