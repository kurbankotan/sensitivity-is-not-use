r"""APA olarak dogrulanmis kaynaklari Vancouver bicimine cevirir.

Neden ayri dosya: refs.py'deki diziler OpenAlex/arXiv karsisinda TEK TEK
dogrulandi. Onlari elle yeniden yazmak her satirda yeni bir hata firsatidir.
Burada yalnizca BICIM degisir ve degisim dogrulanir: cevrilmis dizide yazar
soyadlari, yil, cilt/sayfa rakamlari ve DOI/arXiv kimligi aynen bulunmali.

Vancouver (Digital Discovery gonderim istegi):
    Soyad AB, Soyad CD. Baslik. Dergi Adi. 2010;31(2):455-461. doi: 10.x/y
Dergi adlari KISALTILMAZ; NLM kisaltmasini uydurmak dogrulanamaz bir sey
eklemek olurdu ve dergi zaten yayin oncesi kendi bicimine cevirecegini
soyluyor.
"""
import re

_YEAR = re.compile(r"^(?P<auth>.+?)\s\((?P<year>\d{4}[a-z]?)\)\.\s(?P<rest>.+)$", re.S)


def _authors(block):
    """'Trott, O., & Olson, A. J.' -> 'Trott O, Olson AJ'."""
    block = block.replace(", & ", ", ").replace(" & ", ", ")
    # 'Soyad, I. I.' parcalarini yakala; soyadlar bosluk/tire icerebilir
    parts, buf, out = [p.strip() for p in block.split(",")], [], []
    for p in parts:
        if not p:
            continue
        if re.fullmatch(r"(?:[A-Z]\.(?:-[A-Z]\.)*\s*)+", p) or p in ("Jr.", "III"):
            buf.append(p)
            out.append((buf[0], " ".join(buf[1:])))
            buf = []
        elif p == "et al.":
            out.append(("et al.", ""))
            buf = []
        else:
            if buf:                      # onceki yazarin inisyali yoktu
                out.append((buf[0], ""))
            buf = [p]
    if buf:
        out.append((buf[0], ""))
    res = []
    for surname, inits in out:
        if surname == "et al.":
            res.append("et al.")
            continue
        ini = re.sub(r"[.\s]", "", inits)          # 'A. J.' -> 'AJ', 'P.-J.' -> 'P-J'
        res.append(f"{surname} {ini}".strip())
    return ", ".join(res)


# Dergi makalesi kuyrugu: '..., 31(2), 455-461. https://doi.org/10.x/y'
# Dergi adi NOKTA ICEREMEZ. Serbest ".+?" kullanilirsa arama 0. konumda
# basarili olur, baslik da dergi grubunun icine girer ve basliktan sonra iki
# bosluk kalir. Bu oldu ve ciktiya baktigimda anlasildi.
_TAIL = re.compile(
    r"(?P<journal>[^.]+?),\s(?P<vol>\d+)(?:\((?P<iss>[^)]+)\))?,\s(?P<pages>[A-Za-z]?\d+(?:-\d+)?)\.\s*"
    r"(?:https://doi\.org/(?P<doi>\S+))?\s*$")


_NOYEAR = re.compile(r"^(?P<auth>[A-Z][A-Za-z'-]+,\s(?:[A-Z]\.\s*)+)(?P<rest>.+)$")


def to_vancouver(s, accessed=None):
    s = " ".join(s.split())
    m = _YEAR.match(s)
    if not m:
        # yili olmayan girdi (yazilim, web): yazar + baslik + URL + erisim tarihi
        n = _NOYEAR.match(s)
        if not n:
            return None, "yil parantezi bulunamadi"
        out = f"{_authors(n.group('auth').rstrip())}. {n.group('rest')}"
        if accessed:
            out += f" (accessed {accessed})"
        if not out.endswith("."):
            out += "."
        return _tidy(out), None
    auth = _authors(m.group("auth"))
    year, rest = m.group("year"), m.group("rest")

    t = _TAIL.search(rest)
    if t:
        head = rest[:t.start()].rstrip()           # baslik(lar), nokta ile biter
        j = t.group("journal").strip()
        vol = t.group("vol")
        iss = f"({t.group('iss')})" if t.group("iss") else ""
        pages = t.group("pages")
        doi = f" doi: {t.group('doi')}" if t.group("doi") else ""
        return _tidy(f"{auth}. {head} {j}. {year};{vol}{iss}:{pages}.{doi}"), None

    # Dergi kuyrugu yok: on baski, bildiri, kitap, yazilim. Yil, kunyenin
    # ardina ve arXiv/URL kuyrugunun ONUNE girer; sonuna atilirsa "...
    # https://arxiv.org/abs/1912.01703 2019." gibi sarkan bir yil kalir.
    rest = re.sub(r"\s*https://doi\.org/(\S+)\s*$", r" doi: \1", rest.rstrip())
    m2 = re.search(r"\s(arXiv:|https?://)", rest)
    if m2:
        out = f"{auth}. {rest[:m2.start()].rstrip()} {year}. {rest[m2.start():].strip()}"
        if not out.endswith("."):
            out += "."
    elif rest.endswith("."):
        out = f"{auth}. {rest[:-1]}; {year}."
    else:
        out = f"{auth}. {rest}; {year}."
    return _tidy(out), None


def _tidy(x):
    x = re.sub(r"\s+", " ", x).strip()
    x = x.replace("et al..", "et al.").replace(" .", ".")
    return re.sub(r"\.\.(?!\.)", ".", x)


def verify(apa, van):
    """Bicim degisti, ICERIK degismedi mi."""
    bad = []
    ids = re.findall(r"10\.\d{4,9}/\S+|arXiv:\d{4}\.\d{4,5}", apa)
    for i in ids:
        if i.rstrip(".") not in van:
            bad.append(f"kimlik dustu: {i}")
    year = re.search(r"\((\d{4})[a-z]?\)", apa)
    if year and year.group(1) not in van:
        bad.append(f"yil dustu: {year.group(1)}")
    for sur in re.findall(r"(?:^|,\s|&\s)([A-Z][A-Za-z'-]+),\s[A-Z]\.", apa):
        if sur not in van:
            bad.append(f"yazar dustu: {sur}")
    # Yalnizca KAYIP rakam hatadir. Erisim tarihi gibi eklemeler mesru.
    from collections import Counter
    a_d = Counter(re.findall(r"\d+", re.sub(r"10\.\d{4,9}/\S+", "", apa)))
    v_d = Counter(re.findall(r"\d+", re.sub(r"10\.\d{4,9}/\S+", "", van)))
    lost = a_d - v_d
    if lost:
        bad.append(f"rakam dustu: {dict(lost)}")
    return bad
