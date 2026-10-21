r"""Benjamini-Hochberg cokluk duzeltmesi.

Makalede tohum duzeyinde bildirilen her Welch testi burada toplanir ve
duzeltme ONCEDEN BELIRLENEN ailelere gore uygulanir. Aileler konuya gore
ayrilir, cunku farkli sorulari sinayan testleri tek ailede toplamak hem
istatistiksel olarak gereksiz muhafazakar hem de kavramsal olarak yanlistir:
"geometri katki yapiyor mu" ile "cep secimi onemli mi" ayri sorulardir.

Kural 14: buradaki her p degeri makaledeki bir tablodan gelir; hicbiri burada
yeniden hesaplanmaz. Yanindaki yorum hangi bolumden geldigini soyler.
"""

# (ad, p, aile, makaledeki okuma)
TESTS = [
    # --- geometri ailesi: uc boyutlu duzenleme katki yapiyor mu
    ("Pair representation, constant distances",      0.86,   "geometry", "no difference"),
    ("Pair representation, permuted distances",      0.71,   "geometry", "no difference"),
    ("Voxel network, scrambled positions",           0.51,   "geometry", "no difference"),
    ("Equivariant network, constant distances",      0.92,   "geometry", "no difference"),
    ("Contact counts, shell ladder 0 against 5",     4e-6,   "geometry", "worse without"),
    # --- bilesim / cep ailesi: hangi kalintilar secildigi onemli mi
    ("Pair representation, random pocket",           0.02,   "pocket",   "worse"),
    ("Voxel network, random pocket",                 0.29,   "pocket",   "no difference"),
    # --- zorlama ailesi
    ("Forced arm against unmodified arm",            0.66,   "forcing",  "no difference"),
    # --- hareketlilik ailesi
    ("B-factor features",                            0.87,   "mobility", "no difference"),
]

# Yorumlanmadan bildirilen, karistirilmis kol. Aileye DAHIL EDILMEZ cunku
# makale bundan sonuc cikarmiyor; burada yalnizca kayit icin tutulur.
CONFOUNDED = [("Equivariant network, scrambled positions (confounded)", 0.011, "geometry")]

Q = 0.05


def bh(ps, q=Q):
    """Benjamini-Hochberg adim-yukari. Reddedilenlerin indeksini ve esikleri verir."""
    n = len(ps)
    order = sorted(range(n), key=lambda i: ps[i])
    k = 0
    for rank, i in enumerate(order, start=1):
        if ps[i] <= q * rank / n:
            k = rank
    reject = set(order[:k])
    crit = [q * r / n for r in range(1, n + 1)]
    # duzeltilmis p (BH q degeri), monoton hale getirilir
    adj = [0.0] * n
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, ps[i] * n / rank)
        adj[i] = min(prev, 1.0)
    return reject, crit, adj


def run(verbose=True):
    fams = {}
    for name, p, fam, read in TESTS:
        fams.setdefault(fam, []).append((name, p, read))

    out = {}
    for fam, items in sorted(fams.items()):
        ps = [p for _, p, _ in items]
        rej, crit, adj = bh(ps)
        out[fam] = [{"name": n, "p": p, "q": a, "reject": i in rej, "reading": r}
                    for i, ((n, p, r), a) in enumerate(zip(items, adj))]

    # muhafazakar duyarlilik: butun aileler tek ailede toplanirsa
    allit = [(n, p, r) for _, items in sorted(fams.items()) for n, p, r in items]
    ps = [p for _, p, _ in allit]
    rej, _, adj = bh(ps)
    out["_pooled"] = [{"name": n, "p": p, "q": a, "reject": i in rej, "reading": r}
                      for i, ((n, p, r), a) in enumerate(zip(allit, adj))]

    if verbose:
        for fam in sorted(fams):
            print(f"\n=== aile: {fam}  (q = {Q}) ===")
            for r in sorted(out[fam], key=lambda x: x["p"]):
                mark = "ANLAMLI " if r["reject"] else "anlamsiz"
                print(f"  {mark}  p = {r['p']:<9.3g} BH q = {r['q']:<9.3g} {r['name']}")
        print(f"\n=== muhafazakar: butun testler tek aile (n = {len(allit)}) ===")
        for r in sorted(out["_pooled"], key=lambda x: x["p"]):
            mark = "ANLAMLI " if r["reject"] else "anlamsiz"
            print(f"  {mark}  p = {r['p']:<9.3g} BH q = {r['q']:<9.3g} {r['name']}")
        print(f"\n=== aileye alinmayan (yorumlanmayan kol) ===")
        for n, p, fam in CONFOUNDED:
            print(f"  p = {p:<9.3g} {n}")

        print("\n--- DEGISEN SONUC VAR MI ---")
        changed = []
        for fam in sorted(fams):
            for r in out[fam]:
                claimed = r["reading"] != "no difference"
                if claimed != r["reject"]:
                    changed.append((fam, r))
        if not changed:
            print("  yok: duzeltme once ve sonra ayni sonuclar.")
        for fam, r in changed:
            print(f"  {fam}: '{r['name']}' makalede '{r['reading']}' okunuyor, "
                  f"BH sonrasi {'anlamli' if r['reject'] else 'ANLAMSIZ'} (q = {r['q']:.3g})")
    return out


if __name__ == "__main__":
    run()
