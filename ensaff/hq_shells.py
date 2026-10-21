r"""HiQBind uzerinde kabuk merdiveni: bagimsiz tekrar.

LP-PDBBind'de olculen tek iki-duzeyli pozitif bulgu, temas sayimi modelinde
kabuk sayisini 5'ten 0'a indirmenin 0.0238 pK'ye mal olmasidir. Burada ayni
olcum, PDBbind ile ortusmeyen bir derlemde (HiQBind) bastan yapilir.

Kritik nokta: model HiQBind uzerinde SIFIRDAN egitilir. LP-PDBBind'de
egitilmis bir modelin HiQBind'e aktarilmasi degildir; o bir transfer testi
olurdu ve dizi benzerligi uzerinden sizinti tartismasi acardi. Burada iki
derlem birbirinden tamamen bagimsiz olcumler verir.

Protokol LP-PDBBind'dekiyle ayni tutulur: ayni ozellik tanimi (5 kalinti
sinifi x 5 ligand atom sinifi x kabuk), ayni kabuk merdiveni (0/1/2/3/5),
ayni orman (500 agac, min_samples_leaf=2), ayni bes tohum, ayni iki duzeyli
anlamlilik kurali (kompleks duzeyinde eslesmis bootstrap VE tohum duzeyinde
Welch, ikisi birden anlamli olmadikca etki gercek sayilmaz).
"""
import json
import os

import numpy as np

from .ccdyn import build_records, featurize, fit_predict, paired_bootstrap, edges_for
from .hiqbind import LP_SHELL_EFFECT, compare

SHELLS = (0, 1, 2, 3, 5)


def _rmse(y, p):
    return float(np.sqrt(((p - y) ** 2).mean()))


def _welch(a, b):
    """Welch t testi, bes tohumluk orneklere uygun sekilde t dagilimiyla.

    Normal yaklasiklik (erfc) burada yanlistir: bes tohumda serbestlik derecesi
    sekiz civarindadir ve normal kuyruk p'yi oldugundan kucuk gosterir.
    scipy sklearn'in zorunlu bagimliligidir, yani her zaman vardir.
    """
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std(ddof=1) == 0 and b.std(ddof=1) == 0:
        return 0.0, 1.0, float(len(a) + len(b) - 2)
    r = stats.ttest_ind(b, a, equal_var=False)
    va, vb, na, nb = a.var(ddof=1), b.var(ddof=1), len(a), len(b)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    return float(r.statistic), float(r.pvalue), float(df)


def build(split, pp_pat, lp_pat, cutoff=10.0, max_res=64, cache_dir=None, tag="hq"):
    """Yapilari BIR KEZ ayristirir. Alt orneklem denemeleri bunu paylasir.

    Ayristirma bu islemin en pahali adimidir; alt orneklem basina tekrar
    etmek ayni dosyalari uc kez okumak demektir ve hicbir sey kazandirmaz,
    cunku alt orneklem ayni kayitlarin bir ALT KUMESIDIR.
    """
    mk = lambda df, nm: build_records(
        df, pp_pat, lp_pat, nm, cutoff=cutoff, max_res=max_res,
        want_siblings=False,                      # kardes konformasyonu gerekmez
        cache=(os.path.join(cache_dir, f"{tag}_{nm}.npz") if cache_dir else None))
    return mk(split["train"], "train"), mk(split["test"], "test")


def run(split, pp_pat, lp_pat, out, shells=SHELLS, seeds=(0, 1, 2, 3, 4),
        cutoff=10.0, max_res=64, cache_dir=None, recs=None, reference=LP_SHELL_EFFECT):
    """`recs` verilirse yapilar yeniden ayristirilmaz; (train_recs, test_recs)."""
    os.makedirs(out, exist_ok=True)
    if recs is not None:
        tr, te = recs
    else:
        tr, te = build(split, pp_pat, lp_pat, cutoff, max_res, cache_dir)
    print(f"[hq] kayit: egitim {len(tr)}, test {len(te)}")

    res, preds = {}, {}
    for k in shells:
        Xtr, ytr, _ = featurize(tr, n_shell=k)
        Xte, yte, ite = featurize(te, n_shell=k)
        P = fit_predict(Xtr, ytr, {"test": (Xte, yte, ite)}, seeds=seeds)["test"]
        ens = P.mean(0)
        per = [_rmse(yte, p) for p in P]
        res[k] = {"n_feat": int(Xtr.shape[1]), "edges": list(edges_for(k)),
                  "ens_rmse": _rmse(yte, ens),
                  "seed_mean": float(np.mean(per)), "seed_sd": float(np.std(per, ddof=1)),
                  "seeds": [float(x) for x in per]}
        preds[k] = ens
        print(f"[hq] kabuk {k}: {Xtr.shape[1]:>3} ozellik, topluluk {res[k]['ens_rmse']:.4f}, "
              f"tohum {res[k]['seed_mean']:.4f} +/- {res[k]['seed_sd']:.4f}")
        np.savez(os.path.join(out, f"shell{k}.npz"), y=yte, p=ens, ids=ite)

    # 0 kabuk ile 5 kabugun karsilastirmasi: geometrinin bedeli
    a, b = min(shells), max(shells)       # a = en az geometri, b = tam geometri
    yte = np.load(os.path.join(out, f"shell{b}.npz"))["y"]
    bs = paired_bootstrap(yte, preds[b], preds[a])     # (az geometri) - (tam)
    t, p, df = _welch(res[b]["seeds"], res[a]["seeds"])
    effect = bs["diff"]
    print(f"\n[hq] {a} kabuk eksi {b} kabuk: {effect:+.4f} pK "
          f"[{bs['ci95'][0]:+.4f}, {bs['ci95'][1]:+.4f}] | tohum duzeyi Welch "
          f"t = {t:.2f}, p = {p:.2g} (df {df:.1f})")
    two_level = bs["significant"] and p < 0.05
    print(f"[hq] iki duzey de anlamli mi: {'EVET' if two_level else 'HAYIR'}")
    verdict = compare(effect, bs["ci95"][0], bs["ci95"][1], reference=reference)

    summary = {"shells": {str(k): v for k, v in res.items()},
               "effect": effect, "ci95": bs["ci95"],
               "welch_t": t, "welch_p": p, "welch_df": df,
               "two_level_significant": bool(two_level),
               "reference_lp": reference, "verdict": verdict,
               "n_train": len(tr), "n_test": len(te)}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    return summary
