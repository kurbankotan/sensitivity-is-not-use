# -*- coding: utf-8 -*-
r"""Makalenin istatistik protokolunun aynisi, AEV-PLIG kollarina uygulanmis.

Kural: bir etki, ancak esli onyukleme araligi sifiri disarida birakiyorsa VE
tohum basina Welch sinavi de ayni yone isaret ediyorsa gercek sayilir. Ikisi
ayrismiyorsa sonuc "belirsiz" olarak raporlanir, "anlamli degil" olarak degil.

Esli onyukleme, iki kolun ORTAK skorladigi kompleksler uzerinde yapilir.
Bir kolda dusen kompleksler disarida birakilir, cunku farkli ornekler
uzerinden hesaplanmis iki RMSE'yi cikarmak farki sisirir.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np


def _load_arm(out_dir, arm, seeds):
    runs = {}
    for s in seeds:
        f = os.path.join(out_dir, f"{arm}_s{s}_test.npz")
        if os.path.exists(f):
            z = np.load(f, allow_pickle=True)
            runs[s] = {"pid": [str(p) for p in z["pid"]],
                       "pred": z["pred"], "true": z["true"]}
    return runs


def _rmse(e):
    return float(np.sqrt(np.mean(e)))


def paired_bootstrap(err_a, err_b, n_boot=2000, seed=0):
    """Esli onyukleme: RMSE(b) - RMSE(a) icin nokta tahmini ve %95 aralik."""
    rng = np.random.default_rng(seed)
    n = len(err_a)
    point = _rmse(err_b) - _rmse(err_a)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[i] = _rmse(err_b[idx]) - _rmse(err_a[idx])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"d": point, "lo": float(lo), "hi": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def welch(xs, ys):
    """Tohum basina Welch t sinavi; kucuk n icin scipy olmadan."""
    from math import sqrt
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    nx, ny = len(xs), len(ys)
    if nx < 2 or ny < 2:
        return {"t": None, "p": None, "df": None}
    vx, vy = xs.var(ddof=1), ys.var(ddof=1)
    se = sqrt(vx / nx + vy / ny)
    if se == 0:
        return {"t": None, "p": None, "df": None}
    t = (ys.mean() - xs.mean()) / se
    df = (vx / nx + vy / ny) ** 2 / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1))
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(t), df))
    except Exception:
        p = None
    return {"t": float(t), "p": p, "df": float(df)}


def benjamini_hochberg(pvals, q=0.05):
    """BH duzeltmesi; girdi {ad: p}, cikti {ad: duzeltilmis q}."""
    items = [(k, v) for k, v in pvals.items() if v is not None]
    if not items:
        return {}
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        prev = min(prev, p * m / (i + 1))
        out[k] = float(prev)
    return out


def compare(out_dir, seeds=(0, 1, 2, 3, 4), reference="full",
            arms=("far", "mismatch"), n_boot=2000):
    ref_runs = _load_arm(out_dir, reference, seeds)
    if not ref_runs:
        raise RuntimeError(f"{reference} kolunun kosusu bulunamadi: {out_dir}")

    # Toplulugu kur: tohumlar uzerinde ortalama tahmin, ortak kimlikler uzerinde
    def ensemble(runs):
        common = set(runs[list(runs)[0]]["pid"])
        for r in runs.values():
            common &= set(r["pid"])
            
        common = sorted(common)
        preds = []
        for r in runs.values():
            m = dict(zip(r["pid"], r["pred"]))
            preds.append(np.array([m[p] for p in common]))
        truth = dict(zip(runs[list(runs)[0]]["pid"], runs[list(runs)[0]]["true"]))
        return common, np.mean(preds, axis=0), np.array([truth[p] for p in common])

    result, pvals = {}, {}
    ref_ids, ref_pred, ref_true = ensemble(ref_runs)
    result[reference] = {
        "ensemble_rmse": _rmse((ref_pred - ref_true) ** 2),
        "per_seed_rmse": [_rmse((r["pred"] - r["true"]) ** 2) for r in ref_runs.values()],
        "n": len(ref_ids)}

    for arm in arms:
        runs = _load_arm(out_dir, arm, seeds)
        if not runs:
            continue
        ids, pred, true = ensemble(runs)
        shared = sorted(set(ids) & set(ref_ids))
        if not shared:
            continue
        ia = {p: i for i, p in enumerate(ref_ids)}
        ib = {p: i for i, p in enumerate(ids)}
        ea = np.array([(ref_pred[ia[p]] - ref_true[ia[p]]) ** 2 for p in shared])
        eb = np.array([(pred[ib[p]] - true[ib[p]]) ** 2 for p in shared])

        boot = paired_bootstrap(ea, eb, n_boot=n_boot)
        per_ref = [_rmse((r["pred"] - r["true"]) ** 2) for r in ref_runs.values()]
        per_arm = [_rmse((r["pred"] - r["true"]) ** 2) for r in runs.values()]
        w = welch(per_ref, per_arm)
        pvals[arm] = w["p"]

        agree = boot["excludes_zero"] and (w["p"] is not None and w["p"] < 0.05)
        result[arm] = {
            "ensemble_rmse": _rmse(eb), "n_shared": len(shared),
            "per_seed_rmse": per_arm,
            "bootstrap": boot, "welch": w,
            "verdict": ("gercek" if agree else
                        ("belirsiz" if boot["excludes_zero"] or
                         (w["p"] is not None and w["p"] < 0.05) else "etki yok"))}

    q = benjamini_hochberg(pvals)
    for arm, qq in q.items():
        result[arm]["welch"]["bh_q"] = qq
    json.dump(result, open(os.path.join(out_dir, "comparison.json"), "w"), indent=1)
    return result


def summary(result, probe=None, attribution=None):
    """Insan okunur ozet; iki aletin verdigi yanitlari yan yana koyar."""
    L = []
    ref = result.get("full", {})
    L.append(f"full kol: topluluk RMSE {ref.get('ensemble_rmse', float('nan')):.4f} "
             f"(n={ref.get('n')})")
    # Kollar sabit yazilmamali: compare() hangi kollari hesapladiysa
    # hepsi basilmali. Onceki surumde ("far", "mismatch") sabitti ve
    # pozitif kontrol kolu hesaplanip da raporda gorunmuyordu.
    for arm in [a for a in result if a != "full"]:
        r = result.get(arm)
        if not r or "bootstrap" not in r:
            continue
        b = r["bootstrap"]
        L.append(f"\n{arm} (YENIDEN EGITILMIS):")
        L.append(f"  topluluk RMSE {r['ensemble_rmse']:.4f}  "
                 f"fark {b['d']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]")
        w = r["welch"]
        pp = "yok" if w.get("p") is None else f"{w['p']:.3g}"
        line = f"  tohum basina Welch p={pp}"
        if w.get("bh_q") is not None:
            line += f"  BH q={w['bh_q']:.3g}"
        L.append(line)
        L.append(f"  karar: {r['verdict']}")
    if probe:
        L.append("\nCIKARIM ANINDA SONDA (ayni hasar, yalnizca degerlendirmede):")
        pub = probe.get("published")
        if pub:
            for k, v in pub.items():
                if k == "full":
                    continue
                L.append(f"  yayimlanmis topluluk / {k}: RMSE degisimi {v['d_rmse']:+.4f}, "
                         f"ortalama |tahmin degisimi| {v['d_pred']:.4f}")
        for s, rep in (probe.get("retrained_full") or {}).items():
            for k, v in rep.items():
                if k == "full":
                    continue
                L.append(f"  full_s{s} / {k}: RMSE degisimi {v['d_rmse']:+.4f}, "
                         f"ortalama |tahmin degisimi| {v['d_pred']:.4f}")
    if attribution:
        L.append("\nATIF YONTEMLERI (egitilmis modelin girdisine bakanlar):")
        for s, r in attribution.items():
            # ESKI BICIM: v24 yalnizca "ig_aev_share" yaziyordu ve o sayi
            # AEV-sifir tabanindan geliyordu. Onu "tum sifir" tabani diye
            # etiketlemek, duzeltmeye calistigimiz hatayi geri getirirdi.
            ig0 = r.get("ig_aev_share_zero")
            ig1 = r.get("ig_aev_share_aevzero", r.get("ig_aev_share"))
            parts = [f"occlusion {r['occlusion_pK']:.4f} pK"]
            if r.get("n") is not None:
                parts.insert(0, f"n={r['n']}")
            if ig0 is not None:
                parts.append(f"IG AEV payi (taban: tum sifir) {ig0:.3f}")
            else:
                parts.append("IG AEV payi (taban: tum sifir) HESAPLANMADI")
            if ig1 is not None:
                parts.append(f"IG AEV payi (taban: AEV sifir) {ig1:.3f}")
            parts.append(f"grad x girdi AEV payi {r['gxi_aev_share']:.3f}")
            L.append(f"  seed {s}: " + ", ".join(parts))
        L.append("  NOT: 'taban: AEV sifir' secimi ligand sutunlarinda delta'yi")
        L.append("  sifirladigi icin AEV payini TANIMI GEREGI 1.000 yapar. Bu bir")
        L.append("  olcum degildir; taban nokta seciminin aritmetik sonucudur.")
    return "\n".join(L)
