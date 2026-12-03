# -*- coding: utf-8 -*-
"""AEV-PLIG dis dogrulamasinin sekilleri. Butun sayilar runs/ icindeki ham
tahminlerden ve kosu ciktilarindan hesaplanir; hicbiri elle yazilmamistir."""
import json, os, sys
sys.path.insert(0, "/home/claude/work")   # -I ile calisirken kendi modulum
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import figstyle as fs

fs.setup()
P = fs.PALETTE
R = "/home/claude/work/runs"
OUT = "/home/claude/work/figs_aev"
S = range(5)

L = {a: np.stack([np.load(f"{R}/{a}_s{s}_test.npz")["pred"] for s in S]).astype(float)
     for a in ("full", "far", "mismatch")}
true = np.load(f"{R}/full_s0_test.npz")["true"].astype(float)
ens = {a: L[a].mean(0) for a in L}
probe = json.load(open(f"{R}/probe.json"))["retrained_full"]
attr = json.load(open(f"{R}/attribution.json"))
rmse = lambda p: float(np.sqrt(np.mean((p - true) ** 2)))

C_PROBE, C_RETRAIN = P["s2"], P["s1"]      # hardal = sonda, mor = yeniden egitim


def _bars_unused(ax, groups, a_vals, a_err, b_vals, b_err, ylab, labels):
    x = np.arange(len(groups)); w = 0.34
    ax.bar(x - w/2, a_vals, w, yerr=a_err, color=C_PROBE, edgecolor=P["ink2"],
           linewidth=0.6, capsize=2.5, error_kw={"elinewidth": 0.7}, label=labels[0])
    ax.bar(x + w/2, b_vals, w, yerr=b_err, color=C_RETRAIN, edgecolor=P["ink2"],
           linewidth=0.6, capsize=2.5, error_kw={"elinewidth": 0.7}, label=labels[1])
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel(ylab)
    top = max(max(np.array(a_vals) + np.array(a_err)),
              max(np.array(b_vals) + np.array(b_err)))
    ax.set_ylim(0, top * 1.26)
    for i in range(len(groups)):
        h = max(a_vals[i] + a_err[i], b_vals[i] + b_err[i])
        ax.annotate(f"{a_vals[i]/b_vals[i]:.1f}$\\times$",
                    xy=(x[i], h + top * 0.04),
                    ha="center", va="bottom", fontsize=8, color=P["ink"])


def fig1():
    """Ayni hasar, iki alet; ustte modelin ogrendigi toplam sinyal cizgisi."""
    import json as _json
    cmp_ = _json.load(open(f"{R}/comparison.json"))
    SABIT = float(true.std(ddof=0))                  # sabit tahmin edici RMSE
    f_ps = np.array(cmp_["full"]["per_seed_rmse"])
    OGRENILEN = SABIT - float(f_ps.mean())           # tek model olcegi

    kol = [("far", "protein\nremoved"),
           ("mismatch", "wrong\npocket"),
           ("ligzero", "ligand identity\nremoved"),
           ("yshuffle", "training signal\ndestroyed")]

    fig, ax = plt.subplots(figsize=(fs.COL2 * 0.74, 3.0))
    x = np.arange(len(kol)); w = 0.34
    for i, (a, _) in enumerate(kol):
        d = np.array(cmp_[a]["per_seed_rmse"]) - f_ps
        rt, rte = float(d.mean()), float(d.std(ddof=1))
        if a in probe["0"]:
            v = [probe[str(s)][a]["d_rmse"] for s in S]
            ax.bar(x[i] - w/2, np.mean(v), w, yerr=np.std(v, ddof=1),
                   color=C_PROBE, edgecolor=P["ink2"], linewidth=0.6,
                   capsize=2.5, error_kw={"elinewidth": 0.7},
                   label="damaged at inference" if i == 0 else None)
            txt = f"{np.mean(v)/rt:.1f}$\\times$" if rt > 0 else "opposite\nsign"
            ax.annotate(txt, xy=(x[i], np.mean(v) + np.std(v, ddof=1) + 0.13),
                        ha="center", va="bottom", fontsize=8, color=P["ink"],
                        clip_on=False)
        ax.bar(x[i] + w/2, rt, w, yerr=rte, color=C_RETRAIN,
               edgecolor=P["ink2"], linewidth=0.6, capsize=2.5,
               error_kw={"elinewidth": 0.7},
               label="retrained with the damage" if i == 0 else None)
        ax.annotate(f"{rt:+.3f}",
                    xy=(x[i] + w/2, rt + (0.09 if rt >= 0 else -0.05)),
                    ha="center",
                    va="bottom" if rt >= 0 else "top",
                    fontsize=7, color=P["ink2"])

    ax.axhline(0, color=P["ink2"], linewidth=0.7)
    ax.axhline(OGRENILEN, color=P["ink"], linewidth=0.9, linestyle=(0, (4, 2)))
    ax.annotate("dashed line: everything the model learned\n"
                f"over a constant predictor ({OGRENILEN:.3f} pK)",
                xy=(1.52, 0.62), ha="center", va="bottom",
                fontsize=7, color=P["ink"])
    ax.set_xticks(x); ax.set_xticklabels([t for _, t in kol])
    ax.set_ylabel("accuracy cost, $\\Delta$RMSE (pK)")
    ax.set_ylim(-0.20, 3.05)
    ax.legend(loc="upper left", ncol=1)
    fig.tight_layout()
    return fs.save(fig, "aev1_instruments", OUT)


def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(fs.COL2, 3.05))
    lim = (0.0, 12.5)
    kw = dict(s=2.0, alpha=0.22, linewidths=0, color=P["s1"], rasterized=True)
    r1 = stats.pearsonr(ens["full"], ens["far"])[0]
    axes[0].scatter(ens["full"], ens["far"], **kw)
    axes[0].set_xlabel("full model prediction (pK)")
    axes[0].set_ylabel("ligand-only model prediction (pK)")
    axes[0].set_title(f"a   the two models, $r$ = {r1:.2f}", loc="left")

    r2 = stats.pearsonr(true, ens["full"])[0]
    axes[1].scatter(true, ens["full"], **kw)
    axes[1].set_xlabel("measured affinity (pK)")
    axes[1].set_ylabel("full model prediction (pK)")
    axes[1].set_title(f"b   model and experiment, $r$ = {r2:.2f}", loc="left")

    for ax in axes:
        ax.plot(lim, lim, color=P["zero"], linewidth=0.8, zorder=0)
        ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fs.save(fig, "aev2_agreement", OUT)


def fig3():
    names = ["IG, AEV-block baseline",
             "IG, all-zero baseline",
             "gradient $\\times$ input"]
    keys = ["ig_aev_share_aevzero", "ig_aev_share_zero", "gxi_aev_share"]
    vals = [np.mean([attr[str(s)][k] for s in S]) for k in keys]
    errs = [np.std([attr[str(s)][k] for s in S], ddof=1) for k in keys]
    cols = [C_PROBE, C_RETRAIN, C_RETRAIN]

    fig, ax = plt.subplots(figsize=(fs.COL2 * 0.60, 1.95))
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, 0.62, xerr=errs, color=cols, edgecolor=P["ink2"],
            linewidth=0.6, capsize=2.5, error_kw={"elinewidth": 0.7})
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlabel("share of attribution on the protein-environment block")
    ax.set_xlim(0, 1.08)
    for yi, v in zip(y, vals):
        ax.annotate(f"{v:.3f}", xy=(v + 0.03, yi), va="center", fontsize=7.5,
                    color=P["ink"])
    fig.tight_layout()
    return fs.save(fig, "aev3_baseline", OUT)


def fig4():
    d = np.abs(ens["far"] - true) - np.abs(ens["full"] - true)
    worse = float((d > 0).mean())
    fig, ax = plt.subplots(figsize=(fs.COL2 * 0.55, 2.3))
    ax.hist(d, bins=70, range=(-2.0, 2.0), color=P["s1"], edgecolor="none", alpha=0.85)
    ax.axvline(0, color=P["zero"], linewidth=0.9)
    ax.set_xlabel("change in absolute error when the protein is removed (pK)")
    ax.set_ylabel("complexes")
    ax.annotate(f"{100*worse:.1f}% of complexes\nget worse", xy=(0.97, 0.93),
                xycoords="axes fraction", ha="right", va="top", fontsize=7.5,
                color=P["ink"])
    fig.tight_layout()
    return fs.save(fig, "aev4_diffuse", OUT)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4):
        print(f())
