"""Figures drawn from the aggregate result tables (no individual-level data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from educator_review_dp import config  # noqa: E402

OUT = config.RESULTS / "figures"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
    }
)


def profiles(summary):
    eps = [0.5, 1.0, 2.0, 4.0, 8.0]
    panels = (
        ("AUROC", "auc", summary["reference_auc"], (0.62, 0.76)),
        ("Queue overlap (Jaccard)", "jaccard", None, (0.3, 1.02)),
        ("Direction discordance", "discordance", None, (0.05, 1.0)),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
    for ax, (title, key, ref, ylim) in zip(axes, panels):
        rows = [summary["headline"][str(e)][key] for e in eps]
        mean = [r["mean"] for r in rows]
        yerr = [[r["mean"] - r["p025"] for r in rows], [r["p975"] - r["mean"] for r in rows]]
        ax.errorbar(eps, mean, yerr=yerr, fmt="o", color="black", ms=3.5, lw=0.8, capsize=2)
        if ref is not None:
            ax.axhline(ref, color="0.45", lw=0.7, ls="--")
            ax.text(8.15, ref + 0.004, "reference", ha="right", va="bottom", fontsize=7, color="0.35")
        ax.set_xscale("log")
        ax.set_xticks(eps)
        ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
        ax.set_xlabel(r"Privacy budget $\epsilon$")
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0.4, 10)
        ax.set_ylim(*ylim)
    fig.tight_layout()
    fig.savefig(OUT / "preservation_profiles.pdf")
    fig.savefig(OUT / "preservation_profiles.png", dpi=200)
    plt.close(fig)


def margins():
    sel = pd.read_csv(config.PRIMARY / "selection_margin.csv")
    interp = pd.read_csv(config.PRIMARY / "interpretation_margin.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55))
    for eps, style in ((2.0, dict(color="black", marker="o")), (8.0, dict(color="0.45", marker="s"))):
        left = sel[(sel.epsilon == eps) & (sel.population == "reference_alert")]
        right = interp[interp.epsilon == eps]
        axes[0].plot(left.quintile, left.mean_turnover, label=rf"$\epsilon={eps:g}$", **style, lw=0.9, ms=4)
        axes[1].plot(right.quintile, right.mean_conditional_discordance, label=rf"$\epsilon={eps:g}$", **style, lw=0.9, ms=4)
    axes[0].set_title("Leaves the reference queue")
    axes[1].set_title("Direction changes if still alerted")
    axes[0].set_xlabel("Reference distance to the alert cutoff\n(1 = closest quintile)")
    axes[1].set_xlabel("Reference evidence-family gap\n(1 = smallest quintile)")
    axes[0].set_ylabel("Mean share of realizations")
    axes[1].set_ylabel("Mean share of realizations")
    for ax in axes:
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_ylim(-0.02, 0.7)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "two_margins.pdf")
    fig.savefig(OUT / "two_margins.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((config.PRIMARY / "results_summary.json").read_text())
    profiles(summary)
    margins()
    print("FIGURES_DONE", OUT)


if __name__ == "__main__":
    main()
