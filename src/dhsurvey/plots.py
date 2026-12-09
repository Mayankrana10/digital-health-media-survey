"""Figures for the report (matplotlib only, colour-blind-safe palette)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import codebook as cb  # noqa: E402

# Diverging palette: disagree (orange) -> neutral (grey) -> agree (blue)
LIKERT_COLOURS = ["#b35806", "#f1a340", "#d9d9d9", "#998ec3", "#542788"]
SHORT_LABELS = {
    "credible": "Credible (Q16)", "informative": "Informative (Q17)",
    "understanding": "Improves understanding (Q18)", "engaging": "More engaging (Q19)",
    "trust": "Trust the sources (Q20)", "balanced": "Balanced, unbiased (Q21)",
    "future_use": "More likely to use (Q24)", "awareness": "Awareness increased (Q25)",
    "discuss_provider": "Would discuss with provider (Q26)",
    "health_engagement": "Engagement with health content (Q9)",
}


def likert_bars(df: pd.DataFrame, path: Path) -> None:
    """Diverging stacked bars: share of each answer, centred on neutral."""
    cols = [*cb.PERCEPTION_SCALE, "future_use", "awareness", "discuss_provider"]
    shares = pd.DataFrame({c: df[c].value_counts(normalize=True).reindex(cb.LIKERT, fill_value=0)
                           for c in cols}).T * 100
    shares = shares.loc[cols[::-1]]
    left = -(shares[1] + shares[2] + shares[3] / 2)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    labels = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]
    for level, colour, label in zip(cb.LIKERT, LIKERT_COLOURS, labels):
        ax.barh([SHORT_LABELS[c] for c in shares.index], shares[level], left=left,
                color=colour, label=label, edgecolor="white", linewidth=0.5)
        left = left + shares[level]
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.set_xlabel("Share of respondents (%), centred on the neutral answer")
    ax.set_xlim(-80, 80)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.45, -0.12), frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Perceptions of digital health content and intended behaviour", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def odds_ratio_forest(table: pd.DataFrame, path: Path) -> None:
    t = table.drop(index="const")
    y = np.arange(len(t))[::-1]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.errorbar(t["odds_ratio"], y,
                xerr=[t["odds_ratio"] - t["or_ci_low"], t["or_ci_high"] - t["odds_ratio"]],
                fmt="o", color="#542788", ecolor="#998ec3", capsize=3)
    ax.axvline(1, color="#444444", linestyle="--", linewidth=0.8)
    ax.set_yticks(y, [SHORT_LABELS.get(i, i) for i in t.index])
    ax.set_xscale("log")
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.2, 5)
    ax.set_xlabel("Odds ratio for high intent per 1-point increase (log scale, 95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def correlation_heatmap(df: pd.DataFrame, path: Path) -> None:
    cols = ["health_engagement", *cb.PERCEPTION_SCALE, "future_use", "awareness", "discuss_provider"]
    r = df[cols].astype(float).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(r, cmap="PuOr", vmin=-1, vmax=1)
    labels = [SHORT_LABELS[c] for c in cols]
    ax.set_xticks(range(len(cols)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)), labels, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{r.iat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(r.iat[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman rho")
    ax.set_title("Spearman correlations between items", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
