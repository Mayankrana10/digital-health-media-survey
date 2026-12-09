"""The full analysis, from a validated dataframe to tables, figures and a
Markdown report.

Each step mirrors a section of the thesis and adds the checks a reviewer
would ask for:

====================  ==========================  ===============================
Step                  Thesis section              Added here
====================  ==========================  ===============================
descriptives          4.1 - 4.5                   counts, %, median, % agree
reliability           (not reported)              Cronbach's alpha, Q16-Q21
logistic regression   4.6.1                       odds ratios + 95% CI, LR test,
                                                  McFadden R2, model with
                                                  demographics
ANOVA                 4.6.2                       eta squared, Kruskal-Wallis
correlations          4.6.3                       Spearman (Likert is ordinal),
                                                  Holm correction
chi-square            mentioned in the abstract   Cramer's V, expected-count
                                                  check, Holm correction
====================  ==========================  ===============================
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import codebook as cb
from . import plots
from . import stats

MIN_GROUP = 5  # groups smaller than this are left out of ANOVA


# --------------------------------------------------------------------------
def descriptives(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for it in cb.ITEMS:
        if it.kind == "multi":
            for level, c in zip(it.levels, cb.multi_columns(it.col)):
                answered = df[c].notna().sum()
                k = int(df[c].sum())
                rows.append({"question": it.q, "variable": it.col, "level": level,
                             "n": k, "percent": 100 * k / answered})
            continue
        answered = df[it.col].notna().sum()
        for level in it.levels:
            k = int((df[it.col] == level).sum())
            rows.append({"question": it.q, "variable": it.col, "level": level,
                         "n": k, "percent": 100 * k / answered if answered else np.nan})
    return pd.DataFrame(rows)


def likert_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for it in cb.ITEMS:
        if it.kind != "likert":
            continue
        x = df[it.col].dropna().astype(float)
        rows.append({"question": it.q, "variable": it.col, "n": len(x),
                     "median": x.median(), "mean": x.mean(), "sd": x.std(ddof=1),
                     "pct_agree_4_5": 100 * (x >= 4).mean(),
                     "pct_disagree_1_2": 100 * (x <= 2).mean(),
                     "text": it.text})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def logistic_models(df: pd.DataFrame) -> dict[str, stats.LogitResult]:
    d = df.copy()
    d["female"] = (d["gender"] == "Female").astype(float)
    d["masters_plus"] = (d["education"] == "Master's degree or higher").astype(float)
    d["age_35_plus"] = d["age_group"].isin(["35-44", "45-54", "55-64", "65 or above"]).astype(float)
    return {
        "thesis_model": stats.logit(d, "high_intent", cb.PREDICTORS),
        "with_demographics": stats.logit(
            d, "high_intent", [*cb.PREDICTORS, "female", "masters_plus", "age_35_plus"]),
    }


def anova(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for factor in ("age_group", "education"):
        groups, labels = [], []
        for level, g in df.groupby(factor, observed=True)["trust"]:
            g = g.dropna().astype(float).to_numpy()
            if len(g) >= MIN_GROUP:
                groups.append(g)
                labels.append(f"{level} (n={len(g)})")
        f, p = sps.f_oneway(*groups)
        h, p_kw = sps.kruskal(*groups)
        rows.append({"outcome": "trust", "factor": factor, "groups": "; ".join(labels),
                     "F": f, "p": p, "eta_squared": stats.eta_squared(groups),
                     "kruskal_H": h, "kruskal_p": p_kw})
    return pd.DataFrame(rows)


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame([stats.correlation(df, a, b) for (a, b) in cb.REPORTED["pearson"]])
    out["pearson_p_holm"] = stats.holm(out["pearson_p"].tolist())
    out["spearman_p_holm"] = stats.holm(out["spearman_p"].tolist())
    return out


def chi_square(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for factor in ("education", "area", "gender", "dh_encountered", "sought_info", "used_service"):
        table = pd.crosstab(df[factor], df["high_intent"])
        table = table.loc[table.sum(axis=1) > 0]
        chi2, p, dof, expected = sps.chi2_contingency(table, correction=False)
        rows.append({"factor": factor, "outcome": "high_intent", "chi2": chi2, "dof": dof,
                     "p": p, "cramers_v": stats.cramers_v(table),
                     "min_expected": expected.min(),
                     "cells_expected_below_5": int((expected < 5).sum())})
    out = pd.DataFrame(rows)
    out["p_holm"] = stats.holm(out["p"].tolist())
    return out


def compare_with_thesis(models, anova_t, corr_t) -> pd.DataFrame:
    rows = []
    m = models["thesis_model"].table
    for var, (coef, p) in cb.REPORTED["logit"].items():
        rows.append({"test": f"logit coef: {var}", "thesis_value": coef, "thesis_p": p,
                     "this_run_value": m.loc[var, "coef"], "this_run_p": m.loc[var, "p"]})
    for factor, (f, p) in cb.REPORTED["anova"].items():
        r = anova_t.set_index("factor").loc[factor]
        rows.append({"test": f"ANOVA F: trust by {factor}", "thesis_value": f, "thesis_p": p,
                     "this_run_value": r["F"], "this_run_p": r["p"]})
    c = corr_t.set_index("pair")
    for (a, b), (r, p) in cb.REPORTED["pearson"].items():
        row = c.loc[f"{a} ~ {b}"]
        rows.append({"test": f"Pearson r: {a} ~ {b}", "thesis_value": r, "thesis_p": p,
                     "this_run_value": row["pearson_r"], "this_run_p": row["pearson_p"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def run(df: pd.DataFrame, outdir: str | Path = "results", synthetic: bool = True) -> dict:
    outdir = Path(outdir)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(parents=True, exist_ok=True)

    res = {
        "descriptives": descriptives(df),
        "likert_summary": likert_summary(df),
        "anova": anova(df),
        "correlations": correlations(df),
        "chi_square": chi_square(df),
    }
    models = logistic_models(df)
    for name, m in models.items():
        res[f"logit_{name}"] = m.table.reset_index(names="term")
    res["comparison_with_thesis"] = compare_with_thesis(models, res["anova"], res["correlations"])
    alpha = stats.cronbach_alpha(df[cb.PERCEPTION_SCALE])

    for name, table in res.items():
        table.to_csv(outdir / "tables" / f"{name}.csv", index=False, float_format="%.4f")

    plots.likert_bars(df, outdir / "figures" / "likert_items.png")
    plots.odds_ratio_forest(models["thesis_model"].table, outdir / "figures" / "odds_ratios.png")
    plots.correlation_heatmap(df, outdir / "figures" / "correlations.png")

    n_high = int(df["high_intent"].sum())
    report = _report(res, models, alpha, len(df), n_high, synthetic)
    (outdir / "report.md").write_text(report, encoding="utf-8")
    res["models"] = models
    res["alpha"] = alpha
    return res


def _fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _md(table: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in table.iterrows():
        cells = []
        for v in row:
            cells.append(format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _report(res, models, alpha, n, n_high, synthetic) -> str:
    m = models["thesis_model"]
    chi2, p_lr = m.lr_test
    t = m.table.drop(index="const")[["coef", "odds_ratio", "or_ci_low", "or_ci_high", "p"]]
    t = t.reset_index(names="predictor")
    banner = ("> **Synthetic data.** These numbers come from the synthetic dataset, "
              "which matches the thesis' published frequencies but not its individual "
              "answers. They demonstrate the pipeline; they are not study results.\n\n"
              if synthetic else "")
    corr = res["correlations"][["pair", "n", "pearson_r", "pearson_p_holm",
                                "spearman_rho", "spearman_p_holm"]]
    chi = res["chi_square"][["factor", "chi2", "dof", "p_holm", "cramers_v",
                             "cells_expected_below_5"]]
    an = res["anova"][["factor", "F", "p", "eta_squared", "kruskal_p"]]
    return f"""# Analysis report

{banner}Respondents: **{n}**. High future-use intent (Q24 = 4 or 5): \
**{n_high}** ({100 * n_high / n:.1f}%).

## 1. Reliability of the perception scale (Q16-Q21)

Cronbach's alpha = **{alpha:.2f}** across six items. Values of 0.70 or more are
usually read as acceptable internal consistency.

## 2. Who intends to use digital health services? (logistic regression)

Outcome: high intent (Q24 >= 4). Model as in thesis section 4.6.1.
n = {m.n}, likelihood-ratio chi-square = {chi2:.2f} (p = {_fmt_p(p_lr)}),
McFadden R2 = {m.mcfadden_r2:.3f}.

{_md(t)}

![Odds ratios](figures/odds_ratios.png)

## 3. Does trust differ by age or education? (ANOVA)

{_md(an)}

## 4. Correlations (Holm-adjusted p-values)

{_md(corr)}

![Correlations](figures/correlations.png)

## 5. High intent by group (chi-square)

{_md(chi)}

Cells with expected counts below 5 make the chi-square approximation less
reliable; read those rows with care.

## 6. Comparison with the values reported in the thesis

{_md(res['comparison_with_thesis'])}

## 7. Answer distributions

![Likert items](figures/likert_items.png)
"""
