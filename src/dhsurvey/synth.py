"""Synthetic survey data that matches the published results.

The original responses are not public (and contain no identifiers we may
share), so this module builds a stand-in dataset with three properties:

1. **Exact marginals** - every answer option appears exactly as often as
   reported in Chapter 4 of the thesis (see ``codebook.ITEMS``).
2. **Plausible dependence** - answers are drawn from a Gaussian copula, so
   items that should move together (e.g. "informative" and "future use") are
   correlated at roughly the strength the thesis reports.
3. **Reproducible** - a fixed seed gives the same file every time.

How the copula works, in short: draw 152 rows of correlated standard-normal
"latent" scores, one column per item; then, inside each column, sort the rows
and hand out answer levels in order (the lowest ``counts[0]`` rows get level
1, the next ``counts[1]`` get level 2, ...). Ranks keep the correlation;
the hand-out fixes the frequencies exactly.

The synthetic data is for demonstrating and testing the pipeline only. It is
not a replication of the study; results computed on it are illustrative.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import codebook as cb

# Latent ordering for nominal items, so their dependence is meaningful
# (e.g. "No" < "Maybe" < "Yes" for having sought information).
LATENT_ORDER = {
    "gender": ["Male", "Female", "Prefer not to say"],
    "area": ["Rural", "Suburban", "Urban"],
    "dh_encountered": ["No", "Maybe", "Yes"],
    "sought_info": ["No", "Maybe", "Yes"],
    "used_service": ["No", "Maybe", "Yes"],
}

# Target latent correlations for pairs of items. Everything not listed gets
# a small default inside the same section and zero across sections.
TARGET_PAIRS = {
    ("informative", "future_use"): 0.33,
    ("trust", "informative"): 0.20,
    ("trust", "future_use"): 0.04,
    ("health_engagement", "future_use"): 0.00,
    ("credible", "trust"): 0.45,
    ("credible", "balanced"): 0.35,
    ("trust", "balanced"): 0.35,
    ("informative", "understanding"): 0.45,
    ("understanding", "awareness"): 0.40,
    ("future_use", "awareness"): 0.45,
    ("future_use", "discuss_provider"): 0.45,
    ("awareness", "discuss_provider"): 0.40,
    ("dh_encountered", "dh_frequency"): 0.35,
    ("dh_frequency", "dh_prominence"): 0.40,
    ("health_engagement", "health_recall"): 0.35,
    ("sought_info", "used_service"): 0.40,
    ("sought_info", "health_engagement"): 0.25,
    ("used_service", "future_use"): 0.25,
    ("dh_quality", "credible"): 0.35,
    # demographics are kept independent of trust, as the thesis found
    ("age_group", "trust"): 0.0,
    ("education", "trust"): 0.0,
}
WITHIN_SECTION_DEFAULT = 0.15


def _latent_columns() -> list[cb.Item]:
    return [it for it in cb.ITEMS if it.kind in ("categorical", "likert")]


def target_correlation() -> tuple[list[str], np.ndarray]:
    """Build a positive-definite latent correlation matrix."""
    items = _latent_columns()
    cols = [it.col for it in items]
    k = len(cols)
    r = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            if items[i].section == items[j].section and items[i].section != "demographics":
                r[i, j] = r[j, i] = WITHIN_SECTION_DEFAULT
    for (a, b), v in TARGET_PAIRS.items():
        i, j = cols.index(a), cols.index(b)
        r[i, j] = r[j, i] = v
    return cols, _nearest_pd(r)


def _nearest_pd(r: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """Clip negative eigenvalues and rescale to a correlation matrix."""
    vals, vecs = np.linalg.eigh(r)
    vals = np.clip(vals, floor, None)
    out = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(out))
    out = out / np.outer(d, d)
    np.fill_diagonal(out, 1.0)
    return out


def _assign_by_rank(latent: np.ndarray, levels: list, counts: list,
                    missing: np.ndarray) -> np.ndarray:
    """Give the lowest-ranked rows the first level, and so on."""
    out = np.full(latent.shape[0], None, dtype=object)
    answered = np.flatnonzero(~missing)
    order = answered[np.argsort(latent[answered], kind="stable")]
    start = 0
    for level, c in zip(levels, counts):
        out[order[start:start + c]] = level
        start += c
    return out


def _assign_multi(rng: np.random.Generator, eligible: np.ndarray,
                  counts: list[int]) -> np.ndarray:
    """Tick boxes so each option has its exact count and every eligible
    respondent ticks at least one box."""
    n = len(eligible)
    ticks = np.zeros((n, len(counts)), dtype=bool)
    for j in np.argsort(counts)[::-1]:  # largest option first
        c = counts[j]
        none_yet = np.flatnonzero(~ticks.any(axis=1))
        rest = np.flatnonzero(ticks.any(axis=1))
        rng.shuffle(none_yet)
        rng.shuffle(rest)
        chosen = np.concatenate([none_yet, rest])[:c]
        ticks[chosen, j] = True
    return ticks


def generate(seed: int = 2025) -> pd.DataFrame:
    """Return a synthetic dataset with one row per respondent."""
    rng = np.random.default_rng(seed)
    n = cb.N_RESPONDENTS
    cols, corr = target_correlation()
    z = rng.multivariate_normal(np.zeros(len(cols)), corr, size=n)

    df = pd.DataFrame({"respondent_id": [f"S{i + 1:03d}" for i in range(n)]})
    for k, col in enumerate(cols):
        it = cb.item(col)
        missing = np.zeros(n, dtype=bool)
        if it.n_missing:
            missing[rng.choice(n, size=it.n_missing, replace=False)] = True
        if col in LATENT_ORDER:
            order = LATENT_ORDER[col]
            counts = [it.counts[it.levels.index(lv)] for lv in order]
            df[col] = _assign_by_rank(z[:, k], order, counts, missing)
        else:
            df[col] = _assign_by_rank(z[:, k], it.levels, it.counts, missing)

    # Check-all-that-apply items
    media = cb.item("media")
    ticks = _assign_multi(rng, np.arange(n), media.counts)
    for j, c in enumerate(cb.multi_columns("media")):
        df[c] = ticks[:, j].astype(int)

    platform = cb.item("dh_platform")
    pool = np.flatnonzero(df["dh_encountered"].isin(["Yes", "Maybe"]).to_numpy())
    # Prefer "Yes" respondents, then "Maybe", to reach the answering count.
    yes = pool[df.loc[pool, "dh_encountered"].to_numpy() == "Yes"]
    maybe = pool[df.loc[pool, "dh_encountered"].to_numpy() == "Maybe"]
    rng.shuffle(maybe)
    n_answering = 125  # reported denominator for Q12 (108 = 86.4%)
    eligible = np.concatenate([yes, maybe])[:n_answering]
    ticks = _assign_multi(rng, eligible, platform.counts)
    for j, c in enumerate(cb.multi_columns("dh_platform")):
        df[c] = np.nan
        df.loc[eligible, c] = ticks[:, j].astype(int)

    likert_cols = [it.col for it in cb.ITEMS if it.kind == "likert"]
    df[likert_cols] = df[likert_cols].astype("Int64")
    return df


def main(path: str = "data/synthetic/survey_synthetic.csv", seed: int = 2025) -> pd.DataFrame:
    df = generate(seed)
    df.to_csv(path, index=False)
    return df
