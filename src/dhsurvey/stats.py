"""Statistical building blocks, written to be small and tested.

Binary logistic regression is implemented with iteratively reweighted least
squares (IRLS), the same algorithm ``statsmodels.Logit`` uses, so the package
needs only numpy, scipy and pandas. ``tests/test_stats.py`` checks the
coefficients against scikit-learn's unpenalised fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# Logistic regression
# --------------------------------------------------------------------------
class SeparationError(ValueError):
    """Raised when maximum-likelihood logistic regression has no solution."""


@dataclass
class LogitResult:
    table: pd.DataFrame     # coef, se, z, p, odds ratio and 95% CI per term
    n: int
    llf: float              # log-likelihood of the fitted model
    llnull: float           # log-likelihood of the intercept-only model
    converged: bool

    @property
    def mcfadden_r2(self) -> float:
        return 1.0 - self.llf / self.llnull

    @property
    def lr_test(self) -> tuple[float, float]:
        """Likelihood-ratio chi-square and p-value against the null model."""
        df = len(self.table) - 1
        chi2 = 2.0 * (self.llf - self.llnull)
        return chi2, float(stats.chi2.sf(chi2, df))


def _loglik(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logit(df: pd.DataFrame, outcome: str, predictors: list[str],
          max_iter: int = 100, tol: float = 1e-10) -> LogitResult:
    """Fit ``outcome ~ predictors`` by maximum likelihood (listwise deletion)."""
    data = df[[outcome, *predictors]].dropna().astype(float)
    y = data[outcome].to_numpy()
    X = np.column_stack([np.ones(len(data)), data[predictors].to_numpy()])
    beta = np.zeros(X.shape[1])
    converged = False
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-X @ beta))
        w = p * (1 - p)
        hess = X.T @ (X * w[:, None])
        try:
            step = np.linalg.solve(hess, X.T @ (y - p))
        except np.linalg.LinAlgError:
            raise SeparationError(
                "The fit broke down: the predictors separate the outcome (nearly) "
                "perfectly, or a predictor has no variation. Coefficients are not "
                "defined; consider fewer predictors or a penalised model.") from None
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    p = 1.0 / (1.0 + np.exp(-X @ beta))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pval = 2 * stats.norm.sf(np.abs(z))
    names = ["const", *predictors]
    table = pd.DataFrame({
        "coef": beta, "se": se, "z": z, "p": pval,
        "odds_ratio": np.exp(beta),
        "or_ci_low": np.exp(beta - 1.959964 * se),
        "or_ci_high": np.exp(beta + 1.959964 * se),
    }, index=names)
    llnull = _loglik(y, np.full_like(y, y.mean()))
    return LogitResult(table, len(y), _loglik(y, p), llnull, converged)


# --------------------------------------------------------------------------
# Scale reliability, effect sizes, multiple testing
# --------------------------------------------------------------------------
def cronbach_alpha(items: pd.DataFrame) -> float:
    """Cronbach's alpha for a set of items (complete cases only)."""
    x = items.dropna().astype(float)
    k = x.shape[1]
    if k < 2:
        raise ValueError("need at least two items")
    item_var = x.var(axis=0, ddof=1).sum()
    total_var = x.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - item_var / total_var))


def cramers_v(table: pd.DataFrame) -> float:
    """Cramér's V for a contingency table."""
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, c = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1))))


def eta_squared(groups: list[np.ndarray]) -> float:
    """Share of variance explained by group membership (one-way ANOVA)."""
    allv = np.concatenate(groups)
    grand = allv.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((allv - grand) ** 2).sum()
    return float(ss_between / ss_total)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def correlation(df: pd.DataFrame, a: str, b: str) -> dict:
    """Pearson and Spearman correlation for one pair (pairwise deletion)."""
    d = df[[a, b]].dropna().astype(float)
    r, p = stats.pearsonr(d[a], d[b])
    rho, p_s = stats.spearmanr(d[a], d[b])
    return {"pair": f"{a} ~ {b}", "n": len(d), "pearson_r": r, "pearson_p": p,
            "spearman_rho": rho, "spearman_p": p_s}
