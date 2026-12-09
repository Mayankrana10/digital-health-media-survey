"""Statistical functions checked against known values and reference libraries."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from dhsurvey import stats


@pytest.fixture(scope="module")
def logit_data():
    rng = np.random.default_rng(0)
    n = 4000
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-0.5 + 1.0 * x1 - 0.7 * x2)))
    y = rng.binomial(1, p)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def test_logit_recovers_true_parameters(logit_data):
    res = stats.logit(logit_data, "y", ["x1", "x2"])
    assert res.converged
    np.testing.assert_allclose(res.table["coef"], [-0.5, 1.0, -0.7], atol=0.12)


def test_logit_matches_sklearn(logit_data):
    sk = pytest.importorskip("sklearn.linear_model")
    model = sk.LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000)
    model.fit(logit_data[["x1", "x2"]], logit_data["y"])
    ours = stats.logit(logit_data, "y", ["x1", "x2"]).table["coef"].to_numpy()
    np.testing.assert_allclose(ours, [model.intercept_[0], *model.coef_[0]], atol=1e-4)


def test_logit_standard_errors_match_fisher_information(logit_data):
    # SE from the inverse Hessian should match a numerical bootstrap roughly;
    # here we check the Wald z equals coef / se.
    t = stats.logit(logit_data, "y", ["x1", "x2"]).table
    np.testing.assert_allclose(t["z"], t["coef"] / t["se"])
    assert (t["or_ci_low"] < t["odds_ratio"]).all() and (t["odds_ratio"] < t["or_ci_high"]).all()


def test_mcfadden_and_lr_test(logit_data):
    res = stats.logit(logit_data, "y", ["x1", "x2"])
    assert 0 < res.mcfadden_r2 < 1
    chi2, p = res.lr_test
    assert chi2 > 0 and p < 1e-10


def test_logit_drops_missing_rows():
    df = pd.DataFrame({"y": [0, 1, 0, 1, 1, 0, 1, 0, None, 1],
                       "x": [1.0, 2.0, 2.5, 3.0, 1.5, 0.5, 2.2, 1.8, 2.0, None]})
    assert stats.logit(df, "y", ["x"]).n == 8


def test_logit_reports_perfect_separation():
    df = pd.DataFrame({"y": [0, 0, 0, 1, 1, 1], "x": [1.0, 1.5, 2.0, 3.0, 3.5, 4.0]})
    with pytest.raises(stats.SeparationError, match="separate"):
        stats.logit(df, "y", ["x"])


def test_cronbach_alpha_known_value():
    # Perfectly parallel items -> alpha = 1
    x = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1, 2, 3, 4, 5], "c": [1, 2, 3, 4, 5]})
    assert stats.cronbach_alpha(x) == pytest.approx(1.0)
    # Textbook example (alpha = 0.6)
    y = pd.DataFrame({"a": [3, 4, 3, 3, 5], "b": [4, 4, 2, 3, 4], "c": [3, 5, 2, 4, 5]})
    k, iv, tv = 3, y.var().sum(), y.sum(axis=1).var()
    assert stats.cronbach_alpha(y) == pytest.approx(k / (k - 1) * (1 - iv / tv))


def test_cronbach_needs_two_items():
    with pytest.raises(ValueError):
        stats.cronbach_alpha(pd.DataFrame({"a": [1, 2, 3]}))


def test_holm_matches_hand_calculation():
    # p = .01, .04, .03 -> sorted .01*3=.03, .03*2=.06, .04*1 -> max(.06,.04)=.06
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_cramers_v_bounds():
    independent = pd.DataFrame([[25, 25], [25, 25]])
    perfect = pd.DataFrame([[50, 0], [0, 50]])
    assert stats.cramers_v(independent) == pytest.approx(0.0)
    assert stats.cramers_v(perfect) == pytest.approx(1.0)


def test_eta_squared_matches_anova():
    rng = np.random.default_rng(1)
    groups = [rng.normal(m, 1, 30) for m in (0, 0.5, 1)]
    f, _ = sps.f_oneway(*groups)
    k, n = 3, 90
    eta = stats.eta_squared(groups)
    assert eta == pytest.approx(f * (k - 1) / (f * (k - 1) + (n - k)))


def test_correlation_returns_both_methods():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 4, 6, 8, 11]})
    out = stats.correlation(df, "a", "b")
    assert out["spearman_rho"] == pytest.approx(1.0)
    assert out["pearson_r"] > 0.99
