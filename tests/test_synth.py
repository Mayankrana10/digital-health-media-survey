"""The synthetic dataset must reproduce every published frequency."""

import numpy as np
import pytest

from dhsurvey import codebook as cb
from dhsurvey import synth


@pytest.fixture(scope="module")
def df():
    return synth.generate(seed=2025)


def test_shape(df):
    assert len(df) == cb.N_RESPONDENTS
    assert df["respondent_id"].is_unique


@pytest.mark.parametrize("it", [i for i in cb.ITEMS if i.kind != "multi"], ids=lambda i: i.col)
def test_marginals_exact(df, it):
    observed = [int((df[it.col] == level).sum()) for level in it.levels]
    assert observed == it.counts
    assert df[it.col].isna().sum() == it.n_missing


@pytest.mark.parametrize("col", ["media", "dh_platform"])
def test_multi_select_counts(df, col):
    cols = cb.multi_columns(col)
    assert df[cols].sum().astype(int).tolist() == cb.item(col).counts
    answered = df[cols].notna().all(axis=1)
    assert (df.loc[answered, cols].sum(axis=1) >= 1).all(), "every respondent ticks a box"


def test_platform_only_for_those_who_saw_content(df):
    answered = df[cb.multi_columns("dh_platform")].notna().all(axis=1)
    assert df.loc[answered, "dh_encountered"].isin(["Yes", "Maybe"]).all()


def test_reproducible():
    a, b = synth.generate(seed=7), synth.generate(seed=7)
    assert a.equals(b)


def test_seed_changes_rows_not_marginals():
    a, b = synth.generate(seed=1), synth.generate(seed=2)
    assert not a["trust"].equals(b["trust"])
    assert sorted(a["trust"].dropna()) == sorted(b["trust"].dropna())


def test_latent_matrix_is_valid():
    _, r = synth.target_correlation()
    assert np.allclose(np.diag(r), 1)
    assert np.allclose(r, r.T)
    assert np.linalg.eigvalsh(r).min() > 0
