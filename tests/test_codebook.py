"""The codebook must agree with the published thesis numbers."""

import pytest

from dhsurvey import codebook as cb


def test_columns_are_unique():
    cols = [it.col for it in cb.ITEMS]
    assert len(cols) == len(set(cols))


@pytest.mark.parametrize("it", [i for i in cb.ITEMS if i.kind != "multi"], ids=lambda i: i.col)
def test_counts_match_levels_and_total(it):
    assert len(it.counts) == len(it.levels)
    assert all(c >= 0 for c in it.counts)
    assert it.n_answered <= cb.N_RESPONDENTS


@pytest.mark.parametrize("it", [i for i in cb.ITEMS if i.kind != "multi"], ids=lambda i: i.col)
def test_missing_answers_are_documented(it):
    if it.n_missing:
        assert it.col in cb.ASSUMPTIONS


def test_published_percentages_are_reproduced():
    # Spot checks against Chapter 4 (percent, one decimal)
    pct = lambda col, level: round(  # noqa: E731
        100 * cb.item(col).counts[cb.item(col).levels.index(level)] / cb.item(col).n_answered, 1)
    assert pct("age_group", "25-34") == 45.4
    assert pct("gender", "Male") == 57.9
    assert pct("area", "Urban") == 56.6
    assert pct("watch_hours", "10-20 hours") == 40.8
    assert pct("health_recall", "Sometimes") == 46.4
    assert pct("dh_encountered", "Yes") == 53.3
    assert pct("credible", 3) == 52.6
    assert pct("trust", 2) == 46.1
    assert pct("future_use", 3) == 40.8
    assert pct("sought_info", "No") == 62.5


def test_analysis_variables_exist():
    for col in [cb.OUTCOME, *cb.PREDICTORS, *cb.PERCEPTION_SCALE]:
        assert cb.item(col).kind == "likert"
