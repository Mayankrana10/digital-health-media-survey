"""End-to-end: validation, analysis outputs and the command line."""

import pandas as pd
import pytest

from dhsurvey import __main__ as cli
from dhsurvey import analysis, clean, synth


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "survey.csv"
    synth.generate(seed=2025).to_csv(path, index=False)
    return path


def test_load_and_derived_columns(csv_path):
    df = clean.load(csv_path)
    assert set(df["high_intent"].dropna().unique()) <= {0, 1}
    assert int(df["high_intent"].sum()) == 59 + 11  # Q24 answers 4 and 5
    assert df["perception_score"].between(1, 5).all()


def test_validation_rejects_bad_values(csv_path):
    df = pd.read_csv(csv_path)
    df.loc[0, "trust"] = 7
    df.loc[1, "gender"] = "Unknown"
    with pytest.raises(clean.DataValidationError, match="trust.*gender|gender.*trust"):
        clean.validate(df)


def test_validation_rejects_missing_column(csv_path):
    df = pd.read_csv(csv_path).drop(columns=["informative"])
    with pytest.raises(clean.DataValidationError, match="missing column informative"):
        clean.validate(df)


def test_full_run_writes_all_outputs(csv_path, tmp_path):
    df = clean.load(csv_path)
    res = analysis.run(df, tmp_path)
    for name in ["descriptives", "likert_summary", "anova", "correlations", "chi_square",
                 "logit_thesis_model", "logit_with_demographics", "comparison_with_thesis"]:
        assert (tmp_path / "tables" / f"{name}.csv").exists()
    for fig in ["likert_items", "odds_ratios", "correlations"]:
        assert (tmp_path / "figures" / f"{fig}.png").stat().st_size > 10_000
    report = (tmp_path / "report.md").read_text()
    assert "Synthetic data" in report
    assert 0 <= res["alpha"] <= 1


def test_real_flag_removes_banner(csv_path, tmp_path):
    df = clean.load(csv_path)
    analysis.run(df, tmp_path, synthetic=False)
    assert "Synthetic data" not in (tmp_path / "report.md").read_text()


def test_descriptives_percent_sum_to_100(csv_path):
    df = clean.load(csv_path)
    d = analysis.descriptives(df)
    single = d[~d["variable"].isin(["media", "dh_platform"])]
    sums = single.groupby("variable")["percent"].sum()
    assert sums.round(6).eq(100).all()


def test_cli_end_to_end(tmp_path, capsys):
    data = tmp_path / "s.csv"
    cli.main(["synth", "--out", str(data)])
    cli.main(["run", "--data", str(data), "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert "informative" in out and (tmp_path / "out" / "report.md").exists()
