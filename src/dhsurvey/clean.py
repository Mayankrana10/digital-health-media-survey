"""Load, validate and prepare survey data.

``load`` works for both the synthetic file and a real export, as long as the
columns follow ``codebook.ITEMS``. Validation fails loudly on unknown answer
values, so a typo in a real export cannot slip silently into the results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import codebook as cb


class DataValidationError(ValueError):
    """Raised when the data does not match the codebook."""


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate(df)
    return prepare(df)


def validate(df: pd.DataFrame) -> None:
    problems: list[str] = []
    for it in cb.ITEMS:
        if it.kind == "multi":
            for c in cb.multi_columns(it.col):
                if c not in df.columns:
                    problems.append(f"missing column {c}")
                elif not df[c].dropna().isin([0, 1]).all():
                    problems.append(f"{c}: values other than 0/1")
            continue
        if it.col not in df.columns:
            problems.append(f"missing column {it.col}")
            continue
        values = df[it.col].dropna()
        if it.kind == "likert":
            values = pd.to_numeric(values, errors="coerce")
            bad = values[~values.isin(cb.LIKERT)]
        else:
            bad = values[~values.isin(it.levels)]
        if len(bad):
            problems.append(f"{it.col}: unexpected values {sorted(set(map(str, bad)))[:5]}")
    if problems:
        raise DataValidationError("; ".join(problems))


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Type the columns and add derived variables."""
    out = df.copy()
    for it in cb.ITEMS:
        if it.kind == "likert":
            out[it.col] = pd.to_numeric(out[it.col]).astype("Int64")
        elif it.kind == "categorical":
            out[it.col] = pd.Categorical(out[it.col], categories=it.levels,
                                         ordered=it.col in ("age_group", "education",
                                                            "watch_hours", "health_recall"))
    # Thesis definition: high intent = agreement of 4 or 5 on Q24.
    out["high_intent"] = (out[cb.OUTCOME] >= cb.HIGH_INTENT_THRESHOLD).astype("Int64")
    out.loc[out[cb.OUTCOME].isna(), "high_intent"] = pd.NA
    # Mean of the six perception items (Q16-Q21), only for complete rows.
    out["perception_score"] = out[cb.PERCEPTION_SCALE].astype(float).mean(axis=1, skipna=False)
    return out
