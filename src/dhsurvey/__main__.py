"""Command-line entry point.

    python -m dhsurvey synth                 # (re)build the synthetic dataset
    python -m dhsurvey run                   # analyse the synthetic dataset
    python -m dhsurvey run --data data/raw/survey.csv --real
"""

from __future__ import annotations

import argparse

from . import analysis, clean, synth

DEFAULT_DATA = "data/synthetic/survey_synthetic.csv"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dhsurvey", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synth", help="generate the synthetic dataset")
    s.add_argument("--out", default=DEFAULT_DATA)
    s.add_argument("--seed", type=int, default=2025)

    r = sub.add_parser("run", help="run the full analysis")
    r.add_argument("--data", default=DEFAULT_DATA)
    r.add_argument("--out", default="results")
    r.add_argument("--real", action="store_true",
                   help="data are real responses (removes the synthetic-data banner)")

    args = parser.parse_args(argv)
    if args.command == "synth":
        df = synth.main(args.out, args.seed)
        print(f"Wrote {len(df)} synthetic responses to {args.out}")
    else:
        df = clean.load(args.data)
        res = analysis.run(df, args.out, synthetic=not args.real)
        m = res["models"]["thesis_model"].table
        print(f"Analysed {len(df)} responses -> {args.out}/report.md")
        print(f"Cronbach's alpha (Q16-Q21): {res['alpha']:.2f}")
        print(m[["coef", "odds_ratio", "p"]].round(3).to_string())


if __name__ == "__main__":
    main()
