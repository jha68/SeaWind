from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from seawind_portfolio.access import PredictionWriterAccess, RuntimeRoots
from seawind_portfolio.context import join_authorized_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize, capacity-clip, and seal a label-free prediction."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--raw-prediction", type=Path, required=True)
    parser.add_argument("--prediction-column", required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    roots = RuntimeRoots.under(args.cycle_root)
    writer = PredictionWriterAccess(roots)
    raw = pd.read_parquet(args.raw_prediction)
    normalized = writer.normalize(raw, prediction_column=args.prediction_column)
    context = pd.read_parquet(args.authorized_context)
    clipped = join_authorized_context(normalized, context).drop(columns="capacity")
    writer.seal(clipped, args.output)


if __name__ == "__main__":
    main()

