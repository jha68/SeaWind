from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.context import join_for_evaluation
from seawind_portfolio.contracts import BatchStatus, EvaluationBatchRecord
from seawind_portfolio.jsonio import atomic_write_json, load_strict_dataclass
from seawind_portfolio.scoring import score_official


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one sealed artifact after its stage batch is sealed."
    )
    parser.add_argument("--batch-record", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--restricted-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    batch = load_strict_dataclass(args.batch_record, EvaluationBatchRecord)
    if batch.batch_status is not BatchStatus.BATCH_SEALED:
        raise RuntimeError("evaluator requires a fully sealed evaluation batch")
    frame = join_for_evaluation(
        pd.read_parquet(args.prediction),
        pd.read_parquet(args.authorized_context),
        pd.read_parquet(args.restricted_labels),
    )
    atomic_write_json(args.output, asdict(score_official(frame)))


if __name__ == "__main__":
    main()
