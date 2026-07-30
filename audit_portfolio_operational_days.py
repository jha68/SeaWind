from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.operational_days import seal_operational_day_contract


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal the KST operational-day contract from submission keys."
    )
    parser.add_argument("--sample-submission", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    submission = pd.read_csv(args.sample_submission)
    payload = seal_operational_day_contract(
        submission,
        args.output,
        source_file_sha256=file_sha256(args.sample_submission),
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
