from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from seawind_portfolio.tabm_base_sealing import seal_tabm_stage_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal both parent and Cycle 5 TabM stage batch slots."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("F1", "F2", "F3"), required=True)
    parser.add_argument("--candidate-source", type=Path, required=True)
    parser.add_argument("--source-run-id", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = seal_tabm_stage_batch(
        cycle_root=args.cycle_root,
        stage_id=args.stage,
        candidate_source=args.candidate_source,
        source_run_id=args.source_run_id,
    )
    print(json.dumps(asdict(result.batch_record), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
