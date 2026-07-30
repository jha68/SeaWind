from __future__ import annotations

import argparse
import json
from pathlib import Path

from seawind_portfolio.phase_contract import build_gefs_source_manifest


GEFS_COLUMNS = {
    "kpx_group_1": "gefs_geavg_wind_speed_10_g1",
    "kpx_group_2": "gefs_geavg_wind_speed_10_g2",
    "kpx_group_3": "gefs_geavg_wind_speed_10_g3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit and seal the local GEFS phase source manifest."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--leakage-audit", type=Path, required=True)
    parser.add_argument("--calendar-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_gefs_source_manifest(
        args.source,
        args.leakage_audit,
        args.calendar_audit,
        args.output,
        columns=GEFS_COLUMNS,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
