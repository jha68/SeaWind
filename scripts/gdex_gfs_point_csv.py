#!/usr/bin/env python3
"""Download one-point GFS data from NCAR GDEX THREDDS NCSS as CSV.

The GDEX archive stores full global GRIB2 files, but THREDDS NCSS can subset a
single latitude/longitude point server-side. This script avoids downloading
each full ~500 MB GRIB2 file when only one wind-farm point is needed.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


NCSS_BASE_URL = "https://tds.gdex.ucar.edu/thredds/ncss/grid/files/g/d084001"
DEFAULT_VARIABLES = (
    "u-component_of_wind_height_above_ground",
    "v-component_of_wind_height_above_ground",
)
OUTPUT_COLUMNS = (
    "init_time_utc",
    "forecast_hour",
    "valid_time_utc",
    "requested_latitude",
    "requested_longitude",
    "grid_latitude",
    "grid_longitude",
    "height_agl_m",
    "u_wind_m_s",
    "v_wind_m_s",
    "wind_speed_m_s",
    "wind_dir_deg",
)


@dataclass(frozen=True)
class RequestSpec:
    init_time: datetime
    forecast_hour: int

    @property
    def valid_time(self) -> datetime:
        return self.init_time + timedelta(hours=self.forecast_hour)

    @property
    def sort_key(self) -> tuple[datetime, datetime, int]:
        return (self.valid_time, self.init_time, self.forecast_hour)


def parse_date(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def parse_csv_ints(value: str) -> list[int]:
    values = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return values


def iter_init_times(start: datetime, end: datetime, cycles: list[int]):
    current = start
    while current < end:
        for cycle in cycles:
            yield current.replace(hour=cycle)
        current += timedelta(days=1)


def build_specs(
    start: datetime,
    end: datetime,
    cycles: list[int],
    forecast_hours: list[int],
) -> list[RequestSpec]:
    return [
        RequestSpec(init_time=init_time, forecast_hour=forecast_hour)
        for init_time in iter_init_times(start, end, cycles)
        for forecast_hour in forecast_hours
    ]


def build_ncss_url(
    spec: RequestSpec,
    latitude: float,
    longitude: float,
    vertical_level: float,
    variables: tuple[str, ...] = DEFAULT_VARIABLES,
) -> str:
    ymd = spec.init_time.strftime("%Y%m%d")
    hh = spec.init_time.strftime("%H")
    filename = f"gfs.0p25.{ymd}{hh}.f{spec.forecast_hour:03d}.grib2"
    base_url = f"{NCSS_BASE_URL}/{spec.init_time.year}/{ymd}/{filename}"
    params: list[tuple[str, str]] = []
    params.extend(("var", var) for var in variables)
    params.extend(
        [
            ("latitude", f"{latitude:.6f}"),
            ("longitude", f"{longitude:.6f}"),
            ("time", spec.valid_time.strftime("%Y-%m-%dT%H:%M:%SZ")),
            ("vertCoord", f"{vertical_level:g}"),
            ("accept", "csv"),
        ]
    )
    return f"{base_url}?{urllib.parse.urlencode(params)}"


def read_point_csv(url: str, timeout: int, retries: int) -> dict[str, str]:
    last_error: Exception | None = None
    request = urllib.request.Request(url, headers={"User-Agent": "SeaWind-gfs-point/0.1"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                text = response.read().decode("utf-8")
            rows = list(csv.DictReader(text.splitlines()))
            if not rows:
                raise RuntimeError("NCSS returned no CSV rows")
            return rows[0]
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(2**attempt)
    raise RuntimeError(f"NCSS request failed: {last_error}") from last_error


def first_matching_value(row: dict[str, str], prefix: str) -> str:
    for key, value in row.items():
        if key.startswith(prefix):
            return value
    raise KeyError(f"missing CSV column prefix: {prefix}")


def wind_direction_from_uv(u_ms: float, v_ms: float) -> float:
    # Meteorological convention: direction the wind blows from, clockwise from north.
    return (270.0 - math.degrees(math.atan2(v_ms, u_ms))) % 360.0


def normalize_row(
    source_row: dict[str, str],
    spec: RequestSpec,
    requested_latitude: float,
    requested_longitude: float,
    vertical_level: float,
) -> dict[str, Any]:
    u_ms = float(first_matching_value(source_row, "u-component_of_wind_height_above_ground"))
    v_ms = float(first_matching_value(source_row, "v-component_of_wind_height_above_ground"))
    return {
        "init_time_utc": spec.init_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_hour": spec.forecast_hour,
        "valid_time_utc": spec.valid_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "requested_latitude": requested_latitude,
        "requested_longitude": requested_longitude,
        "grid_latitude": first_matching_value(source_row, "latitude"),
        "grid_longitude": first_matching_value(source_row, "longitude"),
        "height_agl_m": vertical_level,
        "u_wind_m_s": u_ms,
        "v_wind_m_s": v_ms,
        "wind_speed_m_s": math.hypot(u_ms, v_ms),
        "wind_dir_deg": wind_direction_from_uv(u_ms, v_ms),
    }


def download_one(
    spec: RequestSpec,
    latitude: float,
    longitude: float,
    vertical_level: float,
    timeout: int,
    retries: int,
) -> tuple[RequestSpec, dict[str, Any] | None, str | None]:
    url = build_ncss_url(spec, latitude, longitude, vertical_level)
    try:
        source_row = read_point_csv(url, timeout=timeout, retries=retries)
        row = normalize_row(source_row, spec, latitude, longitude, vertical_level)
        return spec, row, None
    except Exception as exc:  # noqa: BLE001 - keep collecting the rest of the year.
        return spec, None, str(exc)


def write_rows(path: Path, rows: list[tuple[RequestSpec, dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for _, row in sorted(rows, key=lambda item: item[0].sort_key):
            writer.writerow(row)


def run_download(args: argparse.Namespace) -> tuple[int, int]:
    start = parse_date(args.start_date)
    end = parse_date(args.end_date)
    cycles = parse_csv_ints(args.cycles)
    forecast_hours = parse_csv_ints(args.steps)
    specs = build_specs(start, end, cycles, forecast_hours)
    if args.limit:
        specs = specs[: args.limit]

    rows: list[tuple[RequestSpec, dict[str, Any]]] = []
    failures: list[tuple[RequestSpec, str]] = []
    total = len(specs)

    print(f"Requesting {total} point rows from GDEX THREDDS NCSS", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                download_one,
                spec,
                args.latitude,
                args.longitude,
                args.vertical_level,
                args.timeout,
                args.retries,
            )
            for spec in specs
        ]
        for index, future in enumerate(as_completed(futures), start=1):
            spec, row, error = future.result()
            if row is None:
                failures.append((spec, error or "unknown error"))
                print(
                    f"Failed {spec.init_time.isoformat()} f{spec.forecast_hour:03d}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                rows.append((spec, row))
            if args.progress_every and (index % args.progress_every == 0 or index == total):
                print(f"Progress: {index}/{total} requests complete, {len(rows)} rows ok", flush=True)

    write_rows(Path(args.output), rows)
    print(f"Wrote {len(rows)} rows to {args.output}", flush=True)
    return len(rows), len(failures)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", default="2023-01-01", help="Inclusive start date, YYYY-MM-DD")
    parser.add_argument("--end-date", default="2024-01-01", help="Exclusive end date, YYYY-MM-DD")
    parser.add_argument("--latitude", type=float, default=35.7529, help="Requested point latitude")
    parser.add_argument("--longitude", type=float, default=129.3590, help="Requested point longitude")
    parser.add_argument("--cycles", default="0,6,12,18", help="Comma-separated GFS init cycles in UTC hours")
    parser.add_argument(
        "--steps",
        default="0,3",
        help="Comma-separated forecast lead hours. Use 0,3 with 00/06/12/18 cycles for 3-hourly 2023 data.",
    )
    parser.add_argument("--vertical-level", type=float, default=100.0, help="Height above ground in meters")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent NCSS requests")
    parser.add_argument("--timeout", type=int, default=60, help="Per-request timeout in seconds")
    parser.add_argument("--retries", type=int, default=3, help="Retries per request")
    parser.add_argument("--progress-every", type=int, default=100, help="Print progress every N completed requests")
    parser.add_argument("--limit", type=int, default=0, help="Stop after N requests; useful for testing")
    parser.add_argument(
        "--output",
        default="data/raw/gfs/gyeongju_gfs_2023_3hour.csv",
        help="Output CSV path",
    )
    parser.add_argument("--fail-on-error", action="store_true", help="Return non-zero if any request fails")
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    _, failures = run_download(args)
    if failures and args.fail_on_error:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
