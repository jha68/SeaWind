from __future__ import annotations

import argparse
import csv
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "raw" / "aws"
DEFAULT_ENDPOINT = "https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-aws2_min"

AWS_MIN_FIELDNAMES = [
    "tm_kst",
    "stn",
    "wd1",
    "ws1",
    "wds",
    "wss",
    "wd10",
    "ws10",
    "ta",
    "re",
    "rn_15m",
    "rn_60m",
    "rn_12h",
    "rn_day",
    "hm",
    "pa",
    "ps",
    "td",
]


@dataclass(frozen=True)
class AwsMinRequest:
    endpoint: str
    params: dict[str, str]
    output_filename: str


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def validate_yyyymmdd(date: str) -> None:
    if not re.fullmatch(r"\d{8}", date):
        raise ValueError(f"date must be YYYYMMDD, got {date!r}")
    datetime.strptime(date, "%Y%m%d")


def build_aws_min_request(
    date: str, stn: str, endpoint: str = DEFAULT_ENDPOINT
) -> AwsMinRequest:
    validate_yyyymmdd(date)
    params = {
        "tm1": f"{date}0000",
        "tm2": f"{date}2359",
        "stn": stn,
        "disp": "0",
        "help": "0",
    }
    return AwsMinRequest(
        endpoint=endpoint,
        params=params,
        output_filename=f"aws_min_{date}_stn{stn}.csv",
    )


def build_apihub_url(endpoint: str, params: Mapping[str, str], auth_key: str) -> str:
    query_params = {**params, "authKey": auth_key}
    query = urllib.parse.urlencode(query_params, doseq=True)
    return f"{endpoint}?{query}"


def fetch_text(url: str, timeout: int = 60) -> str:
    request = urllib.request.Request(
        url, headers={"User-Agent": "SeaWind-apihub-aws-min-fetch/0.1"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            body = response.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
        body = exc.read()

    text = decode_apihub_body(body)
    if status >= 400:
        preview = text[:500].replace("\n", " ")
        raise RuntimeError(f"APIHub returned HTTP {status}: {preview}")
    return text


def decode_apihub_body(body: bytes) -> str:
    for encoding in ("utf-8", "cp949", "euc-kr"):
        try:
            return body.decode(encoding)
        except UnicodeDecodeError:
            continue
    return body.decode("utf-8", errors="replace")


def parse_aws_min_text(text: str) -> list[dict[str, str]]:
    check_apihub_error(text)
    rows: list[dict[str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        values = line.split()
        if len(values) != len(AWS_MIN_FIELDNAMES):
            raise RuntimeError(f"Unexpected AWS minute data row shape: {line!r}")
        rows.append(dict(zip(AWS_MIN_FIELDNAMES, values)))
    return rows


def check_apihub_error(text: str) -> None:
    stripped = text.strip()
    if not stripped.startswith("{"):
        return
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return

    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict):
        return

    status = result.get("status", "unknown")
    message = result.get("message", "unknown error")
    raise RuntimeError(f"APIHub result status={status}, message={message}")


def write_csv(path: Path, rows: Sequence[Mapping[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=AWS_MIN_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def fetch_and_write(
    request: AwsMinRequest, auth_key: str, output_dir: Path, timeout: int
) -> tuple[Path, int]:
    url = build_apihub_url(request.endpoint, request.params, auth_key)
    text = fetch_text(url, timeout=timeout)
    rows = parse_aws_min_text(text)
    path = write_csv(output_dir / request.output_filename, rows)
    return path, len(rows)


def relative_to_root(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(
        description="Fetch KMA APIHub AWS minute data for one station into a CSV file."
    )
    parser.add_argument("--date", default="20250701", help="Target date in YYYYMMDD.")
    parser.add_argument(
        "--stn",
        default="216",
        help="AWS station id. Default: 216, matching the existing ASOS sample station.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV files. Default: data/raw/aws.",
    )
    parser.add_argument("--timeout", type=int, default=90, help="HTTP timeout in seconds.")
    args = parser.parse_args(argv)

    auth_key = os.environ.get("KMA_APIHUB_KEY", "").strip()
    if not auth_key:
        parser.exit(2, "Missing KMA_APIHUB_KEY in .env or environment.\n")

    endpoint = os.environ.get("KMA_APIHUB_AWS_MIN_URL", DEFAULT_ENDPOINT)
    request = build_aws_min_request(args.date, args.stn, endpoint=endpoint)
    path, row_count = fetch_and_write(request, auth_key, args.out_dir, args.timeout)
    print(f"aws_min: {row_count} rows -> {relative_to_root(path)}")
    return 0
