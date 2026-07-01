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
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "raw" / "asos"

DEFAULT_HOURLY_ENDPOINT = (
    "http://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
)
DEFAULT_DAILY_ENDPOINT = (
    "http://apis.data.go.kr/1360000/AsosDalyInfoService/getWthrDataList"
)


@dataclass(frozen=True)
class AsosRequest:
    kind: str
    service_name: str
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


def resolve_service_key(env: Mapping[str, str] | None = None) -> tuple[str, str] | None:
    source = env or os.environ
    for key_name in ("DATA_GO_KR_ASOS_SERVICE_KEY", "DATA_GO_KR_SERVICE_KEY"):
        key_value = source.get(key_name, "").strip()
        if key_value:
            return key_name, key_value
    return None


def build_public_data_url(
    endpoint: str, params: Mapping[str, str], service_key: str
) -> str:
    query_params = {**params, "serviceKey": service_key}
    query = urllib.parse.urlencode(query_params, doseq=True, safe="%")
    return f"{endpoint}?{query}"


def build_asos_requests(
    date: str,
    stn_id: str,
    hourly_endpoint: str = DEFAULT_HOURLY_ENDPOINT,
    daily_endpoint: str = DEFAULT_DAILY_ENDPOINT,
) -> list[AsosRequest]:
    validate_yyyymmdd(date)
    hourly_params = {
        "dataType": "JSON",
        "numOfRows": "100",
        "pageNo": "1",
        "dataCd": "ASOS",
        "dateCd": "HR",
        "startDt": date,
        "startHh": "00",
        "endDt": date,
        "endHh": "23",
        "stnIds": stn_id,
    }
    daily_params = {
        "dataType": "JSON",
        "numOfRows": "10",
        "pageNo": "1",
        "dataCd": "ASOS",
        "dateCd": "DAY",
        "startDt": date,
        "endDt": date,
        "stnIds": stn_id,
    }
    return [
        AsosRequest(
            kind="hourly",
            service_name="AsosHourlyInfoService",
            endpoint=hourly_endpoint,
            params=hourly_params,
            output_filename=f"asos_hourly_{date}_stn{stn_id}.csv",
        ),
        AsosRequest(
            kind="daily",
            service_name="AsosDalyInfoService",
            endpoint=daily_endpoint,
            params=daily_params,
            output_filename=f"asos_daily_{date}_stn{stn_id}.csv",
        ),
    ]


def validate_yyyymmdd(date: str) -> None:
    if not re.fullmatch(r"\d{8}", date):
        raise ValueError(f"date must be YYYYMMDD, got {date!r}")
    datetime.strptime(date, "%Y%m%d")


def fetch_json(url: str, timeout: int = 30) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "SeaWind-asos-fetch/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            body = response.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
        body = exc.read()

    text = body.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        preview = text[:500].replace("\n", " ")
        raise RuntimeError(f"API returned non-JSON response, HTTP {status}: {preview}") from exc

    if status >= 400:
        raise RuntimeError(f"API returned HTTP {status}: {payload!r}")
    return payload


def extract_items(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        raise RuntimeError("API response is not a JSON object")

    response = payload.get("response")
    if not isinstance(response, dict):
        raise RuntimeError("API response does not contain response object")

    header = response.get("header", {})
    if isinstance(header, dict):
        result_code = str(header.get("resultCode", ""))
        if result_code not in {"0", "00"}:
            result_msg = header.get("resultMsg", "unknown error")
            raise RuntimeError(f"API resultCode={result_code}, resultMsg={result_msg}")

    body = response.get("body", {})
    if not isinstance(body, dict):
        return []

    items = body.get("items", {})
    if not items:
        return []
    if not isinstance(items, dict):
        raise RuntimeError(f"Unexpected items shape: {items!r}")

    item = items.get("item")
    if item is None:
        return []
    if isinstance(item, dict):
        return [item]
    if isinstance(item, list):
        return [row for row in item if isinstance(row, dict)]
    raise RuntimeError(f"Unexpected item shape: {item!r}")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = collect_fieldnames(rows)
    with path.open("w", encoding="utf-8", newline="") as file:
        if not fieldnames:
            return path
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def collect_fieldnames(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    return fieldnames


def fetch_and_write(
    request: AsosRequest, service_key: str, output_dir: Path, timeout: int
) -> tuple[Path, int]:
    url = build_public_data_url(request.endpoint, request.params, service_key)
    payload = fetch_json(url, timeout=timeout)
    rows = extract_items(payload)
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
        description="Fetch KMA ASOS hourly and daily data for one station into CSV files."
    )
    parser.add_argument("--date", default="20250701", help="Target date in YYYYMMDD.")
    parser.add_argument(
        "--stn-id",
        default="216",
        help="ASOS station id. Default: 216 (Taebaek in the KMA guide table).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV files. Default: data/raw/asos.",
    )
    parser.add_argument("--timeout", type=int, default=30, help="HTTP timeout in seconds.")
    args = parser.parse_args(argv)

    key = resolve_service_key()
    if key is None:
        parser.exit(
            2,
            "Missing DATA_GO_KR_ASOS_SERVICE_KEY or DATA_GO_KR_SERVICE_KEY in .env.\n",
        )
    key_env, service_key = key

    hourly_endpoint = os.environ.get("KMA_ASOS_HOURLY_URL", DEFAULT_HOURLY_ENDPOINT)
    daily_endpoint = os.environ.get("KMA_ASOS_DAILY_URL", DEFAULT_DAILY_ENDPOINT)
    requests = build_asos_requests(
        args.date,
        args.stn_id,
        hourly_endpoint=hourly_endpoint,
        daily_endpoint=daily_endpoint,
    )

    print(f"Using service key from {key_env}")
    for request in requests:
        path, row_count = fetch_and_write(request, service_key, args.out_dir, args.timeout)
        print(f"{request.kind}: {row_count} rows -> {relative_to_root(path)}")
    return 0
