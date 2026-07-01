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
DEFAULT_OUTPUT_DIR = ROOT / "data" / "raw" / "weather_warning"
DEFAULT_ENDPOINT = (
    "http://apis.data.go.kr/1360000/WthrWrnInfoService/getWthrWrnList"
)

WEATHER_WARNING_LIST_FIELDNAMES = ["stnId", "title", "tmFc", "tmSeq"]


@dataclass(frozen=True)
class WeatherWarningRequest:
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
    for key_name in (
        "DATA_GO_KR_WEATHER_WARNING_SERVICE_KEY",
        "DATA_GO_KR_SERVICE_KEY",
    ):
        key_value = source.get(key_name, "").strip()
        if key_value:
            return key_name, key_value
    return None


def validate_yyyymmdd(date: str) -> None:
    if not re.fullmatch(r"\d{8}", date):
        raise ValueError(f"date must be YYYYMMDD, got {date!r}")
    datetime.strptime(date, "%Y%m%d")


def build_public_data_url(
    endpoint: str, params: Mapping[str, str], service_key: str
) -> str:
    query_params = {**params, "serviceKey": service_key}
    query = urllib.parse.urlencode(query_params, doseq=True, safe="%")
    return f"{endpoint}?{query}"


def build_weather_warning_request(
    date: str,
    stn_id: str,
    endpoint: str = DEFAULT_ENDPOINT,
    num_of_rows: str = "100",
) -> WeatherWarningRequest:
    validate_yyyymmdd(date)
    params = {
        "dataType": "JSON",
        "numOfRows": num_of_rows,
        "pageNo": "1",
        "stnId": stn_id,
        "fromTmFc": date,
        "toTmFc": date,
    }
    return WeatherWarningRequest(
        kind="weather_warning_list",
        service_name="WthrWrnInfoService",
        endpoint=endpoint,
        params=params,
        output_filename=f"weather_warning_list_{date}_stn{stn_id}.csv",
    )


def fetch_json(url: str, timeout: int = 30) -> Any:
    request = urllib.request.Request(
        url, headers={"User-Agent": "SeaWind-weather-warning-fetch/0.1"}
    )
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
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def collect_fieldnames(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    fieldnames = list(WEATHER_WARNING_LIST_FIELDNAMES)
    seen = set(fieldnames)
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    return fieldnames


def fetch_and_write(
    request: WeatherWarningRequest, service_key: str, output_dir: Path, timeout: int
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
        description="Fetch KMA weather warning list data for one station into a CSV file."
    )
    parser.add_argument("--date", default="20250701", help="Target date in YYYYMMDD.")
    parser.add_argument(
        "--stn-id",
        default="108",
        help="Weather warning station id from the KMA guide. Default: 108.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV files. Default: data/raw/weather_warning.",
    )
    parser.add_argument("--timeout", type=int, default=30, help="HTTP timeout in seconds.")
    args = parser.parse_args(argv)

    key = resolve_service_key()
    if key is None:
        parser.exit(
            2,
            "Missing DATA_GO_KR_WEATHER_WARNING_SERVICE_KEY or "
            "DATA_GO_KR_SERVICE_KEY in .env.\n",
        )
    key_env, service_key = key

    endpoint = os.environ.get("KMA_WEATHER_WARNING_URL", DEFAULT_ENDPOINT)
    request = build_weather_warning_request(args.date, args.stn_id, endpoint=endpoint)

    print(f"Using service key from {key_env}")
    path, row_count = fetch_and_write(request, service_key, args.out_dir, args.timeout)
    print(f"{request.kind}: {row_count} rows -> {relative_to_root(path)}")
    return 0
