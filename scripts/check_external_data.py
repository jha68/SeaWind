#!/usr/bin/env python3
"""Check configured external weather/spatial data endpoints.

The script is intentionally dependency-free so it can run in a fresh checkout.
It reads .env, calls selected APIs, and writes raw responses under
data/raw/_checks for manual inspection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CHECK_DIR = ROOT / "data" / "raw" / "_checks"


KMA_ENDPOINTS = {
    "kma-ultra-ncst": {
        "label": "KMA ultra short nowcast",
        "url_env": "KMA_ULTRA_SHORT_NOWCAST_URL",
        "default_url": "http://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtNcst",
        "key_env": "DATA_GO_KR_SERVICE_KEY",
        "params": {
            "dataType": "JSON",
            "numOfRows": "1000",
            "pageNo": "1",
            "base_date": "20260629",
            "base_time": "1300",
            "nx": "89",
            "ny": "123",
        },
    },
    "kma-ultra-fcst": {
        "label": "KMA ultra short forecast",
        "url_env": "KMA_ULTRA_SHORT_FORECAST_URL",
        "default_url": "http://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtFcst",
        "key_env": "DATA_GO_KR_SERVICE_KEY",
        "params": {
            "dataType": "JSON",
            "numOfRows": "1000",
            "pageNo": "1",
            "base_date": "20260629",
            "base_time": "1300",
            "nx": "89",
            "ny": "123",
        },
    },
    "kma-short": {
        "label": "KMA short forecast",
        "url_env": "KMA_SHORT_FORECAST_URL",
        "default_url": "http://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst",
        "key_env": "DATA_GO_KR_SERVICE_KEY",
        "params": {
            "dataType": "JSON",
            "numOfRows": "1000",
            "pageNo": "1",
            "base_date": "20260629",
            "base_time": "1100",
            "nx": "89",
            "ny": "123",
        },
    },
    "kma-fcst-version": {
        "label": "KMA forecast version",
        "url_env": "KMA_FORECAST_VERSION_URL",
        "default_url": "http://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getFcstVersion",
        "key_env": "DATA_GO_KR_SERVICE_KEY",
        "params": {
            "dataType": "JSON",
            "numOfRows": "100",
            "pageNo": "1",
            "ftype": "VSRT",
            "basedatetime": "202606291100",
        },
    },
    "kma-asos": {
        "label": "KMA ASOS hourly observations",
        "url_env": "KMA_ASOS_HOURLY_URL",
        "default_url": "http://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList",
        "key_env": "DATA_GO_KR_SERVICE_KEY",
        "key_env_override": "DATA_GO_KR_ASOS_SERVICE_KEY",
        "params": {
            "dataType": "JSON",
            "numOfRows": "100",
            "pageNo": "1",
            "dataCd": "ASOS",
            "dateCd": "HR",
            "startDt": "20260629",
            "startHh": "00",
            "endDt": "20260629",
            "endHh": "13",
            "stnIds": "216",
        },
    },
    "kma-aws": {
        "label": "KMA AWS hourly observations",
        "url_env": "KMA_AWS_HOURLY_URL",
        "default_url": "http://apis.data.go.kr/1360000/AwsHourlyInfoService/getWthrDataList",
        "key_env": "DATA_GO_KR_SERVICE_KEY",
        "params": {
            "dataType": "JSON",
            "numOfRows": "100",
            "pageNo": "1",
            "dataCd": "AWS",
            "dateCd": "HR",
            "startDt": "20260629",
            "startHh": "00",
            "endDt": "20260629",
            "endHh": "13",
        },
    },
    "kma-warning": {
        "label": "KMA weather warnings",
        "url_env": "KMA_WEATHER_WARNING_URL",
        "default_url": "http://apis.data.go.kr/1360000/WthrWrnInfoService/getWthrWrnList",
        "key_env": "DATA_GO_KR_SERVICE_KEY",
        "key_env_override": "DATA_GO_KR_WEATHER_WARNING_SERVICE_KEY",
        "params": {
            "dataType": "JSON",
            "numOfRows": "100",
            "pageNo": "1",
            "stnId": "108",
            "fromTmFc": "202606290000",
            "toTmFc": "202606291400",
        },
    },
}


OPEN_ENDPOINTS = {
    "noaa-gfs": {
        "label": "NOAA GFS AWS Open Data",
        "bucket": "https://noaa-gfs-bdp-pds.s3.amazonaws.com/",
        "prefix": "gfs.20260629/00/atmos/",
    },
    "noaa-gefs": {
        "label": "NOAA GEFS AWS Open Data",
        "bucket": "https://noaa-gefs-pds.s3.amazonaws.com/",
        "prefix": "gefs.20260629/00/atmos/pgrb2sp25/",
    },
    "dwd-icon": {
        "label": "DWD ICON Global directory",
        "url": "https://opendata.dwd.de/weather/nwp/icon/grib/00/",
    },
}


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def request_url(url: str, timeout: int = 30) -> tuple[int, bytes, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "SeaWind-api-check/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get("Content-Type", "")


def build_url(base_url: str, params: dict[str, str]) -> str:
    return f"{base_url}?{urllib.parse.urlencode(params, doseq=True)}"


def public_data_key_params(key_env: str) -> dict[str, str] | None:
    key = os.environ.get(key_env, "").strip()
    if not key:
        return None
    return {"serviceKey": key}


def resolve_public_data_key(spec: dict[str, Any]) -> tuple[str, str] | None:
    override_env = spec.get("key_env_override")
    if override_env:
        override = os.environ.get(override_env, "").strip()
        if override:
            return override_env, override
    key_env = spec["key_env"]
    key = os.environ.get(key_env, "").strip()
    if key:
        return key_env, key
    return None


def parse_json_or_text(body: bytes) -> Any:
    text = body.decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw_text": text[:4000]}


def save_result(name: str, payload: Any) -> Path:
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = CHECK_DIR / f"{stamp}_{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def summarize_public_data(payload: Any) -> str:
    if not isinstance(payload, dict):
        return "non-JSON response"
    response = payload.get("response", {})
    header = response.get("header", {}) if isinstance(response, dict) else {}
    body = response.get("body", {}) if isinstance(response, dict) else {}
    result_code = header.get("resultCode", "unknown")
    result_msg = header.get("resultMsg", "unknown")
    total_count = body.get("totalCount", "unknown") if isinstance(body, dict) else "unknown"
    return f"resultCode={result_code}, resultMsg={result_msg}, totalCount={total_count}"


def check_kma(name: str, overrides: dict[str, str]) -> int:
    spec = KMA_ENDPOINTS[name]
    key = resolve_public_data_key(spec)
    if key is None:
        missing = spec.get("key_env_override") or spec["key_env"]
        print(f"SKIP {name}: missing {missing} in .env")
        return 0
    key_env, key_value = key

    params = {**spec["params"], **overrides, "serviceKey": key_value}
    url = build_url(os.environ.get(spec["url_env"], spec["default_url"]), params)
    status, body, content_type = request_url(url)
    payload = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "name": name,
        "label": spec["label"],
        "key_env": key_env,
        "status": status,
        "content_type": content_type,
        "url_without_key": build_url(
            os.environ.get(spec["url_env"], spec["default_url"]),
            {k: v for k, v in params.items() if k != "serviceKey"},
        ),
        "response": parse_json_or_text(body),
    }
    path = save_result(name, payload)
    print(f"{name}: HTTP {status}, {summarize_public_data(payload['response'])}")
    if status in {401, 403}:
        print(f"  auth: check that {spec['label']} is approved for the key in {key_env}")
    print(f"  saved: {path.relative_to(ROOT)}")
    return 0 if status < 500 else 1


def parse_s3_list(body: bytes) -> dict[str, Any]:
    root = ET.fromstring(body)
    namespace = ""
    if root.tag.startswith("{"):
        namespace = root.tag.split("}", 1)[0] + "}"
    contents = []
    for node in root.findall(f"{namespace}Contents"):
        key = node.findtext(f"{namespace}Key")
        size = node.findtext(f"{namespace}Size")
        modified = node.findtext(f"{namespace}LastModified")
        contents.append({"key": key, "size": size, "last_modified": modified})
    return {"object_count": len(contents), "objects": contents[:20]}


def check_s3_listing(name: str, spec: dict[str, str], overrides: dict[str, str]) -> int:
    prefix = overrides.get("prefix", spec["prefix"])
    query = urllib.parse.urlencode({"list-type": "2", "prefix": prefix, "max-keys": "20"})
    url = f"{spec['bucket']}?{query}"
    status, body, content_type = request_url(url)
    parsed: Any
    if status == 200:
        parsed = parse_s3_list(body)
    else:
        parsed = parse_json_or_text(body)
    payload = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "name": name,
        "label": spec["label"],
        "status": status,
        "content_type": content_type,
        "prefix": prefix,
        "response": parsed,
    }
    path = save_result(name, payload)
    count = parsed.get("object_count", "unknown") if isinstance(parsed, dict) else "unknown"
    print(f"{name}: HTTP {status}, objects={count}")
    print(f"  saved: {path.relative_to(ROOT)}")
    return 0 if status < 500 else 1


def check_html_index(name: str, spec: dict[str, str]) -> int:
    status, body, content_type = request_url(spec["url"])
    text = body.decode("utf-8", errors="replace")
    payload = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "name": name,
        "label": spec["label"],
        "status": status,
        "content_type": content_type,
        "url": spec["url"],
        "preview": text[:4000],
    }
    path = save_result(name, payload)
    print(f"{name}: HTTP {status}, bytes={len(body)}")
    print(f"  saved: {path.relative_to(ROOT)}")
    return 0 if status < 500 else 1


def print_sources() -> None:
    print(
        textwrap.dedent(
            """
            Manual/static sources to register after download:
            - NGII DEM: public data portal / 국토지리정보원 DEM
            - SRTM 30m DEM: USGS EarthExplorer or NASA Earthdata
            - Global Wind Atlas: https://globalwindatlas.info/
            - ESA WorldCover 10m: https://esa-worldcover.org/
            - 환경부 토지피복지도: 환경공간정보서비스 / 공공데이터포털 WMS

            For static data, record source URL, license, download date, bounding box,
            original filename, and any preprocessing script used to make features.
            """
        ).strip()
    )


def parse_kv(values: list[str]) -> dict[str, str]:
    parsed = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--param must be KEY=VALUE, got: {value}")
        key, item = value.split("=", 1)
        parsed[key] = item
    return parsed


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        nargs="?",
        default="all",
        choices=[
            "all",
            "kma-ultra-ncst",
            "kma-ultra-fcst",
            "kma-short",
            "kma-fcst-version",
            "kma-asos",
            "kma-aws",
            "kma-warning",
            "noaa-gfs",
            "noaa-gefs",
            "dwd-icon",
            "static-sources",
        ],
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        help="Override request parameter, for example --param base_date=20260629.",
    )
    args = parser.parse_args(argv)
    overrides = parse_kv(args.param)

    if args.dataset == "static-sources":
        print_sources()
        return 0

    names = (
        list(KMA_ENDPOINTS) + list(OPEN_ENDPOINTS)
        if args.dataset == "all"
        else [args.dataset]
    )

    exit_code = 0
    for name in names:
        if name in KMA_ENDPOINTS:
            exit_code |= check_kma(name, overrides)
        elif name in {"noaa-gfs", "noaa-gefs"}:
            exit_code |= check_s3_listing(name, OPEN_ENDPOINTS[name], overrides)
        elif name == "dwd-icon":
            exit_code |= check_html_index(name, OPEN_ENDPOINTS[name])
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
