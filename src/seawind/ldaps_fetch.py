from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENDPOINT = "https://apihub.kma.go.kr/api/typ06/url/nwp_vars_down.php"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "raw" / "ldaps"
DEFAULT_STATUS_FILENAME = "progress.md"
DEFAULT_USER_AGENT = "SeaWind-ldaps-fetch/0.1"
TEMPORARY_FAILURE_EXIT_CODE = 75
KST = timezone(timedelta(hours=9))

DEFAULT_PARAMS = {
    "nwp": "l015",
    "sub": "pres",
    "vars": "tmpr",
    "pres": "850",
    "ef": "24",
    "dataType": "TEXT",
}

# Extracted from docs/daycon/nwp_grib_guidance.pdf, pages 25-29.
UM_LDAPS_PRESSURE_LEVELS = (
    "1000",
    "975",
    "950",
    "925",
    "900",
    "875",
    "850",
    "800",
    "750",
    "700",
    "650",
    "600",
    "550",
    "500",
    "450",
    "400",
    "350",
    "300",
    "250",
    "200",
    "150",
    "100",
    "70",
    "50",
)

UM_LDAPS_PRES_VARIABLES = {
    "dzdt": "Vertical Velocity (Pressure Level)",
    "ugrd": "U-component of wind",
    "vgrd": "V-component of wind",
    "ghgt": "Geopotential Height (Pressure Level)",
    "tmpr": "Temperature (Pressure Level)",
    "rhic": "RH wrt. Ice ON PLEV",
    "rhwt": "Relative Humidity",
}

UM_LDAPS_UNIS_VARIABLES = {
    "ndns": "Net Down Surface SW Flux",
    "swdr": "Direct SW Flux (ON RHO LEVELS)",
    "swdf": "Diffuse SW RAD Flux (ON RHO LEVELS)",
    "tdsw": "Total Downward Sfc. SW Flux",
    "ndnl": "Net Downward Sfc. LW Flux",
    "oulw": "Outgoing LW Flux (TOA)",
    "dlws": "Downward LW RAD Flux (Surface)",
    "ncpc": "Large-scale Precipitation",
    "snol": "Large-scale Snow",
    "lspr": "Large-scale Precipitation Rate",
    "lssr": "Large-scale Snowfall Rate",
    "hpba": "Boundary Layer Depth after B. LAYER",
    "hfso": "Heat Flux from Sfc. to Deep Soil 1",
    "llri": "Lowest Layer Bulk Richardson No.",
    "ugrd": "U-Component of wind",
    "vgrd": "V-Component of wind",
    "hfsf": "Sfc. Heat Flux",
    "xblw": "X-comp. Sfc. & BL Wind Stress",
    "yblw": "Y-comp. Sfc. & BL Wind Stress",
    "lhtf": "Latent Heat NET Flux",
    "tmpr": "Temperature",
    "tmin": "minimum Temperature",
    "tmax": "Maximum Temperature",
    "spfh": "Specific Humidity",
    "tomf": "Total Surf Moisture Flux per time step",
    "rhwt": "Relative Humidity",
    "visi": "Visibility",
    "fogf": "Fog Fraction",
    "dptp": "Dewpoint Temperature",
    "pvis": "Prob. of Visibility less than 5km",
    "15tl": "TL of 1.5m",
    "15qt": "QT of 1.5m",
    "visp": "visibility at 1.5m (incl precip)",
    "htbm": "Turbulent mixing height after B. Layer",
    "scst": "Stratocum. over Stable BL Indicator",
    "dscn": "Decoupled SC. not over CU. Indicator",
    "dsco": "Decoupled SC. over CU. Indicator",
    "hdlb": "Height of Decoupled Layer Base",
    "maxg": "Maximum Wind Speed",
    "cblt": "Combined Boundary Layer Type",
    "snom": "Land Snow Melt Amount",
    "rofr": "Surface Runoff rate",
    "srof": "Sub-Surface Runoff Rate",
    "vlcd": "Very Low Cloud Cover",
    "lcdc": "Low Cloud Cover",
    "mcdc": "Medium Cloud Cover",
    "hcdc": "High Cloud Cover",
    "cb25": "Cloud Base for >2.5 Octa",
    "cb45": "Cloud Base for >4.5 Octa",
    "tcar": "Total Cloud Amount - Random Overlap",
    "tcam": "Total Cloud Amount - Max/Rdm Overlp",
    "cfb1": "Cloud Fraction below 1000FT ASL",
    "lcbs": "Low Cloud base (FT ASL)",
    "wbfl": "Wet Bulb Freezing Level Height",
    "tcth": "Total Cloud Top Height",
    "50un": "50m-Wind U-component minimum",
    "50vn": "50m-Wind V-component minimum",
    "50ux": "50m-Wind U-component maximum",
    "50vx": "50m-Wind V-component maximum",
    "prms": "Pressure Reduced to MSL",
    "snoa": "Snow Amount over Land AFT TSTP",
    "tmps": "Surface Temperature",
    "hpbl": "Planetary Boundary Layer Height",
    "sfcr": "Surface Roughness",
    "land": "Land COVER",
    "fice": "Fraction of Sea Ice",
    "dist": "Orography",
    "pres": "Surface Pressure",
}

UM_LDAPS_UNIS_VARIABLES.update(
    {f"shf{i}": "Surface Sensible Heat Flux on Tiles" for i in range(1, 10)}
)
UM_LDAPS_UNIS_VARIABLES.update(
    {f"net{i}": "Surface Net Radiation on Tiles" for i in range(1, 10)}
)
UM_LDAPS_UNIS_VARIABLES.update(
    {f"sto{i}": "Surface Temp. on Tiles" for i in range(1, 10)}
)
UM_LDAPS_UNIS_VARIABLES.update(
    {f"hcn{i}": "Canopy Height on PFTS" for i in range(1, 6)}
)
UM_LDAPS_UNIS_VARIABLES.update(
    {f"wcn{i}": "Canopy Water ON Tiles" for i in range(1, 6)}
)
UM_LDAPS_UNIS_VARIABLES.update(
    {f"15t{i}": "1.5m Temperature over Tiles" for i in range(1, 10)}
)
UM_LDAPS_UNIS_VARIABLES.update(
    {f"15h{i}": "1.5m Specific Humidity over Tiles" for i in range(1, 10)}
)
UM_LDAPS_UNIS_VARIABLES.update(
    {f"stc{i}": "Stomatal Conductance on PFTS" for i in range(1, 6)}
)
UM_LDAPS_UNIS_VARIABLES.update(
    {f"smc{i}": "Soil Moisture Content in a Layer" for i in range(1, 5)}
)
UM_LDAPS_UNIS_VARIABLES.update(
    {f"tso{i}": "Soil Temperature" for i in range(1, 5)}
)

UM_LDAPS_VARIABLE_SETS = {
    "wind_surface": {
        "sub": "unis",
        "vars": (
            "ugrd,vgrd,50un,50vn,50ux,50vx,maxg,tmpr,rhwt,spfh,"
            "prms,pres,hpbl,ncpc,lspr,lcdc,mcdc,hcdc,tcar,tcam"
        ),
    },
    "wind_pressure_850": {
        "sub": "pres",
        "pres": "850",
        "vars": "ugrd,vgrd,tmpr,rhwt,ghgt",
    },
}


class ApiHubResponseError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        is_rate_limited: bool = False,
        is_auth_error: bool = False,
    ) -> None:
        super().__init__(message)
        self.is_rate_limited = is_rate_limited
        self.is_auth_error = is_auth_error

    @property
    def should_try_next_key(self) -> bool:
        return self.is_rate_limited or self.is_auth_error


def api_error_exit_code(error: ApiHubResponseError) -> int:
    if error.is_rate_limited:
        return TEMPORARY_FAILURE_EXIT_CODE
    return 1


@dataclass(frozen=True)
class LdapsFetchConfig:
    endpoint: str
    params: dict[str, str]
    start_date: str
    end_date: str
    run_hours: tuple[str, ...]
    output_dir: Path
    progress_file: Path
    timeout: int
    sleep_seconds: float
    overwrite: bool
    retry_seconds: float = 60.0
    status_file: Path | None = None


@dataclass(frozen=True)
class LdapsRequest:
    date: str
    tmfc: str
    endpoint: str
    params: dict[str, str]
    output_path: Path


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def parse_nwp_vars_template_url(
    url: str,
) -> tuple[str, dict[str, str], str | None, str | None]:
    parsed = urllib.parse.urlparse(url)
    endpoint = urllib.parse.urlunparse(
        (parsed.scheme, parsed.netloc, parsed.path, "", "", "")
    )
    params: dict[str, str] = {}
    auth_key: str | None = None
    run_hour: str | None = None

    for key, value in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
        if key == "authKey":
            auth_key = value or None
            continue
        if key == "tmfc":
            if re.fullmatch(r"\d{10}", value):
                run_hour = value[-2:]
            elif re.fullmatch(r"\d{12}", value):
                run_hour = value[-4:-2]
            continue
        if value != "":
            params[key] = value

    return endpoint, params, auth_key, run_hour


def build_apihub_url(endpoint: str, params: Mapping[str, str], auth_key: str) -> str:
    query = urllib.parse.urlencode({**params, "authKey": auth_key}, safe="%")
    return f"{endpoint}?{query}"


def parse_auth_keys(*values: str | None) -> tuple[str, ...]:
    keys: list[str] = []
    for value in values:
        if not value:
            continue
        for key in re.split(r"[\s,]+", value.strip()):
            if key and key not in keys:
                keys.append(key)
    return tuple(keys)


def parse_csv_values(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    values: list[str] = []
    for item in re.split(r"[\s,]+", value.strip()):
        if item and item not in values:
            values.append(item)
    return tuple(values)


def apply_variable_set(params: Mapping[str, str], set_name: str) -> dict[str, str]:
    if set_name not in UM_LDAPS_VARIABLE_SETS:
        available = ", ".join(sorted(UM_LDAPS_VARIABLE_SETS))
        raise ValueError(f"Unknown LDAPS variable set {set_name!r}. Available: {available}")

    updated = dict(params)
    updated.update(UM_LDAPS_VARIABLE_SETS[set_name])
    if updated.get("sub") != "pres":
        updated.pop("pres", None)
    return updated


def validate_um_ldaps_params(params: Mapping[str, str]) -> None:
    if params.get("nwp") != "l015":
        return

    sub = params.get("sub", "")
    variables = parse_csv_values(params.get("vars"))
    if not variables:
        raise ValueError("KMA_LDAPS_VARS must include at least one variable.")

    if sub == "pres":
        pres = str(params.get("pres", ""))
        if pres not in UM_LDAPS_PRESSURE_LEVELS:
            levels = ", ".join(UM_LDAPS_PRESSURE_LEVELS)
            raise ValueError(f"Unsupported LDAPS pressure level {pres!r}. Available: {levels}")
        allowed = UM_LDAPS_PRES_VARIABLES
    elif sub == "unis":
        allowed = UM_LDAPS_UNIS_VARIABLES
    else:
        raise ValueError("KMA_LDAPS_SUB must be 'pres' or 'unis' for nwp=l015.")

    unknown = [variable for variable in variables if variable not in allowed]
    if unknown:
        allowed_names = ", ".join(sorted(allowed))
        raise ValueError(
            f"Unsupported LDAPS {sub} variable(s): {', '.join(unknown)}. "
            f"Available: {allowed_names}"
        )


def validate_yyyymmdd(value: str, field_name: str = "date") -> None:
    if not re.fullmatch(r"\d{8}", value):
        raise ValueError(f"{field_name} must be YYYYMMDD, got {value!r}")
    datetime.strptime(value, "%Y%m%d")


def validate_year(value: str) -> str:
    if not re.fullmatch(r"\d{4}", value):
        raise ValueError(f"year must be YYYY, got {value!r}")
    year = int(value)
    if not 1 <= year <= 9999:
        raise ValueError(f"year must be between 0001 and 9999, got {value!r}")
    return value


def parse_date(value: str) -> date:
    validate_yyyymmdd(value)
    return datetime.strptime(value, "%Y%m%d").date()


def format_date(value: date) -> str:
    return value.strftime("%Y%m%d")


def iter_dates(start: str, end: str) -> list[str]:
    current = parse_date(start)
    last = parse_date(end)
    if current > last:
        raise ValueError(f"start_date must be <= end_date, got {start} > {end}")

    values: list[str] = []
    while current <= last:
        values.append(format_date(current))
        current += timedelta(days=1)
    return values


def normalize_run_hours(value: str | Sequence[str] | None) -> tuple[str, ...]:
    if value is None:
        return ("12",)
    if isinstance(value, str):
        pieces = re.split(r"[, ]+", value.strip())
    else:
        pieces = list(value)

    hours: list[str] = []
    for piece in pieces:
        if piece == "":
            continue
        hour = piece.zfill(2)
        if not re.fullmatch(r"\d{2}", hour) or not 0 <= int(hour) <= 23:
            raise ValueError(f"run hour must be 00-23, got {piece!r}")
        if hour not in hours:
            hours.append(hour)
    if not hours:
        raise ValueError("at least one run hour is required")
    return tuple(hours)


def build_daily_requests(config: LdapsFetchConfig, day: str) -> list[LdapsRequest]:
    validate_yyyymmdd(day)
    validate_um_ldaps_params(config.params)
    variables = parse_csv_values(config.params.get("vars"))
    requests: list[LdapsRequest] = []
    for run_hour in config.run_hours:
        for variable in variables:
            tmfc = f"{day}{run_hour}"
            params = {**config.params, "vars": variable, "tmfc": tmfc}
            output_path = build_output_path(config.output_dir, params, day, tmfc)
            requests.append(
                LdapsRequest(
                    date=day,
                    tmfc=tmfc,
                    endpoint=config.endpoint,
                    params=params,
                    output_path=output_path,
                )
            )
    return requests


def build_output_path(output_dir: Path, params: Mapping[str, str], day: str, tmfc: str) -> Path:
    nwp = sanitize_filename_part(params.get("nwp", "nwp"))
    sub = sanitize_filename_part(params.get("sub", "data"))
    vars_part = sanitize_filename_part(params.get("vars", "vars"))
    level_part = ""
    if params.get("sub") == "pres" and params.get("pres"):
        level_part = f"_p{sanitize_filename_part(params['pres'])}"
    ef = int(params.get("ef", "0"))
    filename = f"ldaps_{nwp}_{sub}_{vars_part}{level_part}_{tmfc}_f{ef:03d}.csv"
    return output_dir / day[:4] / day[4:6] / filename


def sanitize_filename_part(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    return sanitized.strip("-") or "value"


def decode_body(body: bytes) -> str:
    for encoding in ("utf-8", "cp949", "euc-kr"):
        try:
            return body.decode(encoding)
        except UnicodeDecodeError:
            continue
    return body.decode("utf-8", errors="replace")


def validate_response_body(body: bytes, status: int = 200) -> None:
    text = decode_body(body)
    preview = text[:500].replace("\n", " ")
    if status >= 400:
        raise ApiHubResponseError(
            f"APIHub returned HTTP {status}: {preview}",
            is_rate_limited=status == 429,
            is_auth_error=status in {401, 403},
        )

    stripped = text.strip()
    if not stripped:
        raise ApiHubResponseError("APIHub returned an empty response")

    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            message = extract_error_message(payload)
            if message:
                raise ApiHubResponseError(
                    message,
                    is_rate_limited=is_rate_limit_message(message),
                    is_auth_error=is_auth_error_message(message),
                )

    if looks_like_error_text(stripped):
        raise ApiHubResponseError(
            preview,
            is_rate_limited=is_rate_limit_message(preview),
            is_auth_error=is_auth_error_message(preview),
        )


def extract_error_message(payload: Mapping[str, object]) -> str | None:
    result = payload.get("result")
    if isinstance(result, Mapping):
        status = str(result.get("status", "")).strip()
        message = str(result.get("message", "")).strip()
        if status or message:
            return f"APIHub result status={status or 'unknown'}, message={message or 'unknown'}"

    response = payload.get("response")
    if isinstance(response, Mapping):
        header = response.get("header")
        if isinstance(header, Mapping):
            code = str(header.get("resultCode", "")).strip()
            message = str(header.get("resultMsg", "")).strip()
            if code and code not in {"0", "00"}:
                return f"API resultCode={code}, resultMsg={message or 'unknown'}"

    if "error" in payload:
        return str(payload["error"])
    return None


def looks_like_error_text(text: str) -> bool:
    head = text[:300].upper()
    if head.startswith("<") and "SERVICE" in head and "ERROR" in head:
        return True
    return any(
        marker in head
        for marker in (
            "LIMITED_NUMBER_OF_SERVICE_REQUESTS",
            "SERVICE KEY",
            "AUTHKEY",
            "INVALID",
            "ERROR",
        )
    )


def is_rate_limit_message(message: str) -> bool:
    upper = message.upper()
    return any(marker in upper for marker in ("LIMIT", "QUOTA", "EXCEED", "TOO MANY"))


def is_auth_error_message(message: str) -> bool:
    upper = message.upper()
    return any(
        marker in upper
        for marker in (
            "AUTHKEY",
            "AUTH KEY",
            "SERVICE KEY",
            "UNAUTHORIZED",
            "FORBIDDEN",
            "INVALID",
            "EXPIRED",
            "SUSPEND",
            "STOP",
            "NOT REGISTERED",
            "등록",
            "인증",
            "승인",
            "정지",
            "중지",
        )
    )


def fetch_url_bytes(url: str, timeout: int) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            body = response.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
        body = exc.read()

    validate_response_body(body, status=status)
    return body


def write_bytes_atomic(path: Path, body: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_bytes(body)
    tmp_path.replace(path)
    return path


def existing_file_is_complete(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        validate_response_body(path.read_bytes())
    except ApiHubResponseError:
        return False
    return True


def request_fingerprint(config: LdapsFetchConfig) -> str:
    payload = {
        "endpoint": config.endpoint,
        "params": sorted(config.params.items()),
        "start_date": config.start_date,
        "end_date": config.end_date,
        "run_hours": list(config.run_hours),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_progress(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Unexpected progress file shape: {path}")
    return payload


def save_progress(
    config: LdapsFetchConfig,
    *,
    completed_date: str,
    completed_tmfcs: Sequence[str],
    files: Sequence[str],
    note: str,
) -> None:
    validate_yyyymmdd(completed_date, "completed_date")
    payload = {
        "dataset": "kma_apihub_nwp_vars_down",
        "request_fingerprint": request_fingerprint(config),
        "range": {
            "start_date": config.start_date,
            "end_date": config.end_date,
        },
        "request": {
            "endpoint": config.endpoint,
            "params": dict(sorted(config.params.items())),
            "run_hours": list(config.run_hours),
        },
        "last_completed_date": completed_date,
        "last_completed_tmfcs": list(completed_tmfcs),
        "last_completed_files": list(files),
        "note": note,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    config.progress_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = config.progress_file.with_name(f".{config.progress_file.name}.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(config.progress_file)


def status_file_path(config: LdapsFetchConfig) -> Path:
    return config.status_file or config.output_dir / DEFAULT_STATUS_FILENAME


def collection_year_label(config: LdapsFetchConfig) -> str:
    start_year = config.start_date[:4]
    end_year = config.end_date[:4]
    return start_year if start_year == end_year else f"{start_year}-{end_year}"


def markdown_text(value: object) -> str:
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def write_progress_markdown(
    config: LdapsFetchConfig,
    *,
    status: str,
    message: str,
    days_completed: int = 0,
    total_days: int | None = None,
    current_day: str | None = None,
    current_day_index: int | None = None,
    current_request: LdapsRequest | None = None,
    current_file_index: int | None = None,
    current_day_files: int = 0,
    total_day_files: int = 0,
) -> Path:
    if total_days is None:
        total_days = len(iter_dates(config.start_date, config.end_date))
    bounded_completed = min(max(days_completed, 0), total_days)
    percentage = (bounded_completed / total_days * 100.0) if total_days else 100.0

    try:
        checkpoint = load_progress(config.progress_file)
    except Exception as exc:
        checkpoint = {}
        message = f"{message}; checkpoint read error: {type(exc).__name__}: {exc}"
    last_completed = checkpoint.get("last_completed_date", "none")

    lines = [
        "# LDAPS collection progress",
        "",
        f"- Status: `{markdown_text(status)}`",
        f"- Collection year: `{collection_year_label(config)}`",
        f"- Range: `{config.start_date}` - `{config.end_date}`",
        f"- Completed days: `{bounded_completed} / {total_days}` ({percentage:.2f}%)",
        f"- Last completed date: `{markdown_text(last_completed)}`",
        f"- JSON checkpoint: `{markdown_text(relative_to_root(config.progress_file))}`",
        f"- Retry interval: `{config.retry_seconds:g}` seconds",
    ]
    if current_day:
        day_position = f"{current_day_index} / {total_days}" if current_day_index else "unknown"
        lines.append(f"- Current day: `{current_day}` ({day_position})")
    if total_day_files:
        lines.append(
            f"- Current-day files: `{current_day_files} / {total_day_files}`"
        )
    if current_request:
        variable = current_request.params.get("vars", "unknown")
        request_position = (
            f"{current_file_index} / {total_day_files}"
            if current_file_index and total_day_files
            else "unknown"
        )
        lines.extend(
            [
                f"- Current request: `{current_request.tmfc}` / `{markdown_text(variable)}` "
                f"({request_position})",
                f"- Current output: `{markdown_text(relative_to_root(current_request.output_path))}`",
            ]
        )
    lines.extend(
        [
            f"- Updated at (KST): `{datetime.now(KST).isoformat()}`",
            f"- Message: {markdown_text(message)}",
            "",
            "This file is updated atomically by the LDAPS collector. The JSON checkpoint is the resume source of truth.",
            "",
        ]
    )

    path = status_file_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text("\n".join(lines), encoding="utf-8")
    tmp_path.replace(path)
    return path


def next_pending_date(config: LdapsFetchConfig, progress: Mapping[str, object]) -> str:
    fingerprint = str(progress.get("request_fingerprint", ""))
    if fingerprint and fingerprint != request_fingerprint(config):
        return config.start_date

    last_completed = progress.get("last_completed_date")
    if not isinstance(last_completed, str):
        return config.start_date
    try:
        completed_date = parse_date(last_completed)
    except ValueError:
        return config.start_date

    start = parse_date(config.start_date)
    end = parse_date(config.end_date)
    if completed_date < start:
        return config.start_date
    if completed_date >= end:
        return format_date(end + timedelta(days=1))
    return format_date(completed_date + timedelta(days=1))


def relative_to_root(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def run_collection(
    config: LdapsFetchConfig,
    auth_keys: Sequence[str],
    fetcher: Callable[[str, int], bytes] = fetch_url_bytes,
) -> int:
    if not auth_keys:
        raise ValueError("At least one APIHub auth key is required.")

    progress = load_progress(config.progress_file)
    start = next_pending_date(config, progress)
    all_days = iter_dates(config.start_date, config.end_date)
    total_days = len(all_days)
    if parse_date(start) > parse_date(config.end_date):
        write_progress_markdown(
            config,
            status="completed",
            message="Collection was already complete.",
            days_completed=total_days,
            total_days=total_days,
        )
        print(
            f"ldaps: already complete through {config.end_date} "
            f"({relative_to_root(config.progress_file)})"
        )
        return 0

    start_day_index = all_days.index(start) + 1
    write_progress_markdown(
        config,
        status="running",
        message="Collection started or resumed.",
        days_completed=start_day_index - 1,
        total_days=total_days,
        current_day=start,
        current_day_index=start_day_index,
    )

    collected = 0
    for day in iter_dates(start, config.end_date):
        day_index = all_days.index(day) + 1
        requests = build_daily_requests(config, day)
        completed_tmfcs: list[str] = []
        completed_files: list[str] = []
        downloaded_for_day = False

        for request_index, request in enumerate(requests, start=1):
            if not config.overwrite and existing_file_is_complete(request.output_path):
                completed_tmfcs.append(request.tmfc)
                completed_files.append(relative_to_root(request.output_path))
                write_progress_markdown(
                    config,
                    status="running",
                    message="Skipped an existing valid file.",
                    days_completed=day_index - 1,
                    total_days=total_days,
                    current_day=day,
                    current_day_index=day_index,
                    current_request=request,
                    current_file_index=request_index,
                    current_day_files=len(completed_files),
                    total_day_files=len(requests),
                )
                continue

            def update_retry_status(message: str) -> None:
                write_progress_markdown(
                    config,
                    status="retrying",
                    message=message,
                    days_completed=day_index - 1,
                    total_days=total_days,
                    current_day=day,
                    current_day_index=day_index,
                    current_request=request,
                    current_file_index=request_index,
                    current_day_files=len(completed_files),
                    total_day_files=len(requests),
                )

            write_progress_markdown(
                config,
                status="running",
                message="Downloading the current request.",
                days_completed=day_index - 1,
                total_days=total_days,
                current_day=day,
                current_day_index=day_index,
                current_request=request,
                current_file_index=request_index,
                current_day_files=len(completed_files),
                total_day_files=len(requests),
            )
            try:
                body = fetch_with_auth_keys(
                    request,
                    auth_keys,
                    fetcher,
                    config.timeout,
                    config.retry_seconds,
                    on_retry=update_retry_status,
                )
                write_bytes_atomic(request.output_path, body)
            except Exception as exc:
                update_retry_status(
                    f"{type(exc).__name__}: {exc}; retrying from the saved checkpoint."
                )
                raise
            completed_tmfcs.append(request.tmfc)
            completed_files.append(relative_to_root(request.output_path))
            collected += 1
            downloaded_for_day = True
            write_progress_markdown(
                config,
                status="running",
                message="Saved the current request.",
                days_completed=day_index - 1,
                total_days=total_days,
                current_day=day,
                current_day_index=day_index,
                current_request=request,
                current_file_index=request_index,
                current_day_files=len(completed_files),
                total_day_files=len(requests),
            )

            if config.sleep_seconds > 0:
                time.sleep(config.sleep_seconds)

        save_progress(
            config,
            completed_date=day,
            completed_tmfcs=completed_tmfcs,
            files=completed_files,
            note="downloaded" if downloaded_for_day else "skipped existing files",
        )
        write_progress_markdown(
            config,
            status="running" if day_index < total_days else "completed",
            message="Completed the day.",
            days_completed=day_index,
            total_days=total_days,
        )
        print(f"ldaps: saved through {day} -> {relative_to_root(config.progress_file)}")

    return collected


def run_collection_forever(
    config: LdapsFetchConfig,
    auth_keys: Sequence[str],
    collector: Callable[[LdapsFetchConfig, Sequence[str]], int] = run_collection,
    sleeper: Callable[[float], None] = time.sleep,
) -> int:
    """Run until collection completes, retrying every runtime error indefinitely."""
    while True:
        try:
            return collector(config, auth_keys)
        except Exception as exc:
            try:
                path = status_file_path(config)
                existing_status = (
                    path.read_text(encoding="utf-8") if path.exists() else ""
                )
                if "- Status: `retrying`" not in existing_status:
                    write_progress_markdown(
                        config,
                        status="retrying",
                        message=f"{type(exc).__name__}: {exc}; waiting before retry.",
                    )
            except Exception as status_exc:
                print(
                    f"ldaps: could not update progress.md: "
                    f"{type(status_exc).__name__}: {status_exc}",
                    flush=True,
                )
            print(
                f"ldaps: collection failed with {type(exc).__name__}: {exc}; "
                f"retrying from saved progress in {config.retry_seconds:g}s",
                flush=True,
            )
            if config.retry_seconds > 0:
                sleeper(config.retry_seconds)


def fetch_with_auth_keys(
    request: LdapsRequest,
    auth_keys: Sequence[str],
    fetcher: Callable[[str, int], bytes],
    timeout: int,
    retry_seconds: float,
    on_retry: Callable[[str], None] | None = None,
) -> bytes:
    while True:
        retryable_reasons: list[str] = []
        for index, auth_key in enumerate(auth_keys):
            url = build_apihub_url(request.endpoint, request.params, auth_key)
            try:
                body = fetcher(url, timeout)
                validate_response_body(body)
                return body
            except ApiHubResponseError as exc:
                if not exc.should_try_next_key:
                    raise

                reason = "rate limit" if exc.is_rate_limited else "auth error"
                retryable_reasons.append(reason)
                has_next_key = index < len(auth_keys) - 1
                if has_next_key:
                    retry_message = (
                        f"APIHub key #{index + 1} hit {reason}; retrying with "
                        f"key #{index + 2}."
                    )
                    if on_retry:
                        on_retry(retry_message)
                    print(
                        f"ldaps: key #{index + 1} hit {reason}; "
                        f"retrying {request.tmfc} with key #{index + 2}"
                    )
                    continue

                reason_summary = ", ".join(sorted(set(retryable_reasons)))
                retry_message = (
                    f"All {len(auth_keys)} APIHub keys failed with {reason_summary}; "
                    f"retrying from key #1 in {retry_seconds:g}s."
                )
                if on_retry:
                    on_retry(retry_message)
                print(
                    f"ldaps: all {len(auth_keys)} APIHub keys failed with "
                    f"{reason_summary}; retrying {request.tmfc} from key #1 "
                    f"in {retry_seconds:g}s"
                )
                if retry_seconds > 0:
                    time.sleep(retry_seconds)
                break

    raise RuntimeError("unreachable: auth key loop exhausted without returning or raising")


def env_first(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def print_variable_catalog() -> None:
    print("UM LDAPS pressure variables (sub=pres):")
    for code in sorted(UM_LDAPS_PRES_VARIABLES):
        print(f"  {code}: {UM_LDAPS_PRES_VARIABLES[code]}")
    print("\nUM LDAPS pressure levels:")
    print("  " + ", ".join(UM_LDAPS_PRESSURE_LEVELS))
    print("\nUM LDAPS single/surface variables (sub=unis):")
    for code in sorted(UM_LDAPS_UNIS_VARIABLES):
        print(f"  {code}: {UM_LDAPS_UNIS_VARIABLES[code]}")
    print("\nVariable sets:")
    for name in sorted(UM_LDAPS_VARIABLE_SETS):
        params = UM_LDAPS_VARIABLE_SETS[name]
        detail = ", ".join(f"{key}={value}" for key, value in params.items())
        print(f"  {name}: {detail}")


def build_config_from_args(args: argparse.Namespace) -> tuple[LdapsFetchConfig, tuple[str, ...]]:
    template_url = args.template_url or env_first(
        "KMA_APIHUB_NWP_VARS_TEMPLATE_URL",
        "KMA_LDAPS_NWP_VARS_TEMPLATE_URL",
        "KMA_LDAPS_URL",
    )
    template_endpoint = ""
    template_params: dict[str, str] = {}
    template_auth_key: str | None = None
    template_run_hour: str | None = None
    if template_url:
        (
            template_endpoint,
            template_params,
            template_auth_key,
            template_run_hour,
        ) = parse_nwp_vars_template_url(template_url)

    endpoint = (
        args.endpoint
        or env_first("KMA_APIHUB_NWP_VARS_URL", "KMA_LDAPS_NWP_VARS_URL")
        or template_endpoint
        or DEFAULT_ENDPOINT
    )

    params = {**DEFAULT_PARAMS, **template_params}
    env_overrides = {
        "nwp": env_first("KMA_LDAPS_NWP"),
        "sub": env_first("KMA_LDAPS_SUB"),
        "vars": env_first("KMA_LDAPS_VARS"),
        "pres": env_first("KMA_LDAPS_PRES"),
        "ef": env_first("KMA_LDAPS_EF"),
        "dataType": env_first("KMA_LDAPS_DATA_TYPE"),
    }
    params.update({key: value for key, value in env_overrides.items() if value})

    variable_set = args.variable_set or env_first("KMA_LDAPS_VARIABLE_SET")
    if variable_set:
        params = apply_variable_set(params, variable_set)

    cli_overrides = {
        "nwp": args.nwp,
        "sub": args.sub,
        "vars": args.vars,
        "pres": args.pres,
        "ef": args.ef,
        "dataType": args.data_type,
    }
    params.update({key: value for key, value in cli_overrides.items() if value})

    if params.get("sub") != "pres":
        params.pop("pres", None)

    if params.get("dataType", "").upper() != "TEXT":
        raise ValueError("This collector writes CSV files, so dataType must be TEXT.")
    params["dataType"] = "TEXT"
    validate_um_ldaps_params(params)

    year = args.year or env_first("KMA_LDAPS_YEAR")
    start_date = args.start_date or env_first("KMA_LDAPS_START_DATE")
    end_date = args.end_date or env_first("KMA_LDAPS_END_DATE")
    if year:
        year = validate_year(year)
        start_date = start_date or f"{year}0101"
        end_date = end_date or f"{year}1231"
    elif not start_date or not end_date:
        raise ValueError(
            "Missing collection period. Set --year/KMA_LDAPS_YEAR, or provide "
            "both --start-date and --end-date."
        )
    validate_yyyymmdd(start_date, "start_date")
    validate_yyyymmdd(end_date, "end_date")
    if year and (start_date[:4] != year or end_date[:4] != year):
        raise ValueError(
            f"start_date and end_date must be inside collection year {year}."
        )

    run_hours = normalize_run_hours(
        args.run_hours
        or env_first("KMA_LDAPS_RUN_HOURS")
        or template_run_hour
        or "12"
    )

    output_dir = args.out_dir or Path(env_first("KMA_LDAPS_OUTPUT_DIR") or DEFAULT_OUTPUT_DIR)
    range_label = year or f"{start_date}-{end_date}"
    progress_file = args.progress_file or Path(
        env_first("KMA_LDAPS_PROGRESS_FILE")
        or output_dir / f"_progress_{range_label}.json"
    )
    status_file = args.status_file or Path(
        env_first("KMA_LDAPS_STATUS_FILE")
        or output_dir / DEFAULT_STATUS_FILENAME
    )
    retry_seconds = (
        args.retry_seconds
        if args.retry_seconds is not None
        else float(env_first("KMA_LDAPS_RETRY_SECONDS", "LDAPS_RETRY_SECONDS") or "60")
    )
    if retry_seconds < 0:
        raise ValueError("retry_seconds must be >= 0.")

    config = LdapsFetchConfig(
        endpoint=endpoint,
        params=params,
        start_date=start_date,
        end_date=end_date,
        run_hours=run_hours,
        output_dir=output_dir,
        progress_file=progress_file,
        timeout=args.timeout,
        sleep_seconds=args.sleep_seconds,
        overwrite=args.overwrite,
        retry_seconds=retry_seconds,
        status_file=status_file,
    )

    auth_keys = parse_auth_keys(
        env_first("KMA_APIHUB_KEYS"),
        env_first("KMA_APIHUB_KEY"),
        env_first("KMA_APIHUB_FALLBACK_KEYS"),
        template_auth_key,
    )
    if not auth_keys:
        raise ValueError(
            "Missing KMA_APIHUB_KEYS or KMA_APIHUB_KEY in .env or environment."
        )
    return config, auth_keys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch KMA APIHub 1.1.1 NWP output data as daily TEXT/CSV files "
            "with resumable progress."
        )
    )
    parser.add_argument(
        "--year",
        help="Collection year in YYYY. Defaults to KMA_LDAPS_YEAR.",
    )
    parser.add_argument(
        "--start-date",
        help="Optional range override in YYYYMMDD; must be inside --year when set.",
    )
    parser.add_argument(
        "--end-date",
        help="Optional range override in YYYYMMDD; must be inside --year when set.",
    )
    parser.add_argument(
        "--run-hours",
        help="Comma-separated UTC run hours. Default: 12, or tmfc hour from template URL.",
    )
    parser.add_argument("--endpoint", help="Override nwp_vars_down.php endpoint URL.")
    parser.add_argument(
        "--template-url",
        help="Full APIHub sample URL. authKey is read but never written to progress.",
    )
    parser.add_argument("--nwp", help="NWP id. LDAPS UM is l015. Sample URL may use g128.")
    parser.add_argument("--sub", help="Layer type, e.g. pres or unis.")
    parser.add_argument("--vars", help="Variable name, e.g. tmpr.")
    parser.add_argument("--pres", help="Pressure level for sub=pres, e.g. 850.")
    parser.add_argument("--ef", help="Forecast lead hour, e.g. 24.")
    parser.add_argument("--data-type", help="Must be TEXT for CSV output.")
    parser.add_argument(
        "--variable-set",
        choices=sorted(UM_LDAPS_VARIABLE_SETS),
        help="Use a predefined list of needed LDAPS variables.",
    )
    parser.add_argument(
        "--list-variables",
        action="store_true",
        help="Print available UM LDAPS variables and exit without collecting data.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory. Default: data/raw/ldaps.",
    )
    parser.add_argument(
        "--progress-file",
        type=Path,
        help="Progress JSON path. Default: <out-dir>/_progress_<year>.json.",
    )
    parser.add_argument(
        "--status-file",
        type=Path,
        help="Human-readable status path. Default: <out-dir>/progress.md.",
    )
    parser.add_argument("--timeout", type=int, default=120, help="HTTP timeout in seconds.")
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=float(os.environ.get("KMA_LDAPS_SLEEP_SECONDS", "0.2")),
        help="Delay after each request. Default: 0.2.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even if a non-error CSV already exists.",
    )
    parser.add_argument(
        "--retry-seconds",
        type=float,
        default=None,
        help=(
            "Seconds to wait after any collection failure. "
            "Default: KMA_LDAPS_RETRY_SECONDS, LDAPS_RETRY_SECONDS, or 60."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.list_variables:
            print_variable_catalog()
            return 0
        config, auth_keys = build_config_from_args(args)
        run_collection_forever(config, auth_keys)
    except ApiHubResponseError as exc:
        if exc.is_rate_limited:
            parser.exit(
                api_error_exit_code(exc),
                f"All APIHub keys reached a rate limit. Progress is saved before this date: {exc}\n",
            )
        if exc.is_auth_error:
            parser.exit(
                1,
                f"All APIHub keys failed authentication/authorization. Progress was not advanced for the failed date: {exc}\n",
            )
        parser.exit(1, f"APIHub request failed. Progress was not advanced for the failed date: {exc}\n")
    except Exception as exc:
        parser.exit(2, f"{exc}\n")
    return 0
