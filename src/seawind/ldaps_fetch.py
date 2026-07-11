from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENDPOINT = (
    "https://apihub.kma.go.kr/api/typ06/cgi-bin/url/nph-um_grib_xy_txt1"
)
DEFAULT_POINT_ENDPOINT = (
    "https://apihub.kma.go.kr/api/typ06/cgi-bin/url/nph-um_grib_pt_txt1"
)
DEFAULT_OUTPUT_DIR = ROOT / "data" / "processed" / "ldaps_janghang"
DEFAULT_STATUS_FILENAME = "progress.md"
DEFAULT_USER_AGENT = "SeaWind-ldaps-fetch/0.1"
TEMPORARY_FAILURE_EXIT_CODE = 75
KST = timezone(timedelta(hours=9))

# The official Gyeongju tourism page identifies the wind farm at
# 1056-185 Bulguk-ro, Munmudaewang-myeon (Janghang-ri).  The coordinate is
# the road-address point, not a surveyed turbine centroid, so every output
# preserves both the requested coordinate and the nearest LDAPS grid point.
DEFAULT_TARGET_NAME = "gyeongju_wind_farm_janghang_ri"
DEFAULT_TARGET_ADDRESS = (
    "1056-185 Bulguk-ro, Munmudaewang-myeon, Gyeongju-si, Gyeongsangbuk-do"
)
DEFAULT_TARGET_LAT = 35.7497343
DEFAULT_TARGET_LON = 129.3648925

# UM LDAPS 1.5 km Lambert-conformal grid.  The lower-left grid centre and
# dimensions are from KMA's nwp_grib_guidance.pdf.  KMA uses the standard
# Korean LCC parameters (30/60 standard parallels, 38N/126E origin).
LDAPS_GRID_NX = 602
LDAPS_GRID_NY = 781
LDAPS_GRID_METRES = 1500.0
LDAPS_GRID_ORIGIN_LAT = 32.256875
LDAPS_GRID_ORIGIN_LON = 121.834429
LDAPS_LCC_STANDARD_PARALLEL_1 = 30.0
LDAPS_LCC_STANDARD_PARALLEL_2 = 60.0
LDAPS_LCC_LATITUDE_OF_ORIGIN = 38.0
LDAPS_LCC_CENTRAL_MERIDIAN = 126.0
EARTH_RADIUS_METRES = 6_371_008.77

DEFAULT_LEAD_HOURS = tuple(range(16, 40))
OBSERVED_PARTIAL_GRID_TEXT_BYTES = 235

DEFAULT_PARAMS = {
    "group": "UMKR",
    "nwp": "N512",
    "map": "S",
    "sm": "0",
    "disp": "A",
    "help": "1",
    "variables": (
        "u10,v10,surface_temperature,relative_humidity,surface_pressure,mslp,"
        "wind_gust,u_pressure,v_pressure,t_pressure,rh_pressure,geopotential_height"
    ),
    "pressure_levels": "925,900,875,850",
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

@dataclass(frozen=True)
class UmVariable:
    name: str
    data: str
    varn: int
    description: str
    unit: str
    levels: tuple[str, ...] = ("0",)
    code_status: str = "official_kma_um_variable_table"


# VARN = discipline * 100000 + category * 1000 + parameter.  U wind (2002)
# was also checked against APIHub 10.1.2 and 10.3.3 at the Janghang-ri point.
UM_VARIABLES: dict[str, UmVariable] = {
    "u10": UmVariable(
        "u10", "U", 2002, "U-component of wind at the model single level", "m s-1",
        code_status="live_api_center_value_audited",
    ),
    "v10": UmVariable(
        "v10", "U", 2003, "V-component of wind at the model single level", "m s-1"
    ),
    "surface_temperature": UmVariable(
        "surface_temperature", "U", 0, "Surface temperature", "K",
        code_status="official_kma_um_variable_table",
    ),
    "relative_humidity": UmVariable(
        "relative_humidity", "U", 1001, "Relative humidity", "%",
        code_status="official_kma_um_variable_table",
    ),
    "surface_pressure": UmVariable(
        "surface_pressure", "U", 3000, "Surface pressure", "Pa"
    ),
    "mslp": UmVariable("mslp", "U", 3001, "Pressure reduced to mean sea level", "Pa"),
    "wind_gust": UmVariable(
        "wind_gust", "U", 2021, "Maximum wind speed", "m s-1",
        code_status="official_kma_um_variable_table",
    ),
    "u_pressure": UmVariable(
        "u_pressure", "P", 2002, "U-component of wind on pressure levels", "m s-1",
        levels=(),
    ),
    "v_pressure": UmVariable(
        "v_pressure", "P", 2003, "V-component of wind on pressure levels", "m s-1",
        levels=(),
    ),
    "t_pressure": UmVariable(
        "t_pressure", "P", 0, "Temperature on pressure levels", "K", levels=()
    ),
    "rh_pressure": UmVariable(
        "rh_pressure", "P", 1001, "Relative humidity on pressure levels", "%",
        levels=(),
    ),
    "geopotential_height": UmVariable(
        "geopotential_height", "P", 3005, "Geopotential height", "gpm", levels=()
    ),
}

UM_LDAPS_VARIABLE_SETS = {
    "wind_surface": (
        "u10",
        "v10",
        "surface_temperature",
        "relative_humidity",
        "surface_pressure",
        "mslp",
        "wind_gust",
    ),
    "wind_pressure_profile": (
        "u_pressure",
        "v_pressure",
        "t_pressure",
        "rh_pressure",
        "geopotential_height",
    ),
    "wind_core": ("u10", "v10", "surface_pressure"),
}
UM_LDAPS_VARIABLE_SETS["wind_all"] = (
    UM_LDAPS_VARIABLE_SETS["wind_surface"]
    + UM_LDAPS_VARIABLE_SETS["wind_pressure_profile"]
)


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
    lead_hours: tuple[int, ...]
    output_dir: Path
    progress_file: Path
    timeout: int
    sleep_seconds: float
    overwrite: bool
    retry_seconds: float = 60.0
    status_file: Path | None = None
    target_name: str = DEFAULT_TARGET_NAME
    target_address: str = DEFAULT_TARGET_ADDRESS
    target_lat: float = DEFAULT_TARGET_LAT
    target_lon: float = DEFAULT_TARGET_LON
    grid_radius: int = 1
    extract_region: bool = True
    point_endpoint: str = DEFAULT_POINT_ENDPOINT
    verify_point: bool = False


@dataclass(frozen=True)
class LdapsRequest:
    date: str
    tmfc: str
    lead_hour: int
    valid_time_utc: datetime
    endpoint: str
    params: dict[str, str]
    output_path: Path
    variable_name: str = ""
    variable_description: str = ""
    variable_unit: str = ""
    variable_code_status: str = ""


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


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
    updated["variables"] = ",".join(UM_LDAPS_VARIABLE_SETS[set_name])
    return updated


def validate_um_ldaps_params(params: Mapping[str, str]) -> None:
    if params.get("group") != "UMKR":
        raise ValueError("UM LDAPS partial-grid collection requires group=UMKR.")
    if params.get("nwp") != "N512":
        raise ValueError("UM LDAPS partial-grid collection requires nwp=N512.")
    if params.get("map") != "S":
        raise ValueError("UM LDAPS partial-grid collection requires map=S.")
    if params.get("disp") != "A":
        raise ValueError("The partial-grid parser requires disp=A.")

    variables = parse_csv_values(params.get("variables"))
    if not variables:
        raise ValueError("KMA_LDAPS_VARIABLES must include at least one variable alias.")
    unknown = [variable for variable in variables if variable not in UM_VARIABLES]
    if unknown:
        allowed_names = ", ".join(sorted(UM_VARIABLES))
        raise ValueError(
            f"Unsupported UM variable alias(es): {', '.join(unknown)}. "
            f"Available: {allowed_names}"
        )

    pressure_levels = parse_csv_values(params.get("pressure_levels"))
    if any(UM_VARIABLES[name].data == "P" for name in variables):
        invalid_levels = [
            level for level in pressure_levels if level not in UM_LDAPS_PRESSURE_LEVELS
        ]
        if not pressure_levels or invalid_levels:
            invalid = ", ".join(invalid_levels) or "none supplied"
            raise ValueError(f"Unsupported pressure level(s): {invalid}.")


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
        return ("00",)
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


def normalize_lead_hours(
    value: str | Sequence[int | str] | None,
) -> tuple[int, ...]:
    if value is None:
        return DEFAULT_LEAD_HOURS
    pieces: list[str] = []
    if isinstance(value, str):
        for item in re.split(r"[, ]+", value.strip()):
            if not item:
                continue
            if re.fullmatch(r"\d+-\d+", item):
                start_text, end_text = item.split("-", 1)
                start, end = int(start_text), int(end_text)
                if start > end:
                    raise ValueError(f"lead-hour range must ascend, got {item!r}")
                pieces.extend(str(hour) for hour in range(start, end + 1))
            else:
                pieces.append(item)
    else:
        pieces = [str(item) for item in value]

    hours: list[int] = []
    for piece in pieces:
        if not re.fullmatch(r"\d+", piece):
            raise ValueError(f"lead hour must be an integer, got {piece!r}")
        hour = int(piece)
        if not 0 <= hour <= 48:
            raise ValueError(f"LDAPS lead hour must be 0-48, got {hour}")
        if hour not in hours:
            hours.append(hour)
    if not hours:
        raise ValueError("at least one lead hour is required")
    return tuple(hours)


def _lcc_constants() -> tuple[float, float, float, float]:
    lat1 = math.radians(LDAPS_LCC_STANDARD_PARALLEL_1)
    lat2 = math.radians(LDAPS_LCC_STANDARD_PARALLEL_2)
    lat0 = math.radians(LDAPS_LCC_LATITUDE_OF_ORIGIN)
    lon0 = math.radians(LDAPS_LCC_CENTRAL_MERIDIAN)
    cone = math.log(math.cos(lat1) / math.cos(lat2)) / math.log(
        math.tan(math.pi / 4 + lat2 / 2) / math.tan(math.pi / 4 + lat1 / 2)
    )
    factor = (
        math.cos(lat1) * math.tan(math.pi / 4 + lat1 / 2) ** cone / cone
    )
    rho0 = (
        EARTH_RADIUS_METRES
        * factor
        / math.tan(math.pi / 4 + lat0 / 2) ** cone
    )
    return cone, factor, rho0, lon0


def ldaps_lcc_forward(latitude: float, longitude: float) -> tuple[float, float]:
    cone, factor, rho0, lon0 = _lcc_constants()
    lat = math.radians(latitude)
    lon = math.radians(longitude)
    rho = (
        EARTH_RADIUS_METRES
        * factor
        / math.tan(math.pi / 4 + lat / 2) ** cone
    )
    theta = cone * (lon - lon0)
    return rho * math.sin(theta), rho0 - rho * math.cos(theta)


def ldaps_lcc_inverse(x: float, y: float) -> tuple[float, float]:
    cone, factor, rho0, lon0 = _lcc_constants()
    rho = math.copysign(math.hypot(x, rho0 - y), cone)
    theta = math.atan2(x, rho0 - y)
    latitude = 2 * math.atan((EARTH_RADIUS_METRES * factor / rho) ** (1 / cone))
    latitude -= math.pi / 2
    longitude = lon0 + theta / cone
    return math.degrees(latitude), math.degrees(longitude)


def haversine_km(
    latitude_a: float,
    longitude_a: float,
    latitude_b: float,
    longitude_b: float,
) -> float:
    lat_a, lat_b = math.radians(latitude_a), math.radians(latitude_b)
    delta_lat = lat_b - lat_a
    delta_lon = math.radians(longitude_b - longitude_a)
    value = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b) * math.sin(delta_lon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_METRES / 1000 * math.asin(math.sqrt(value))


def nearest_ldaps_grid(latitude: float, longitude: float) -> tuple[int, int, float, float, float]:
    origin_x, origin_y = ldaps_lcc_forward(
        LDAPS_GRID_ORIGIN_LAT, LDAPS_GRID_ORIGIN_LON
    )
    target_x, target_y = ldaps_lcc_forward(latitude, longitude)
    grid_x = round((target_x - origin_x) / LDAPS_GRID_METRES) + 1
    grid_y = round((target_y - origin_y) / LDAPS_GRID_METRES) + 1
    if not 1 <= grid_x <= LDAPS_GRID_NX or not 1 <= grid_y <= LDAPS_GRID_NY:
        raise ValueError(
            f"target coordinate ({latitude}, {longitude}) lies outside the "
            f"{LDAPS_GRID_NX}x{LDAPS_GRID_NY} grid"
        )
    grid_lat, grid_lon = ldaps_lcc_inverse(
        origin_x + (grid_x - 1) * LDAPS_GRID_METRES,
        origin_y + (grid_y - 1) * LDAPS_GRID_METRES,
    )
    distance = haversine_km(latitude, longitude, grid_lat, grid_lon)
    return grid_x, grid_y, grid_lat, grid_lon, distance


def ldaps_grid_coordinate(grid_x: int, grid_y: int) -> tuple[float, float]:
    if not 1 <= grid_x <= LDAPS_GRID_NX or not 1 <= grid_y <= LDAPS_GRID_NY:
        raise ValueError(f"LDAPS grid coordinate out of bounds: ({grid_x}, {grid_y})")
    origin_x, origin_y = ldaps_lcc_forward(
        LDAPS_GRID_ORIGIN_LAT, LDAPS_GRID_ORIGIN_LON
    )
    return ldaps_lcc_inverse(
        origin_x + (grid_x - 1) * LDAPS_GRID_METRES,
        origin_y + (grid_y - 1) * LDAPS_GRID_METRES,
    )


def build_daily_requests(config: LdapsFetchConfig, day: str) -> list[LdapsRequest]:
    """Build cutoff-safe requests for one KST operational day.

    The operational day runs from ``day 01:00`` through the following 00:00
    KST.  The previous-day 00 UTC issue is 09:00 KST, five hours before the
    14:00 KST cutoff.  Leads 16-39 map exactly to those 24 target hours.
    """
    validate_yyyymmdd(day)
    validate_um_ldaps_params(config.params)
    if config.run_hours != ("00",):
        raise ValueError(
            "cutoff-safe operational-day collection requires run_hours=('00',)"
        )
    variables = parse_csv_values(config.params.get("variables"))
    pressure_levels = parse_csv_values(config.params.get("pressure_levels"))
    center_x, center_y, _, _, _ = nearest_ldaps_grid(
        config.target_lat, config.target_lon
    )
    x_min = max(1, center_x - config.grid_radius)
    y_min = max(1, center_y - config.grid_radius)
    x_max = min(LDAPS_GRID_NX, center_x + config.grid_radius)
    y_max = min(LDAPS_GRID_NY, center_y + config.grid_radius)
    grid_bounds = f"{x_min},{y_min},{x_max},{y_max}"
    operational_day = parse_date(day)
    issue_day = operational_day - timedelta(days=1)
    requests: list[LdapsRequest] = []
    for run_hour in config.run_hours:
        tmfc = f"{format_date(issue_day)}{run_hour}"
        issue_utc = datetime.strptime(tmfc, "%Y%m%d%H").replace(tzinfo=timezone.utc)
        for lead_hour in config.lead_hours:
            valid_time_utc = issue_utc + timedelta(hours=lead_hour)
            valid_time_kst = valid_time_utc.astimezone(KST)
            valid_operational_day = (
                valid_time_kst.date()
                if valid_time_kst.hour != 0
                else valid_time_kst.date() - timedelta(days=1)
            )
            if valid_operational_day != operational_day:
                raise ValueError(
                    f"lead {lead_hour} from {tmfc} maps to {valid_time_kst.isoformat()}, "
                    f"outside operational day {day}"
                )
            for variable_name in variables:
                variable = UM_VARIABLES[variable_name]
                levels = pressure_levels if variable.data == "P" else variable.levels
                for level in levels:
                    params = {
                        "group": config.params["group"],
                        "nwp": config.params["nwp"],
                        "data": variable.data,
                        "varn": str(variable.varn),
                        "level": level,
                        "map": "S",
                        "sub": grid_bounds,
                        "sm": config.params.get("sm", "0"),
                        "tmfc": tmfc,
                        "hf": str(lead_hour),
                        "disp": "A",
                        "help": config.params.get("help", "0"),
                    }
                    output_path = build_output_path(
                        config.output_dir,
                        params,
                        day,
                        tmfc,
                        valid_time_kst,
                        variable_name=variable.name,
                    )
                    requests.append(
                        LdapsRequest(
                            date=day,
                            tmfc=tmfc,
                            lead_hour=lead_hour,
                            valid_time_utc=valid_time_utc,
                            endpoint=config.endpoint,
                            params=params,
                            output_path=output_path,
                            variable_name=variable.name,
                            variable_description=variable.description,
                            variable_unit=variable.unit,
                            variable_code_status=variable.code_status,
                        )
                    )
    return requests


def build_output_path(
    output_dir: Path,
    params: Mapping[str, str],
    day: str,
    tmfc: str,
    valid_time_kst: datetime | None = None,
    variable_name: str = "",
) -> Path:
    group = sanitize_filename_part(params.get("group", "group")).lower()
    nwp = sanitize_filename_part(params.get("nwp", "nwp"))
    data = sanitize_filename_part(params.get("data", "data")).lower()
    variable_part = sanitize_filename_part(variable_name or params.get("varn", "varn"))
    level = sanitize_filename_part(params.get("level", "0"))
    hf = int(params.get("hf", "0"))
    valid_part = (
        f"_v{valid_time_kst.strftime('%Y%m%d%H')}kst" if valid_time_kst else ""
    )
    filename = (
        f"ldaps_{group}_{nwp}_{data}_{variable_part}_l{level}_i{tmfc}_f{hf:03d}"
        f"{valid_part}.csv"
    )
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

    if "해당 변수 설정값이 없음" in stripped:
        raise ApiHubResponseError(preview)


def parse_ldaps_text_grid(body: bytes) -> tuple[int, int, list[float]]:
    """Parse APIHub 10.1.2 ASCII output for one partial grid.

    The first non-comment dimension line contains ``nx ny``.  Each following
    ``#j =`` marker is followed by one row of X-ordered values.
    """
    validate_response_body(body)
    text = decode_body(body)
    lines = text.splitlines()
    dimensions: tuple[int, int] | None = None
    numeric_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if dimensions is None:
            match = re.fullmatch(r"(\d+)\s+(\d+)", stripped)
            if match:
                dimensions = (int(match.group(1)), int(match.group(2)))
            continue
        numeric_lines.append(stripped)
    if dimensions is None:
        raise ApiHubResponseError("UM partial-grid response is missing the nx/ny line")
    nx, ny = dimensions
    tokens = " ".join(numeric_lines).split()
    expected = nx * ny
    if len(tokens) != expected:
        raise ApiHubResponseError(
            f"UM partial-grid response contains {len(tokens)} values; expected {expected}"
        )
    try:
        values = [float(token) for token in tokens]
    except ValueError as exc:
        raise ApiHubResponseError(f"UM partial grid contains a non-numeric value: {exc}")
    if any(not math.isfinite(value) for value in values):
        raise ApiHubResponseError("UM partial grid contains a non-finite value")
    return nx, ny, values


def parse_um_point_response(body: bytes) -> list[dict[str, str | float]]:
    validate_response_body(body)
    rows: list[dict[str, str | float]] = []
    pattern = re.compile(
        r"^(\d{10})\s+(\d{10})\s+(\d+)\s+(-?\d+(?:\.\d+)?)\s+"
        r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$"
    )
    for line in decode_body(body).splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        value = float(match.group(5))
        if not math.isfinite(value):
            raise ApiHubResponseError("UM point response contains a non-finite value")
        rows.append(
            {
                "tmfc": match.group(1),
                "tmef": match.group(2),
                "varn": match.group(3),
                "level": match.group(4),
                "value": value,
            }
        )
    if not rows:
        raise ApiHubResponseError("UM point response contains no data rows")
    return rows


def partial_grid_bounds(request: LdapsRequest) -> tuple[int, int, int, int]:
    try:
        x_min, y_min, x_max, y_max = (
            int(value) for value in request.params["sub"].split(",")
        )
    except (KeyError, ValueError) as exc:
        raise ValueError(f"invalid partial-grid sub parameter: {request.params.get('sub')}") from exc
    if not (1 <= x_min <= x_max <= LDAPS_GRID_NX):
        raise ValueError(f"invalid X grid bounds: {x_min},{x_max}")
    if not (1 <= y_min <= y_max <= LDAPS_GRID_NY):
        raise ValueError(f"invalid Y grid bounds: {y_min},{y_max}")
    return x_min, y_min, x_max, y_max


def build_point_request(config: LdapsFetchConfig, request: LdapsRequest) -> LdapsRequest:
    excluded = {"map", "sub", "sm"}
    if request.params.get("data") == "U":
        excluded.add("level")
    params = {
        key: value
        for key, value in request.params.items()
        if key not in excluded
    }
    params.update(
        {
            "lon": f"{config.target_lon:.7f}",
            "lat": f"{config.target_lat:.7f}",
            "help": "1",
        }
    )
    return LdapsRequest(
        date=request.date,
        tmfc=request.tmfc,
        lead_hour=request.lead_hour,
        valid_time_utc=request.valid_time_utc,
        endpoint=config.point_endpoint,
        params=params,
        output_path=request.output_path,
        variable_name=request.variable_name,
        variable_description=request.variable_description,
        variable_unit=request.variable_unit,
        variable_code_status=request.variable_code_status,
    )


def verify_partial_grid_center(
    config: LdapsFetchConfig,
    request: LdapsRequest,
    partial_body: bytes,
    point_body: bytes,
    *,
    absolute_tolerance: float = 1e-5,
) -> None:
    x_min, y_min, x_max, y_max = partial_grid_bounds(request)
    nx, ny, values = parse_ldaps_text_grid(partial_body)
    if (nx, ny) != (x_max - x_min + 1, y_max - y_min + 1):
        raise ApiHubResponseError("partial-grid dimensions do not match requested sub bounds")
    center_x, center_y, _, _, _ = nearest_ldaps_grid(config.target_lat, config.target_lon)
    center_value = values[(center_y - y_min) * nx + (center_x - x_min)]
    matches = [
        row
        for row in parse_um_point_response(point_body)
        if row["tmfc"] == request.tmfc
        and row["tmef"] == request.valid_time_utc.strftime("%Y%m%d%H")
        and row["varn"] == request.params["varn"]
    ]
    if len(matches) != 1:
        raise ApiHubResponseError(
            f"point verification expected one matching row, found {len(matches)}"
        )
    point_value = float(matches[0]["value"])
    if not math.isclose(center_value, point_value, rel_tol=1e-7, abs_tol=absolute_tolerance):
        raise ApiHubResponseError(
            f"partial-grid center {center_value} != point API value {point_value}"
        )


def build_region_csv(config: LdapsFetchConfig, request: LdapsRequest, body: bytes) -> bytes:
    x_min, y_min, x_max, y_max = partial_grid_bounds(request)
    nx, ny, values = parse_ldaps_text_grid(body)
    expected_dimensions = (x_max - x_min + 1, y_max - y_min + 1)
    if (nx, ny) != expected_dimensions:
        raise ApiHubResponseError(
            f"partial-grid dimensions {nx}x{ny} do not match requested "
            f"{expected_dimensions[0]}x{expected_dimensions[1]}"
        )
    center_x, center_y, center_lat, center_lon, center_distance = nearest_ldaps_grid(
        config.target_lat, config.target_lon
    )
    issue_utc = datetime.strptime(request.tmfc, "%Y%m%d%H").replace(
        tzinfo=timezone.utc
    )
    issue_kst = issue_utc.astimezone(KST)
    valid_kst = request.valid_time_utc.astimezone(KST)
    retrieved_at_utc = datetime.now(timezone.utc)
    raw_response_sha256 = hashlib.sha256(body).hexdigest()
    operational_day = parse_date(request.date)
    cutoff_kst = datetime.combine(
        operational_day - timedelta(days=1),
        datetime.min.time(),
        tzinfo=KST,
    ).replace(hour=14)
    requested_level = request.params.get("level", "")
    output = io.StringIO(newline="")
    fieldnames = [
        "source",
        "source_endpoint",
        "retrieved_at_utc",
        "raw_response_sha256",
        "model_group",
        "model",
        "data_type",
        "varn",
        "variable",
        "variable_description",
        "variable_unit",
        "variable_code_status",
        "requested_level",
        "pressure_hpa",
        "operational_date",
        "issue_utc",
        "issue_kst",
        "valid_utc",
        "forecast_kst_dtm",
        "cutoff_kst",
        "issue_before_cutoff",
        "availability_status",
        "target_name",
        "target_address",
        "target_latitude",
        "target_longitude",
        "target_coordinate_status",
        "spatial_mapping_status",
        "nearest_grid_x",
        "nearest_grid_y",
        "nearest_grid_latitude",
        "nearest_grid_longitude",
        "nearest_grid_distance_km",
        "grid_x",
        "grid_y",
        "grid_latitude",
        "grid_longitude",
        "distance_from_target_km",
        "value",
        "is_missing_sentinel",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for grid_y in range(y_min, y_max + 1):
        for grid_x in range(x_min, x_max + 1):
            grid_lat, grid_lon = ldaps_grid_coordinate(grid_x, grid_y)
            value = values[(grid_y - y_min) * nx + (grid_x - x_min)]
            writer.writerow(
                {
                    "source": "KMA_APIHub_UM_LDAPS",
                    "source_endpoint": request.endpoint,
                    "retrieved_at_utc": retrieved_at_utc.isoformat(),
                    "raw_response_sha256": raw_response_sha256,
                    "model_group": request.params.get("group", ""),
                    "model": request.params.get("nwp", ""),
                    "data_type": request.params.get("data", ""),
                    "varn": request.params.get("varn", ""),
                    "variable": request.variable_name,
                    "variable_description": request.variable_description,
                    "variable_unit": request.variable_unit,
                    "variable_code_status": request.variable_code_status,
                    "requested_level": requested_level,
                    "pressure_hpa": requested_level if request.params.get("data") == "P" else "",
                    "operational_date": request.date,
                    "issue_utc": issue_utc.isoformat(),
                    "issue_kst": issue_kst.isoformat(),
                    "valid_utc": request.valid_time_utc.isoformat(),
                    "forecast_kst_dtm": valid_kst.isoformat(),
                    "cutoff_kst": cutoff_kst.isoformat(),
                    "issue_before_cutoff": str(issue_kst < cutoff_kst).lower(),
                    # APIHub does not expose immutable historical publication time.
                    "availability_status": "issue_safe_publication_not_audited",
                    "target_name": config.target_name,
                    "target_address": config.target_address,
                    "target_latitude": f"{config.target_lat:.7f}",
                    "target_longitude": f"{config.target_lon:.7f}",
                    "target_coordinate_status": "official_address_geocode_not_turbine_survey",
                    "spatial_mapping_status": (
                        "point_api_center_value_audited"
                        if config.verify_point
                        else "inferred_kma_lcc_not_point_api_audited"
                    ),
                    "nearest_grid_x": center_x,
                    "nearest_grid_y": center_y,
                    "nearest_grid_latitude": f"{center_lat:.7f}",
                    "nearest_grid_longitude": f"{center_lon:.7f}",
                    "nearest_grid_distance_km": f"{center_distance:.3f}",
                    "grid_x": grid_x,
                    "grid_y": grid_y,
                    "grid_latitude": f"{grid_lat:.7f}",
                    "grid_longitude": f"{grid_lon:.7f}",
                    "distance_from_target_km": f"{haversine_km(config.target_lat, config.target_lon, grid_lat, grid_lon):.3f}",
                    "value": f"{value:.10g}",
                    "is_missing_sentinel": str(value <= -9990).lower(),
                }
            )
    return output.getvalue().encode("utf-8")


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


@contextmanager
def ipv4_only_resolution():
    """Prefer IPv4 for APIHub, whose IPv6 path is intermittently unreachable."""
    original_getaddrinfo = socket.getaddrinfo

    def getaddrinfo_ipv4(
        host: str,
        port: int | str | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ):
        return original_getaddrinfo(
            host, port, socket.AF_INET, type, proto, flags
        )

    socket.getaddrinfo = getaddrinfo_ipv4
    try:
        yield
    finally:
        socket.getaddrinfo = original_getaddrinfo


def fetch_url_bytes(url: str, timeout: int) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    try:
        with ipv4_only_resolution():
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
    body = path.read_bytes()
    if body.startswith(b"source,source_endpoint,retrieved_at_utc,raw_response_sha256,"):
        try:
            text = body.decode("utf-8")
            rows = list(csv.DictReader(io.StringIO(text)))
        except (UnicodeDecodeError, csv.Error):
            return False
        return bool(rows) and all(row.get("forecast_kst_dtm") for row in rows)
    try:
        first_line = body.splitlines()[0] if body.splitlines() else b""
        if first_line.endswith(b".gb2"):
            parse_ldaps_text_grid(body)
        else:
            validate_response_body(body)
    except ApiHubResponseError:
        return False
    return True


def request_fingerprint(config: LdapsFetchConfig) -> str:
    payload = {
        "endpoint": config.endpoint,
        "point_endpoint": config.point_endpoint,
        "verify_point": config.verify_point,
        "params": sorted(config.params.items()),
        "start_date": config.start_date,
        "end_date": config.end_date,
        "run_hours": list(config.run_hours),
        "lead_hours": list(config.lead_hours),
        "target": {
            "name": config.target_name,
            "latitude": config.target_lat,
            "longitude": config.target_lon,
            "grid_radius": config.grid_radius,
        },
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def collection_request_count(config: LdapsFetchConfig) -> int:
    days = len(iter_dates(config.start_date, config.end_date))
    pressure_levels = len(parse_csv_values(config.params.get("pressure_levels")))
    requests_per_lead = sum(
        pressure_levels if UM_VARIABLES[name].data == "P" else len(UM_VARIABLES[name].levels)
        for name in parse_csv_values(config.params.get("variables"))
    )
    return days * len(config.run_hours) * len(config.lead_hours) * requests_per_lead


def print_collection_summary(config: LdapsFetchConfig) -> None:
    grid_x, grid_y, grid_lat, grid_lon, distance = nearest_ldaps_grid(
        config.target_lat, config.target_lon
    )
    requests = collection_request_count(config)
    response_mb = requests * OBSERVED_PARTIAL_GRID_TEXT_BYTES / 1_000_000
    print("LDAPS collection plan:")
    print(f"  Operational days: {config.start_date} through {config.end_date}")
    print(f"  Issue/leads: D-1 00 UTC / {config.lead_hours[0]}-{config.lead_hours[-1]}h")
    print(
        f"  Target: {config.target_name} ({config.target_lat:.7f}, "
        f"{config.target_lon:.7f})"
    )
    print(
        f"  Nearest grid: X={grid_x}, Y={grid_y} "
        f"({grid_lat:.7f}, {grid_lon:.7f}), {distance:.3f} km"
    )
    print(f"  Stored window: {config.grid_radius * 2 + 1}x{config.grid_radius * 2 + 1}")
    print(f"  API requests: {requests:,}")
    print(f"  Estimated partial-grid payload: {response_mb:,.1f} MB")
    print(
        "  Point API variable/level checks: "
        f"{'enabled' if config.verify_point else 'disabled'}"
    )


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
        "dataset": "kma_apihub_um_partial_grid_10_1_2",
        "request_fingerprint": request_fingerprint(config),
        "range": {
            "start_date": config.start_date,
            "end_date": config.end_date,
        },
        "request": {
            "endpoint": config.endpoint,
            "params": dict(sorted(config.params.items())),
            "run_hours": list(config.run_hours),
            "lead_hours": list(config.lead_hours),
            "target_name": config.target_name,
            "target_address": config.target_address,
            "target_latitude": config.target_lat,
            "target_longitude": config.target_lon,
            "grid_radius": config.grid_radius,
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
    grid_x, grid_y, grid_lat, grid_lon, grid_distance = nearest_ldaps_grid(
        config.target_lat, config.target_lon
    )

    lines = [
        "# LDAPS collection progress",
        "",
        f"- Status: `{markdown_text(status)}`",
        f"- Collection year: `{collection_year_label(config)}`",
        f"- Range: `{config.start_date}` - `{config.end_date}`",
        f"- Operational run: `D-1 00 UTC`, leads: `{config.lead_hours[0]}-{config.lead_hours[-1]}`",
        f"- Target: `{config.target_name}` / `{config.target_lat:.7f}, {config.target_lon:.7f}`",
        f"- Nearest LDAPS grid: `X={grid_x}, Y={grid_y}` / "
        f"`{grid_lat:.7f}, {grid_lon:.7f}` ({grid_distance:.3f} km)",
        f"- Stored grid window: `{config.grid_radius * 2 + 1} x {config.grid_radius * 2 + 1}`",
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
        variable = current_request.variable_name or current_request.params.get("varn", "unknown")
        request_position = (
            f"{current_file_index} / {total_day_files}"
            if current_file_index and total_day_files
            else "unknown"
        )
        lines.extend(
            [
                f"- Current request: `{current_request.tmfc}` / `{markdown_text(variable)}` "
                f"({request_position})",
                f"- Current lead/valid time: `+{current_request.lead_hour:02d}h` / "
                f"`{current_request.valid_time_utc.astimezone(KST).isoformat()}`",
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
    verified_point_signatures: set[tuple[str, str, str]] = set()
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
                point_signature = (
                    request.params.get("data", ""),
                    request.params.get("varn", ""),
                    request.params.get("level", ""),
                )
                if config.verify_point and point_signature not in verified_point_signatures:
                    point_request = build_point_request(config, request)
                    update_retry_status(
                        "Verifying this variable/level center with APIHub 10.3.3."
                    )
                    point_body = fetch_with_auth_keys(
                        point_request,
                        auth_keys,
                        fetcher,
                        config.timeout,
                        config.retry_seconds,
                        on_retry=update_retry_status,
                    )
                    verify_partial_grid_center(config, request, body, point_body)
                    verified_point_signatures.add(point_signature)
                stored_body = (
                    build_region_csv(config, request, body)
                    if config.extract_region
                    else body
                )
                write_bytes_atomic(request.output_path, stored_body)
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
        except ApiHubResponseError as exc:
            if not exc.should_try_next_key:
                raise
            raise RuntimeError(
                "authentication/rate-limit key rotation unexpectedly escaped "
                "fetch_with_auth_keys"
            ) from exc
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
    print("UM LDAPS APIHub 10.x variable aliases:")
    for name, variable in sorted(UM_VARIABLES.items()):
        levels = "configured pressure levels" if variable.data == "P" else ",".join(variable.levels)
        print(
            f"  {name}: data={variable.data}, varn={variable.varn}, "
            f"level={levels}, unit={variable.unit}, status={variable.code_status}"
        )
    print("\nSupported pressure levels:")
    print("  " + ", ".join(UM_LDAPS_PRESSURE_LEVELS))
    print("\nVariable sets:")
    for name in sorted(UM_LDAPS_VARIABLE_SETS):
        print(f"  {name}: {','.join(UM_LDAPS_VARIABLE_SETS[name])}")


def build_config_from_args(args: argparse.Namespace) -> tuple[LdapsFetchConfig, tuple[str, ...]]:
    endpoint = (
        args.endpoint
        or env_first("KMA_APIHUB_UM_PARTIAL_GRID_URL", "KMA_LDAPS_PARTIAL_GRID_URL")
        or DEFAULT_ENDPOINT
    )
    point_endpoint = (
        args.point_endpoint
        or env_first("KMA_APIHUB_UM_POINT_URL", "KMA_LDAPS_POINT_URL")
        or DEFAULT_POINT_ENDPOINT
    )

    params = dict(DEFAULT_PARAMS)
    env_overrides = {
        "group": env_first("KMA_LDAPS_GROUP"),
        "nwp": env_first("KMA_LDAPS_NWP"),
        "variables": env_first("KMA_LDAPS_VARIABLES"),
        "pressure_levels": env_first("KMA_LDAPS_PRESSURE_LEVELS", "KMA_LDAPS_PRES"),
        "sm": env_first("KMA_LDAPS_SMOOTHING"),
    }
    params.update({key: value for key, value in env_overrides.items() if value})

    variable_set = args.variable_set or env_first("KMA_LDAPS_VARIABLE_SET")
    if variable_set:
        params = apply_variable_set(params, variable_set)

    cli_overrides = {
        "group": args.group,
        "nwp": args.nwp,
        "variables": args.variables,
        "pressure_levels": args.pressure_levels,
    }
    params.update({key: value for key, value in cli_overrides.items() if value})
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
        or "00"
    )
    lead_hours_value = (
        args.lead_hours
        or env_first("KMA_LDAPS_LEAD_HOURS")
    )
    lead_hours = normalize_lead_hours(lead_hours_value or None)

    target_name = args.target_name or env_first("KMA_LDAPS_TARGET_NAME") or DEFAULT_TARGET_NAME
    target_address = (
        args.target_address
        or env_first("KMA_LDAPS_TARGET_ADDRESS")
        or DEFAULT_TARGET_ADDRESS
    )
    target_lat = (
        args.target_lat
        if args.target_lat is not None
        else float(env_first("KMA_LDAPS_TARGET_LAT") or DEFAULT_TARGET_LAT)
    )
    target_lon = (
        args.target_lon
        if args.target_lon is not None
        else float(env_first("KMA_LDAPS_TARGET_LON") or DEFAULT_TARGET_LON)
    )
    grid_radius = (
        args.grid_radius
        if args.grid_radius is not None
        else int(env_first("KMA_LDAPS_GRID_RADIUS") or "1")
    )
    if not 0 <= grid_radius <= 10:
        raise ValueError("grid_radius must be between 0 and 10")
    nearest_ldaps_grid(target_lat, target_lon)

    output_dir = args.out_dir or Path(env_first("KMA_LDAPS_OUTPUT_DIR") or DEFAULT_OUTPUT_DIR)
    range_label = year or f"{start_date}-{end_date}"
    selected_variables = parse_csv_values(params.get("variables"))
    inferred_set = next(
        (
            name
            for name, aliases in UM_LDAPS_VARIABLE_SETS.items()
            if tuple(selected_variables) == tuple(aliases)
        ),
        "",
    )
    profile_label = sanitize_filename_part(
        variable_set or inferred_set or params.get("variables", "variables")
    )
    progress_file = args.progress_file or Path(
        env_first("KMA_LDAPS_PROGRESS_FILE")
        or output_dir / f"_progress_{range_label}_{profile_label}.json"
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
        lead_hours=lead_hours,
        output_dir=output_dir,
        progress_file=progress_file,
        timeout=args.timeout,
        sleep_seconds=args.sleep_seconds,
        overwrite=args.overwrite,
        retry_seconds=retry_seconds,
        status_file=status_file,
        target_name=target_name,
        target_address=target_address,
        target_lat=target_lat,
        target_lon=target_lon,
        grid_radius=grid_radius,
        extract_region=True,
        point_endpoint=point_endpoint,
        verify_point=not args.skip_point_verification,
    )

    auth_keys = parse_auth_keys(
        env_first("KMA_APIHUB_KEYS"),
        env_first("KMA_APIHUB_KEY"),
        env_first("KMA_APIHUB_FALLBACK_KEYS"),
    )
    if not auth_keys and not args.describe:
        raise ValueError(
            "Missing KMA_APIHUB_KEYS or KMA_APIHUB_KEY in .env or environment."
        )
    return config, auth_keys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch KMA APIHub UM 10.1.2 partial-grid data around Janghang-ri "
            "with resumable, cutoff-safe progress."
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
        help="UTC issue hour. Cutoff-safe operational collection requires 00 (default).",
    )
    parser.add_argument(
        "--lead-hours",
        help="Forecast leads, e.g. 16-39 or 16,17,18. Default: 16-39.",
    )
    parser.add_argument("--endpoint", help="Override APIHub 10.1.2 partial-grid URL.")
    parser.add_argument("--point-endpoint", help="Override APIHub 10.3.3 point URL.")
    parser.add_argument("--group", help="UM model group; must be UMKR.")
    parser.add_argument("--nwp", help="UM model base; must be N512.")
    parser.add_argument(
        "--variables",
        help="Comma-separated aliases from --list-variables, e.g. u10,v10.",
    )
    parser.add_argument(
        "--pressure-levels",
        help="Comma-separated hPa levels used by pressure-variable aliases.",
    )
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
        "--describe",
        action="store_true",
        help="Print target grid, request count, and transfer estimate without downloading.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory. Default: data/processed/ldaps_janghang.",
    )
    parser.add_argument("--target-name", help="Stable location identifier stored in outputs.")
    parser.add_argument("--target-address", help="Human-readable target address.")
    parser.add_argument("--target-lat", type=float, help="Target latitude (WGS84).")
    parser.add_argument("--target-lon", type=float, help="Target longitude (WGS84).")
    parser.add_argument(
        "--grid-radius",
        type=int,
        help="LDAPS cells around the nearest cell. Default 1 stores a 3x3 window.",
    )
    parser.add_argument(
        "--skip-point-verification",
        action="store_true",
        help="Skip the initial APIHub 10.3.3 center-value cross-check.",
    )
    parser.add_argument(
        "--progress-file",
        type=Path,
        help="Progress JSON path. Default: <out-dir>/_progress_<year>_<profile>.json.",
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
        print_collection_summary(config)
        if args.describe:
            return 0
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
