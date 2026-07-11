from __future__ import annotations

import csv
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from seawind.ldaps_fetch import (
    ApiHubResponseError,
    KST,
    LdapsFetchConfig,
    TEMPORARY_FAILURE_EXIT_CODE,
    UM_LDAPS_VARIABLE_SETS,
    UM_VARIABLES,
    apply_variable_set,
    api_error_exit_code,
    build_apihub_url,
    build_config_from_args,
    build_daily_requests,
    build_parser,
    build_point_request,
    existing_file_is_complete,
    load_progress,
    nearest_ldaps_grid,
    next_pending_date,
    normalize_lead_hours,
    parse_ldaps_text_grid,
    parse_um_point_response,
    parse_auth_keys,
    request_fingerprint,
    run_collection,
    run_collection_forever,
    save_progress,
    validate_response_body,
    verify_partial_grid_center,
)


PARTIAL_3X3 = b"""# processing

       3        3
#j = 1
 1.12212e+00  3.20855e+00  4.71099e+00
#j = 2
 1.47418e+00  3.20074e+00  4.72515e+00
#j = 3
 1.46539e+00  3.07964e+00  4.48736e+00
# done
"""

POINT_U10 = b"""#START7777
#     TMFC       TMEF     VARN    LEVEL        VALUS
2021010100 2021010116     2002       10  3.20074e+00
#7777END
"""


class LdapsFetchTests(unittest.TestCase):
    def make_config(self, root: Path) -> LdapsFetchConfig:
        return LdapsFetchConfig(
            endpoint="https://apihub.kma.go.kr/api/typ06/cgi-bin/url/nph-um_grib_xy_txt1",
            params={
                "group": "UMKR",
                "nwp": "N512",
                "map": "S",
                "sm": "0",
                "disp": "A",
                "help": "0",
                "variables": "u10",
                "pressure_levels": "925,900,875,850",
            },
            start_date="20230101",
            end_date="20231231",
            run_hours=("00",),
            lead_hours=(24,),
            output_dir=root / "ldaps",
            progress_file=root / "ldaps" / "_progress.json",
            timeout=120,
            sleep_seconds=0.0,
            overwrite=False,
            retry_seconds=0.0,
            extract_region=True,
            verify_point=False,
        )

    def test_build_daily_requests_sets_tmfc_and_stable_csv_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            request = build_daily_requests(config, "20230101")[0]

        self.assertEqual("20230101", request.date)
        self.assertEqual("2022123100", request.tmfc)
        self.assertEqual("2022123100", request.params["tmfc"])
        self.assertEqual("UMKR", request.params["group"])
        self.assertEqual("N512", request.params["nwp"])
        self.assertEqual("2002", request.params["varn"])
        self.assertEqual("457,252,459,254", request.params["sub"])
        self.assertEqual("24", request.params["hf"])
        self.assertEqual(
            "2023/01/ldaps_umkr_N512_u_u10_l0_i2022123100_f024_v2023010109kst.csv",
            request.output_path.as_posix().split("/ldaps/", 1)[1],
        )

    def test_build_daily_requests_creates_one_csv_per_requested_variable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            config = LdapsFetchConfig(
                endpoint=config.endpoint,
                params={**config.params, "variables": "u10,v10,surface_temperature"},
                start_date=config.start_date,
                end_date=config.end_date,
                run_hours=config.run_hours,
                lead_hours=config.lead_hours,
                output_dir=config.output_dir,
                progress_file=config.progress_file,
                timeout=config.timeout,
                sleep_seconds=config.sleep_seconds,
                overwrite=config.overwrite,
                retry_seconds=config.retry_seconds,
            )

            requests = build_daily_requests(config, "20230101")

        self.assertEqual(
            ["u10", "v10", "surface_temperature"],
            [req.variable_name for req in requests],
        )
        self.assertEqual(["2002", "2003", "0"], [req.params["varn"] for req in requests])
        self.assertEqual(
            [
                "ldaps_umkr_N512_u_u10_l0_i2022123100_f024_v2023010109kst.csv",
                "ldaps_umkr_N512_u_v10_l0_i2022123100_f024_v2023010109kst.csv",
                "ldaps_umkr_N512_u_surface_temperature_l0_i2022123100_f024_v2023010109kst.csv",
            ],
            [req.output_path.name for req in requests],
        )

    def test_wind_surface_variable_set_selects_grib_aliases(self) -> None:
        params = apply_variable_set({"group": "UMKR", "nwp": "N512"}, "wind_surface")

        self.assertEqual(
            "u10,v10,surface_temperature,relative_humidity,surface_pressure,mslp,wind_gust",
            params["variables"],
        )
        self.assertIn("wind_surface", UM_LDAPS_VARIABLE_SETS)
        self.assertEqual(2021, UM_VARIABLES["wind_gust"].varn)

    def test_wind_all_combines_surface_and_pressure_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            params = apply_variable_set(config.params, "wind_all")
            config = LdapsFetchConfig(**{**config.__dict__, "params": params})
            requests = build_daily_requests(config, "20230101")

        self.assertEqual(27, len(requests))
        self.assertEqual(7, sum(request.params["data"] == "U" for request in requests))
        self.assertEqual(20, sum(request.params["data"] == "P" for request in requests))
        self.assertEqual(
            {"925", "900", "875", "850"},
            {request.params["level"] for request in requests if request.params["data"] == "P"},
        )

    def test_lead_hour_range_covers_operational_day(self) -> None:
        self.assertEqual(tuple(range(16, 40)), normalize_lead_hours("16-39"))

        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            config = LdapsFetchConfig(
                endpoint=config.endpoint,
                params={**config.params, "variables": "u10"},
                start_date=config.start_date,
                end_date=config.end_date,
                run_hours=("00",),
                lead_hours=tuple(range(16, 40)),
                output_dir=config.output_dir,
                progress_file=config.progress_file,
                timeout=config.timeout,
                sleep_seconds=config.sleep_seconds,
                overwrite=config.overwrite,
                retry_seconds=config.retry_seconds,
            )
            requests = build_daily_requests(config, "20230101")

        self.assertEqual(24, len(requests))
        self.assertEqual("2022123100", requests[0].tmfc)
        self.assertEqual(
            "2023-01-01T01:00:00+09:00",
            requests[0].valid_time_utc.astimezone(KST).isoformat(),
        )
        self.assertEqual(
            "2023-01-02T00:00:00+09:00",
            requests[-1].valid_time_utc.astimezone(KST).isoformat(),
        )

    def test_janghang_target_maps_to_nearby_ldaps_grid(self) -> None:
        grid_x, grid_y, grid_lat, grid_lon, distance = nearest_ldaps_grid(
            35.7497343, 129.3648925
        )

        self.assertEqual((458, 253), (grid_x, grid_y))
        self.assertAlmostEqual(35.74321, grid_lat, places=4)
        self.assertAlmostEqual(129.36641, grid_lon, places=4)
        self.assertLess(distance, 1.0)

    def test_grid_parser_rejects_missing_variable_and_header_only_responses(self) -> None:
        with self.assertRaises(ApiHubResponseError):
            parse_ldaps_text_grid("# 해당 변수 설정값이 없음 : 50un\n".encode("cp949"))
        with self.assertRaisesRegex(ApiHubResponseError, "nx/ny"):
            parse_ldaps_text_grid(b"l015_v070_erlo_unis_h016.2021010100.gb2\n")

    def test_grid_parser_checks_dimensions_and_numeric_count(self) -> None:
        body = b"# processing\n 3 2\n#j = 1\n1 2 3\n#j = 2\n4 5 6\n"
        nx, ny, values = parse_ldaps_text_grid(body)

        self.assertEqual((3, 2), (nx, ny))
        self.assertEqual([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], values)

    def test_point_parser_and_center_verification_match_live_fixture(self) -> None:
        rows = parse_um_point_response(POINT_U10)
        self.assertEqual(3.20074, rows[0]["value"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            config = LdapsFetchConfig(**{**config.__dict__, "lead_hours": (16,)})
            request = build_daily_requests(config, "20210102")[0]
            verify_partial_grid_center(config, request, PARTIAL_3X3, POINT_U10)

            point_request = build_point_request(config, request)
        self.assertEqual(config.point_endpoint, point_request.endpoint)
        self.assertNotIn("sub", point_request.params)
        self.assertEqual("129.3648925", point_request.params["lon"])

    def test_existing_header_only_ldaps_file_is_not_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "ldaps.csv"
            path.write_bytes(b"l015_v070_erlo_unis_h016.2021010100.gb2\n")

            self.assertFalse(existing_file_is_complete(path))

    def test_build_apihub_url_adds_auth_key_without_mutating_params(self) -> None:
        params = {"group": "UMKR", "nwp": "N512", "tmfc": "2023010100", "varn": "2002"}
        url = build_apihub_url(
            "https://apihub.kma.go.kr/api/typ06/cgi-bin/url/nph-um_grib_xy_txt1",
            params,
            "example-key",
        )

        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        self.assertEqual(["UMKR"], query["group"])
        self.assertEqual(["N512"], query["nwp"])
        self.assertEqual(["2023010100"], query["tmfc"])
        self.assertEqual(["2002"], query["varn"])
        self.assertEqual(["example-key"], query["authKey"])
        self.assertNotIn("authKey", params)

    def test_progress_resumes_from_day_after_last_completed_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            save_progress(
                config,
                completed_date="20230103",
                completed_tmfcs=["2023010312"],
                files=["data/raw/ldaps/2023/01/sample.csv"],
                note="downloaded",
            )

            progress = load_progress(config.progress_file)
            self.assertEqual("20230103", progress["last_completed_date"])
            self.assertEqual("20230104", next_pending_date(config, progress))

    def test_progress_ignores_last_date_when_request_fingerprint_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            changed = LdapsFetchConfig(
                endpoint=config.endpoint,
                params={**config.params, "variables": "v10"},
                start_date=config.start_date,
                end_date=config.end_date,
                run_hours=config.run_hours,
                lead_hours=config.lead_hours,
                output_dir=config.output_dir,
                progress_file=config.progress_file,
                timeout=config.timeout,
                sleep_seconds=config.sleep_seconds,
                overwrite=config.overwrite,
                retry_seconds=config.retry_seconds,
            )
            save_progress(
                config,
                completed_date="20230103",
                completed_tmfcs=["2023010312"],
                files=["data/raw/ldaps/2023/01/sample.csv"],
                note="downloaded",
            )

            progress = load_progress(config.progress_file)

        self.assertNotEqual(request_fingerprint(config), request_fingerprint(changed))
        self.assertEqual("20230101", next_pending_date(changed, progress))

    def test_progress_from_another_collection_year_is_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_2023 = self.make_config(Path(tmp_dir))
            config_2021 = LdapsFetchConfig(
                endpoint=config_2023.endpoint,
                params=config_2023.params,
                start_date="20210101",
                end_date="20211231",
                run_hours=config_2023.run_hours,
                lead_hours=config_2023.lead_hours,
                output_dir=config_2023.output_dir,
                progress_file=config_2023.progress_file,
                timeout=config_2023.timeout,
                sleep_seconds=config_2023.sleep_seconds,
                overwrite=config_2023.overwrite,
                retry_seconds=config_2023.retry_seconds,
            )
            save_progress(
                config_2023,
                completed_date="20231231",
                completed_tmfcs=["2023123112"],
                files=["data/raw/ldaps/2023/12/sample.csv"],
                note="downloaded",
            )

            progress = load_progress(config_2023.progress_file)

        self.assertNotEqual(request_fingerprint(config_2023), request_fingerprint(config_2021))
        self.assertEqual("20210101", next_pending_date(config_2021, progress))

    def test_validate_response_body_rejects_apihub_json_errors(self) -> None:
        body = b'{"result":{"status":"ERROR","message":"LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS_ERROR"}}'

        with self.assertRaises(ApiHubResponseError) as ctx:
            validate_response_body(body, status=200)

        self.assertTrue(ctx.exception.is_rate_limited)

    def test_rate_limit_error_uses_temporary_failure_exit_code(self) -> None:
        error = ApiHubResponseError("quota exceeded", is_rate_limited=True)

        self.assertEqual(TEMPORARY_FAILURE_EXIT_CODE, api_error_exit_code(error))

    def test_parse_auth_keys_keeps_order_and_removes_duplicates(self) -> None:
        keys = parse_auth_keys(
            "primary, fallback-a\nfallback-b",
            "fallback-a",
            "",
            None,
        )

        self.assertEqual(("primary", "fallback-a", "fallback-b"), keys)

    def test_year_argument_builds_annual_range_and_year_specific_progress(self) -> None:
        args = build_parser().parse_args(["--year", "2021"])
        with patch.dict(
            "os.environ",
            {"KMA_APIHUB_KEYS": "test-key", "KMA_LDAPS_SLEEP_SECONDS": "0"},
            clear=True,
        ):
            config, auth_keys = build_config_from_args(args)

        self.assertEqual("20210101", config.start_date)
        self.assertEqual("20211231", config.end_date)
        self.assertEqual("_progress_2021_wind_all.json", config.progress_file.name)
        self.assertEqual("progress.md", config.status_file.name)
        self.assertEqual(("test-key",), auth_keys)

    def test_changing_year_builds_an_independent_2022_checkpoint(self) -> None:
        args = build_parser().parse_args(["--year", "2022"])
        with patch.dict("os.environ", {"KMA_APIHUB_KEYS": "test-key"}, clear=True):
            config, _ = build_config_from_args(args)

        self.assertEqual("20220101", config.start_date)
        self.assertEqual("20221231", config.end_date)
        self.assertEqual("_progress_2022_wind_all.json", config.progress_file.name)

    def test_pressure_profile_uses_configured_levels(self) -> None:
        args = build_parser().parse_args(
            [
                "--year",
                "2022",
                "--variable-set",
                "wind_pressure_profile",
                "--pressure-levels",
                "925,850",
                "--describe",
            ]
        )
        with patch.dict("os.environ", {}, clear=True):
            config, _ = build_config_from_args(args)

        self.assertEqual("20220101", config.start_date)
        self.assertEqual("20221231", config.end_date)
        requests = build_daily_requests(
            LdapsFetchConfig(**{**config.__dict__, "lead_hours": (16,)}), "20220101"
        )
        self.assertEqual(10, len(requests))
        self.assertEqual({"925", "850"}, {request.params["level"] for request in requests})

    def test_year_can_be_read_from_environment(self) -> None:
        args = build_parser().parse_args([])
        with patch.dict(
            "os.environ",
            {"KMA_APIHUB_KEYS": "test-key", "KMA_LDAPS_YEAR": "2022"},
            clear=True,
        ):
            config, _ = build_config_from_args(args)

        self.assertEqual("20220101", config.start_date)
        self.assertEqual("20221231", config.end_date)

    def test_collection_period_requires_year_or_explicit_date_range(self) -> None:
        args = build_parser().parse_args([])
        with patch.dict("os.environ", {"KMA_APIHUB_KEYS": "test-key"}, clear=True):
            with self.assertRaisesRegex(ValueError, "Missing collection period"):
                build_config_from_args(args)

    def test_run_collection_retries_same_request_with_next_key_on_rate_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            config = LdapsFetchConfig(
                endpoint=config.endpoint,
                params=config.params,
                start_date=config.start_date,
                end_date=config.start_date,
                run_hours=config.run_hours,
                lead_hours=config.lead_hours,
                output_dir=config.output_dir,
                progress_file=config.progress_file,
                timeout=config.timeout,
                sleep_seconds=config.sleep_seconds,
                overwrite=config.overwrite,
                retry_seconds=config.retry_seconds,
            )
            seen_urls: list[str] = []

            def fetcher(url: str, timeout: int) -> bytes:
                seen_urls.append(url)
                parsed = urlparse(url)
                key = parse_qs(parsed.query)["authKey"][0]
                if key == "limited-key":
                    raise ApiHubResponseError("quota exceeded", is_rate_limited=True)
                return PARTIAL_3X3

            with redirect_stdout(StringIO()):
                collected = run_collection(config, ("limited-key", "fallback-key"), fetcher)
            progress = load_progress(config.progress_file)
            path = config.output_dir / (
                "2023/01/ldaps_umkr_N512_u_u10_l0_i2022123100_"
                "f024_v2023010109kst.csv"
            )
            rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))

        self.assertEqual(1, collected)
        self.assertEqual("20230101", progress["last_completed_date"])
        self.assertEqual(9, len(rows))
        self.assertEqual("3.20074", rows[4]["value"])
        self.assertEqual(["limited-key", "fallback-key"], [
            parse_qs(urlparse(url).query)["authKey"][0] for url in seen_urls
        ])

    def test_run_collection_rotates_keys_until_success_and_reaches_end_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            config = LdapsFetchConfig(
                endpoint=config.endpoint,
                params=config.params,
                start_date=config.start_date,
                end_date="20230102",
                run_hours=config.run_hours,
                lead_hours=config.lead_hours,
                output_dir=config.output_dir,
                progress_file=config.progress_file,
                timeout=config.timeout,
                sleep_seconds=config.sleep_seconds,
                overwrite=config.overwrite,
                retry_seconds=config.retry_seconds,
            )
            seen_keys: list[str] = []

            def fetcher(url: str, timeout: int) -> bytes:
                key = parse_qs(urlparse(url).query)["authKey"][0]
                seen_keys.append(key)
                if len(seen_keys) < 4:
                    raise ApiHubResponseError("quota exceeded", is_rate_limited=True)
                return PARTIAL_3X3

            with redirect_stdout(StringIO()):
                try:
                    collected = run_collection(config, ("limited-a", "limited-b"), fetcher)
                except ApiHubResponseError as exc:
                    self.fail(f"run_collection should keep rotating keys: {exc}")
            progress = load_progress(config.progress_file)

        self.assertEqual(2, collected)
        self.assertEqual("20230102", progress["last_completed_date"])
        self.assertEqual(
            ["limited-a", "limited-b", "limited-a", "limited-b", "limited-a"],
            seen_keys,
        )

    def test_run_collection_resumes_at_first_missing_file_after_midday_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            original = self.make_config(Path(tmp_dir))
            config = LdapsFetchConfig(
                endpoint=original.endpoint,
                params={**original.params, "variables": "u10,v10"},
                start_date="20210101",
                end_date="20210101",
                run_hours=original.run_hours,
                lead_hours=original.lead_hours,
                output_dir=original.output_dir,
                progress_file=original.progress_file,
                timeout=original.timeout,
                sleep_seconds=original.sleep_seconds,
                overwrite=original.overwrite,
                retry_seconds=original.retry_seconds,
            )
            first_attempt_varns: list[str] = []

            def interrupted_fetcher(url: str, timeout: int) -> bytes:
                query = parse_qs(urlparse(url).query)
                varn = query["varn"][0]
                first_attempt_varns.append(varn)
                if varn == "2003":
                    raise ApiHubResponseError("temporary unexpected response")
                return PARTIAL_3X3

            with redirect_stdout(StringIO()):
                with self.assertRaises(ApiHubResponseError):
                    run_collection(config, ("key",), interrupted_fetcher)

            completed_before_restart = (
                config.output_dir
                / "2021/01/ldaps_umkr_N512_u_u10_l0_i2020123100_f024_v2021010109kst.csv"
            )
            self.assertTrue(completed_before_restart.exists())
            self.assertFalse(config.progress_file.exists())
            interrupted_status = (config.output_dir / "progress.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("- Status: `retrying`", interrupted_status)
            self.assertIn("`2020123100` / `v10`", interrupted_status)

            resumed_varns: list[str] = []

            def resumed_fetcher(url: str, timeout: int) -> bytes:
                query = parse_qs(urlparse(url).query)
                resumed_varns.append(query["varn"][0])
                return PARTIAL_3X3

            with redirect_stdout(StringIO()):
                collected = run_collection(config, ("key",), resumed_fetcher)
            progress = load_progress(config.progress_file)
            completed_status = (config.output_dir / "progress.md").read_text(
                encoding="utf-8"
            )

        self.assertEqual(["2002", "2003"], first_attempt_varns)
        self.assertEqual(["2003"], resumed_varns)
        self.assertEqual(1, collected)
        self.assertEqual("20210101", progress["last_completed_date"])
        self.assertIn("- Status: `completed`", completed_status)
        self.assertIn("- Completed days: `1 / 1` (100.00%)", completed_status)

    def test_run_collection_forever_retries_unexpected_errors_until_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            config = LdapsFetchConfig(
                endpoint=config.endpoint,
                params=config.params,
                start_date=config.start_date,
                end_date=config.end_date,
                run_hours=config.run_hours,
                lead_hours=config.lead_hours,
                output_dir=config.output_dir,
                progress_file=config.progress_file,
                timeout=config.timeout,
                sleep_seconds=config.sleep_seconds,
                overwrite=config.overwrite,
                retry_seconds=60.0,
            )
            attempts = 0
            sleep_intervals: list[float] = []

            def collector(
                received_config: LdapsFetchConfig,
                auth_keys: tuple[str, ...],
            ) -> int:
                nonlocal attempts
                attempts += 1
                self.assertIs(config, received_config)
                self.assertEqual(("key-a", "key-b"), auth_keys)
                if attempts < 3:
                    raise OSError("temporary disk or network failure")
                return 7

            with redirect_stdout(StringIO()) as output:
                collected = run_collection_forever(
                    config,
                    ("key-a", "key-b"),
                    collector=collector,
                    sleeper=sleep_intervals.append,
                )

        self.assertEqual(7, collected)
        self.assertEqual(3, attempts)
        self.assertEqual([60.0, 60.0], sleep_intervals)
        self.assertEqual(2, output.getvalue().count("retrying from saved progress in 60s"))

    def test_run_collection_forever_does_not_swallow_manual_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))

            def collector(
                received_config: LdapsFetchConfig,
                auth_keys: tuple[str, ...],
            ) -> int:
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                run_collection_forever(config, ("key",), collector=collector)


if __name__ == "__main__":
    unittest.main()
