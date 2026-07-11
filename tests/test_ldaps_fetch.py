from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from seawind.ldaps_fetch import (
    ApiHubResponseError,
    LdapsFetchConfig,
    TEMPORARY_FAILURE_EXIT_CODE,
    UM_LDAPS_VARIABLE_SETS,
    apply_variable_set,
    api_error_exit_code,
    build_apihub_url,
    build_config_from_args,
    build_daily_requests,
    build_parser,
    load_progress,
    next_pending_date,
    parse_auth_keys,
    parse_nwp_vars_template_url,
    request_fingerprint,
    run_collection,
    run_collection_forever,
    save_progress,
    validate_response_body,
)


class LdapsFetchTests(unittest.TestCase):
    def make_config(self, root: Path) -> LdapsFetchConfig:
        return LdapsFetchConfig(
            endpoint="https://apihub.kma.go.kr/api/typ06/url/nwp_vars_down.php",
            params={
                "nwp": "l015",
                "sub": "pres",
                "vars": "tmpr",
                "pres": "850",
                "ef": "24",
                "dataType": "TEXT",
            },
            start_date="20230101",
            end_date="20231231",
            run_hours=("12",),
            output_dir=root / "ldaps",
            progress_file=root / "ldaps" / "_progress.json",
            timeout=120,
            sleep_seconds=0.0,
            overwrite=False,
            retry_seconds=0.0,
        )

    def test_parse_template_url_keeps_download_params_but_removes_secret_and_tmfc(self) -> None:
        endpoint, params, auth_key, run_hour = parse_nwp_vars_template_url(
            "https://apihub.kma.go.kr/api/typ06/url/nwp_vars_down.php?"
            "nwp=g128&sub=pres&vars=tmpr&pres=850&tmfc=2021081012&ef=24"
            "&dataType=TEXT&authKey=secret-key"
        )

        self.assertEqual(
            "https://apihub.kma.go.kr/api/typ06/url/nwp_vars_down.php", endpoint
        )
        self.assertEqual("g128", params["nwp"])
        self.assertEqual("pres", params["sub"])
        self.assertEqual("tmpr", params["vars"])
        self.assertEqual("850", params["pres"])
        self.assertEqual("24", params["ef"])
        self.assertEqual("TEXT", params["dataType"])
        self.assertNotIn("authKey", params)
        self.assertNotIn("tmfc", params)
        self.assertEqual("secret-key", auth_key)
        self.assertEqual("12", run_hour)

    def test_build_daily_requests_sets_tmfc_and_stable_csv_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            request = build_daily_requests(config, "20230101")[0]

        self.assertEqual("20230101", request.date)
        self.assertEqual("2023010112", request.tmfc)
        self.assertEqual("2023010112", request.params["tmfc"])
        self.assertEqual("l015", request.params["nwp"])
        self.assertEqual("TEXT", request.params["dataType"])
        self.assertEqual(
            "2023/01/ldaps_l015_pres_tmpr_p850_2023010112_f024.csv",
            request.output_path.as_posix().split("/ldaps/", 1)[1],
        )

    def test_build_daily_requests_creates_one_csv_per_requested_variable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = self.make_config(Path(tmp_dir))
            config = LdapsFetchConfig(
                endpoint=config.endpoint,
                params={**config.params, "vars": "ugrd,vgrd,tmpr"},
                start_date=config.start_date,
                end_date=config.end_date,
                run_hours=config.run_hours,
                output_dir=config.output_dir,
                progress_file=config.progress_file,
                timeout=config.timeout,
                sleep_seconds=config.sleep_seconds,
                overwrite=config.overwrite,
                retry_seconds=config.retry_seconds,
            )

            requests = build_daily_requests(config, "20230101")

        self.assertEqual(["ugrd", "vgrd", "tmpr"], [req.params["vars"] for req in requests])
        self.assertEqual(
            [
                "ldaps_l015_pres_ugrd_p850_2023010112_f024.csv",
                "ldaps_l015_pres_vgrd_p850_2023010112_f024.csv",
                "ldaps_l015_pres_tmpr_p850_2023010112_f024.csv",
            ],
            [req.output_path.name for req in requests],
        )

    def test_wind_surface_variable_set_selects_only_needed_unis_variables(self) -> None:
        params = apply_variable_set({"nwp": "l015", "sub": "pres", "pres": "850"}, "wind_surface")

        self.assertEqual("unis", params["sub"])
        self.assertNotIn("pres", params)
        self.assertEqual(
            "ugrd,vgrd,50un,50vn,50ux,50vx,maxg,tmpr,rhwt,spfh,prms,pres,hpbl,ncpc,lspr,lcdc,mcdc,hcdc,tcar,tcam",
            params["vars"],
        )
        self.assertIn("wind_surface", UM_LDAPS_VARIABLE_SETS)

    def test_build_apihub_url_adds_auth_key_without_mutating_params(self) -> None:
        params = {"nwp": "l015", "tmfc": "2023010112", "dataType": "TEXT"}
        url = build_apihub_url(
            "https://apihub.kma.go.kr/api/typ06/url/nwp_vars_down.php",
            params,
            "example-key",
        )

        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        self.assertEqual(["l015"], query["nwp"])
        self.assertEqual(["2023010112"], query["tmfc"])
        self.assertEqual(["TEXT"], query["dataType"])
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
                params={**config.params, "vars": "rhwt"},
                start_date=config.start_date,
                end_date=config.end_date,
                run_hours=config.run_hours,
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
        self.assertEqual("_progress_2021.json", config.progress_file.name)
        self.assertEqual("progress.md", config.status_file.name)
        self.assertEqual(("test-key",), auth_keys)

    def test_changing_year_builds_an_independent_2022_checkpoint(self) -> None:
        args = build_parser().parse_args(["--year", "2022"])
        with patch.dict("os.environ", {"KMA_APIHUB_KEYS": "test-key"}, clear=True):
            config, _ = build_config_from_args(args)

        self.assertEqual("20220101", config.start_date)
        self.assertEqual("20221231", config.end_date)
        self.assertEqual("_progress_2022.json", config.progress_file.name)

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
                return b"tmfc,value\n2023010112,1\n"

            with redirect_stdout(StringIO()):
                collected = run_collection(config, ("limited-key", "fallback-key"), fetcher)
            progress = load_progress(config.progress_file)
            path = config.output_dir / "2023/01/ldaps_l015_pres_tmpr_p850_2023010112_f024.csv"
            body = path.read_bytes()

        self.assertEqual(1, collected)
        self.assertEqual("20230101", progress["last_completed_date"])
        self.assertEqual(b"tmfc,value\n2023010112,1\n", body)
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
                tmfc = parse_qs(urlparse(url).query)["tmfc"][0]
                return f"tmfc,value\n{tmfc},1\n".encode("utf-8")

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
                params={**original.params, "vars": "ugrd,vgrd"},
                start_date="20210101",
                end_date="20210101",
                run_hours=original.run_hours,
                output_dir=original.output_dir,
                progress_file=original.progress_file,
                timeout=original.timeout,
                sleep_seconds=original.sleep_seconds,
                overwrite=original.overwrite,
                retry_seconds=original.retry_seconds,
            )
            first_attempt_vars: list[str] = []

            def interrupted_fetcher(url: str, timeout: int) -> bytes:
                query = parse_qs(urlparse(url).query)
                variable = query["vars"][0]
                first_attempt_vars.append(variable)
                if variable == "vgrd":
                    raise ApiHubResponseError("temporary unexpected response")
                return b"tmfc,value\n2021010112,1\n"

            with redirect_stdout(StringIO()):
                with self.assertRaises(ApiHubResponseError):
                    run_collection(config, ("key",), interrupted_fetcher)

            completed_before_restart = (
                config.output_dir
                / "2021/01/ldaps_l015_pres_ugrd_p850_2021010112_f024.csv"
            )
            self.assertTrue(completed_before_restart.exists())
            self.assertFalse(config.progress_file.exists())
            interrupted_status = (config.output_dir / "progress.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("- Status: `retrying`", interrupted_status)
            self.assertIn("`2021010112` / `vgrd`", interrupted_status)

            resumed_vars: list[str] = []

            def resumed_fetcher(url: str, timeout: int) -> bytes:
                query = parse_qs(urlparse(url).query)
                resumed_vars.append(query["vars"][0])
                return b"tmfc,value\n2021010112,1\n"

            with redirect_stdout(StringIO()):
                collected = run_collection(config, ("key",), resumed_fetcher)
            progress = load_progress(config.progress_file)
            completed_status = (config.output_dir / "progress.md").read_text(
                encoding="utf-8"
            )

        self.assertEqual(["ugrd", "vgrd"], first_attempt_vars)
        self.assertEqual(["vgrd"], resumed_vars)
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
