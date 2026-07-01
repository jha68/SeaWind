from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from seawind.apihub_aws_min_fetch import (
    AWS_MIN_FIELDNAMES,
    build_aws_min_request,
    build_apihub_url,
    parse_aws_min_text,
    write_csv,
)


class ApihubAwsMinFetchTests(unittest.TestCase):
    def test_build_aws_min_request_targets_one_station_for_requested_date(self) -> None:
        request = build_aws_min_request("20250701", "216")

        self.assertEqual("202507010000", request.params["tm1"])
        self.assertEqual("202507012359", request.params["tm2"])
        self.assertEqual("216", request.params["stn"])
        self.assertEqual("0", request.params["disp"])
        self.assertEqual("0", request.params["help"])
        self.assertEqual("aws_min_20250701_stn216.csv", request.output_filename)

    def test_build_apihub_url_adds_auth_key_without_leaking_into_params(self) -> None:
        request = build_aws_min_request("20250701", "216")
        url = build_apihub_url(request.endpoint, request.params, "example-key")

        parsed = urlparse(url)
        params = parse_qs(parsed.query)
        self.assertEqual(["202507010000"], params["tm1"])
        self.assertEqual(["202507012359"], params["tm2"])
        self.assertEqual(["216"], params["stn"])
        self.assertEqual(["example-key"], params["authKey"])

    def test_parse_aws_min_text_skips_metadata_and_normalizes_fields(self) -> None:
        text = "\n".join(
            [
                "#START7777",
                "# YYMMDDHHMI   STN    WD1    WS1    WDS    WSS   WD10   WS10     TA     RE RN-15m RN-60m RN-12H RN-DAY     HM     PA     PS     TD",
                "#        KST    ID    deg    m/s    deg    m/s    deg    m/s      C      1     mm     mm     mm     mm      %    hPa    hPa     C",
                "202507010000   216   91.0    0.6  101.0    0.9  281.9    0.4   22.3    0.0    0.0    0.0    0.0    0.0   86.8  932.8 1011.2   20.0",
                "202507010001   216   94.0    1.0  145.0    1.4    8.6    0.4   22.2    0.0    0.0    0.0    0.0    0.0   86.7  932.8 1011.8   19.9",
                "#7777END",
            ]
        )

        rows = parse_aws_min_text(text)

        self.assertEqual(2, len(rows))
        self.assertEqual(AWS_MIN_FIELDNAMES, list(rows[0].keys()))
        self.assertEqual("202507010000", rows[0]["tm_kst"])
        self.assertEqual("216", rows[0]["stn"])
        self.assertEqual("91.0", rows[0]["wd1"])
        self.assertEqual("0.0", rows[0]["rn_day"])
        self.assertEqual("20.0", rows[0]["td"])

    def test_write_csv_uses_stable_aws_min_field_order(self) -> None:
        rows = [
            {
                "tm_kst": "202507010000",
                "stn": "216",
                "wd1": "91.0",
                "ws1": "0.6",
                "wds": "101.0",
                "wss": "0.9",
                "wd10": "281.9",
                "ws10": "0.4",
                "ta": "22.3",
                "re": "0.0",
                "rn_15m": "0.0",
                "rn_60m": "0.0",
                "rn_12h": "0.0",
                "rn_day": "0.0",
                "hm": "86.8",
                "pa": "932.8",
                "ps": "1011.2",
                "td": "20.0",
            }
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = write_csv(Path(tmp_dir) / "aws.csv", rows)
            lines = path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(",".join(AWS_MIN_FIELDNAMES), lines[0])
        self.assertEqual(
            "202507010000,216,91.0,0.6,101.0,0.9,281.9,0.4,22.3,0.0,0.0,0.0,0.0,0.0,86.8,932.8,1011.2,20.0",
            lines[1],
        )


if __name__ == "__main__":
    unittest.main()
