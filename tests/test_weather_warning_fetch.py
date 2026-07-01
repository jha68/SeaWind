from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from seawind.weather_warning_fetch import (
    WEATHER_WARNING_LIST_FIELDNAMES,
    build_public_data_url,
    build_weather_warning_request,
    extract_items,
    write_csv,
)


class WeatherWarningFetchTests(unittest.TestCase):
    def test_build_public_data_url_accepts_encoded_or_decoded_service_key(self) -> None:
        decoded_key = "abc+def=="
        encoded_key = "abc%2Bdef%3D%3D"

        decoded_url = build_public_data_url(
            "https://example.test/getWthrWrnList",
            {"dataType": "JSON", "pageNo": "1"},
            decoded_key,
        )
        encoded_url = build_public_data_url(
            "https://example.test/getWthrWrnList",
            {"dataType": "JSON", "pageNo": "1"},
            encoded_key,
        )

        self.assertIn("serviceKey=abc%2Bdef%3D%3D", urlparse(decoded_url).query)
        self.assertIn("serviceKey=abc%2Bdef%3D%3D", urlparse(encoded_url).query)
        self.assertNotIn("serviceKey=abc%252Bdef", urlparse(encoded_url).query)
        self.assertEqual(
            parse_qs(urlparse(decoded_url).query),
            parse_qs(urlparse(encoded_url).query),
        )

    def test_build_weather_warning_request_targets_one_station_on_requested_date(
        self,
    ) -> None:
        request = build_weather_warning_request("20250701", "108")

        self.assertEqual("weather_warning_list", request.kind)
        self.assertEqual("WthrWrnInfoService", request.service_name)
        self.assertEqual(
            "http://apis.data.go.kr/1360000/WthrWrnInfoService/getWthrWrnList",
            request.endpoint,
        )
        self.assertEqual(
            {
                "dataType": "JSON",
                "numOfRows": "100",
                "pageNo": "1",
                "stnId": "108",
                "fromTmFc": "20250701",
                "toTmFc": "20250701",
            },
            request.params,
        )
        self.assertEqual(
            "weather_warning_list_20250701_stn108.csv",
            request.output_filename,
        )

    def test_extract_items_normalizes_single_item_list_and_empty_items(self) -> None:
        single_item = {
            "response": {
                "header": {"resultCode": "0", "resultMsg": "NORMAL_SERVICE"},
                "body": {
                    "items": {
                        "item": {
                            "stnId": "108",
                            "title": "[특보] 테스트",
                            "tmFc": "202507010300",
                            "tmSeq": "1",
                        }
                    }
                },
            }
        }
        list_items = {
            "response": {
                "header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"},
                "body": {
                    "items": {
                        "item": [
                            {"stnId": "108", "title": "첫 번째", "tmFc": "202507010300"},
                            {"stnId": "108", "title": "두 번째", "tmFc": "202507011100"},
                        ]
                    }
                },
            }
        }
        empty_items = {
            "response": {
                "header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"},
                "body": {"items": ""},
            }
        }

        self.assertEqual(
            [
                {
                    "stnId": "108",
                    "title": "[특보] 테스트",
                    "tmFc": "202507010300",
                    "tmSeq": "1",
                }
            ],
            extract_items(single_item),
        )
        self.assertEqual(2, len(extract_items(list_items)))
        self.assertEqual([], extract_items(empty_items))

    def test_write_csv_uses_warning_list_field_order_even_when_empty(self) -> None:
        rows = [
            {
                "stnId": "108",
                "title": "[특보] 테스트",
                "tmFc": "202507010300",
                "tmSeq": "1",
            }
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = write_csv(Path(tmp_dir) / "warning.csv", rows)
            non_empty_lines = path.read_text(encoding="utf-8").splitlines()

            empty_path = write_csv(Path(tmp_dir) / "warning_empty.csv", [])
            empty_lines = empty_path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(",".join(WEATHER_WARNING_LIST_FIELDNAMES), non_empty_lines[0])
        self.assertEqual("108,[특보] 테스트,202507010300,1", non_empty_lines[1])
        self.assertEqual([",".join(WEATHER_WARNING_LIST_FIELDNAMES)], empty_lines)


if __name__ == "__main__":
    unittest.main()
