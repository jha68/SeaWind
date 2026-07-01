from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from seawind.asos_fetch import (
    build_asos_requests,
    build_public_data_url,
    extract_items,
    write_csv,
)


class AsosFetchTests(unittest.TestCase):
    def test_build_public_data_url_accepts_encoded_or_decoded_service_key(self) -> None:
        decoded_key = "abc+def=="
        encoded_key = "abc%2Bdef%3D%3D"

        decoded_url = build_public_data_url(
            "https://example.test/getWthrDataList",
            {"dataType": "JSON", "pageNo": "1"},
            decoded_key,
        )
        encoded_url = build_public_data_url(
            "https://example.test/getWthrDataList",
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

    def test_build_asos_requests_targets_one_station_on_requested_date(self) -> None:
        requests = build_asos_requests("20250701", "216")

        self.assertEqual(["hourly", "daily"], [request.kind for request in requests])
        hourly, daily = requests
        self.assertEqual("AsosHourlyInfoService", hourly.service_name)
        self.assertEqual(
            {
                "dataType": "JSON",
                "numOfRows": "100",
                "pageNo": "1",
                "dataCd": "ASOS",
                "dateCd": "HR",
                "startDt": "20250701",
                "startHh": "00",
                "endDt": "20250701",
                "endHh": "23",
                "stnIds": "216",
            },
            hourly.params,
        )
        self.assertEqual("AsosDalyInfoService", daily.service_name)
        self.assertEqual(
            {
                "dataType": "JSON",
                "numOfRows": "10",
                "pageNo": "1",
                "dataCd": "ASOS",
                "dateCd": "DAY",
                "startDt": "20250701",
                "endDt": "20250701",
                "stnIds": "216",
            },
            daily.params,
        )
        self.assertEqual("asos_hourly_20250701_stn216.csv", hourly.output_filename)
        self.assertEqual("asos_daily_20250701_stn216.csv", daily.output_filename)

    def test_extract_items_normalizes_single_item_and_lists(self) -> None:
        single_item = {
            "response": {
                "header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"},
                "body": {"items": {"item": {"tm": "2025-07-01", "stnId": "216"}}},
            }
        }
        list_items = {
            "response": {
                "header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"},
                "body": {
                    "items": {
                        "item": [
                            {"tm": "2025-07-01 00:00", "stnId": "216"},
                            {"tm": "2025-07-01 01:00", "stnId": "216"},
                        ]
                    }
                },
            }
        }

        self.assertEqual(
            [{"tm": "2025-07-01", "stnId": "216"}],
            extract_items(single_item),
        )
        self.assertEqual(2, len(extract_items(list_items)))

    def test_write_csv_uses_union_of_fields_in_seen_order(self) -> None:
        rows = [
            {"tm": "2025-07-01 00:00", "stnId": "216", "ta": "20.1"},
            {"tm": "2025-07-01 01:00", "stnNm": "태백", "ws": "1.5"},
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = write_csv(Path(tmp_dir) / "asos.csv", rows)
            text = path.read_text(encoding="utf-8")

        self.assertEqual(
            [
                "tm,stnId,ta,stnNm,ws",
                "2025-07-01 00:00,216,20.1,,",
                "2025-07-01 01:00,,,태백,1.5",
            ],
            text.strip().splitlines(),
        )


if __name__ == "__main__":
    unittest.main()
