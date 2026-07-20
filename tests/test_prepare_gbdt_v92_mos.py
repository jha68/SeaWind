from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from gbdt_v92 import load_v92_contract
from prepare_gbdt_v92_mos import operational_days, resolve_or_build_g1_mos_store


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/config/workspace/SeaWind")
CONTRACT = load_v92_contract(ROOT / "configs/gbdt_v92_contract.json")


def test_operational_day_treats_midnight_as_previous_day() -> None:
    timestamps = pd.Series(pd.to_datetime([
        "2025-01-13 23:00:00",
        "2025-01-14 00:00:00",
        "2025-01-14 01:00:00",
    ]))
    assert operational_days(timestamps).dt.strftime("%Y-%m-%d").tolist() == [
        "2025-01-13", "2025-01-13", "2025-01-14"
    ]


def test_shared_mos_store_has_frozen_chronology() -> None:
    stores = resolve_or_build_g1_mos_store(ROOT, CONTRACT, data_root=DATA_ROOT)
    assert set(stores) == {"F1", "F2", "F3"}
    f1 = pd.read_parquet(stores["F1"].frame_path)
    assert f1["mos_kpx_group_3_wind_speed_pred"].isna().all()
    assert f1["mos_kpx_group_3_wind_speed_missing"].eq(1.0).all()
    audit = json.loads(
        (ROOT / "reports/artifacts/gbdt_v92_mos_feature_store/manifest.json").read_text(encoding="utf-8")
    )
    assert audit["mode"] == "CACHE_REUSE"
    assert audit["new_mos_fits"] == 0
    assert audit["lineage"]["source_map"]["F2"]["kpx_group_3"]["fold_id"] == "G3-F1"
    assert audit["lineage"]["source_map"]["F3"]["kpx_group_3"]["fold_id"] == "G3-F3"


def test_mos_store_structural_hashes_match_across_folds() -> None:
    stores = resolve_or_build_g1_mos_store(ROOT, CONTRACT, data_root=DATA_ROOT)
    assert len({store.row_hash for store in stores.values()}) == 1
    assert len({store.schema_hash for store in stores.values()}) == 1
    assert len({store.lineage_hash for store in stores.values()}) == 1
