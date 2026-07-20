from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gbdt_v91_g1_mos_audit import (
    build_g1_mos_matrix,
    load_g1_mos_audit_contract,
    planned_fit_requests,
    run_g1_mos_fold_audit,
    source_assignments,
)
from gbdt_v9 import canonical_sha256
from mos_gbdt_v9 import MOS_COLUMNS
from validation_gbdt_v3 import rolling_fold_definitions


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs/gbdt_v91_g1_mos_audit_contract.json"


def test_contract_freezes_leakage_safe_source_map() -> None:
    contract = load_g1_mos_audit_contract(CONTRACT_PATH)
    assert contract.mos_columns == MOS_COLUMNS
    assert contract.mos_fit_budget == 20
    assert contract.generation_fit_budget == 2
    assert contract.selection_eligible is False
    assert source_assignments(contract, "G12-F1")["kpx_group_3"].mode == "missing"
    assert source_assignments(contract, "G12-F2")["kpx_group_3"].fold_id == "G3-F1"


def test_contract_rejects_unknown_rehashed_key(tmp_path: Path) -> None:
    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    payload["unexpected"] = True
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="keys"):
        load_g1_mos_audit_contract(path)


def test_contract_rejects_leaky_g3_f1_assignment(tmp_path: Path) -> None:
    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    payload["source_map"]["G12-F1"]["kpx_group_3"] = {
        "mode": "model",
        "fold_id": "G3-F1",
    }
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="G1 F1 G3"):
        load_g1_mos_audit_contract(path)


def _fold(fold_id: str, target: str):
    return next(
        fold
        for fold in rolling_fold_definitions()
        if fold.fold_id == fold_id and fold.target == target
    )


def _artifact(target: str, fold_id: str, timestamps: pd.DatetimeIndex):
    pred = f"mos_{target}_wind_speed_pred"
    missing = f"mos_{target}_wind_speed_missing"
    return SimpleNamespace(
        target=target,
        outer_fold=_fold(fold_id, target),
        feature_columns=("gfs_ws",),
        train_predictions=pd.DataFrame(
            {
                "forecast_kst_dtm": timestamps,
                pred: np.arange(len(timestamps), dtype=float),
                missing: np.zeros(len(timestamps), dtype=float),
            }
        ),
    )


def _bundle(timestamps: pd.DatetimeIndex):
    index = pd.RangeIndex(len(timestamps))
    return SimpleNamespace(
        base=SimpleNamespace(
            train_df=pd.DataFrame(
                {"forecast_kst_dtm": timestamps}, index=index
            )
        ),
        x_train={
            target: pd.DataFrame({"gfs_ws": np.ones(len(index))}, index=index)
            for target in ("kpx_group_1", "kpx_group_2", "kpx_group_3")
        },
    )


def _predict_outer(artifact, inputs: pd.DataFrame) -> pd.DataFrame:
    pred = f"mos_{artifact.target}_wind_speed_pred"
    missing = f"mos_{artifact.target}_wind_speed_missing"
    return pd.DataFrame(
        {
            "forecast_kst_dtm": inputs["forecast_kst_dtm"].to_numpy(),
            pred: np.full(len(inputs), 9.0),
            missing: np.zeros(len(inputs)),
        },
        index=inputs.index,
    )


def test_f1_g3_pair_is_forced_missing() -> None:
    contract = load_g1_mos_audit_contract(CONTRACT_PATH)
    timestamps = pd.date_range("2022-10-01", "2023-01-03", freq="12h")
    bundle = _bundle(timestamps)
    artifacts = {
        "kpx_group_1": _artifact("kpx_group_1", "G12-F1", timestamps[:20]),
        "kpx_group_2": _artifact("kpx_group_2", "G12-F1", timestamps[:20]),
    }
    matrix = build_g1_mos_matrix(
        bundle,
        artifacts,
        _fold("G12-F1", "kpx_group_1"),
        contract,
        predict_fn=_predict_outer,
    )
    assert matrix["mos_kpx_group_3_wind_speed_pred"].isna().all()
    assert matrix["mos_kpx_group_3_wind_speed_missing"].eq(1.0).all()
    assert list(matrix.columns) == list(MOS_COLUMNS)


def test_f2_g3_pair_uses_only_g3_f1_history() -> None:
    contract = load_g1_mos_audit_contract(CONTRACT_PATH)
    timestamps = pd.date_range("2023-06-25", "2023-07-03", freq="12h")
    bundle = _bundle(timestamps)
    artifacts = {
        "kpx_group_1": _artifact("kpx_group_1", "G12-F2", timestamps[:8]),
        "kpx_group_2": _artifact("kpx_group_2", "G12-F2", timestamps[:8]),
        "kpx_group_3": _artifact("kpx_group_3", "G3-F1", timestamps[:8]),
    }
    consumer = _fold("G12-F2", "kpx_group_1")
    matrix = build_g1_mos_matrix(
        bundle,
        artifacts,
        consumer,
        contract,
        predict_fn=_predict_outer,
    )
    assert artifacts["kpx_group_3"].outer_fold.fold_id == "G3-F1"
    assert artifacts["kpx_group_3"].outer_fold.train_end <= consumer.valid_start
    valid_mask = timestamps >= consumer.valid_start
    assert matrix.loc[valid_mask, "mos_kpx_group_3_wind_speed_pred"].eq(9.0).all()
    assert list(matrix.columns) == list(MOS_COLUMNS)


def test_orchestrator_requests_only_frozen_20_plus_2_fits() -> None:
    contract = load_g1_mos_audit_contract(CONTRACT_PATH)
    result = planned_fit_requests(contract)
    assert result["fit_counts"] == {"mos_auxiliary": 20, "generation": 2}
    assert result["consumer_folds"] == ["G12-F1", "G12-F2"]
    assert result["g3_source_folds"] == {
        "G12-F1": None,
        "G12-F2": "G3-F1",
    }
    assert result["mos_artifacts"] == [
        {"consumer_fold": "G12-F1", "target": "kpx_group_1", "fold_id": "G12-F1"},
        {"consumer_fold": "G12-F1", "target": "kpx_group_2", "fold_id": "G12-F1"},
        {"consumer_fold": "G12-F2", "target": "kpx_group_1", "fold_id": "G12-F2"},
        {"consumer_fold": "G12-F2", "target": "kpx_group_2", "fold_id": "G12-F2"},
        {"consumer_fold": "G12-F2", "target": "kpx_group_3", "fold_id": "G3-F1"},
    ]


def test_orchestrator_refuses_existing_output_before_loading_data(tmp_path: Path) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        run_g1_mos_fold_audit(
            data_root=tmp_path / "unavailable-data",
            contract_path=CONTRACT_PATH,
            output_root=output,
        )
