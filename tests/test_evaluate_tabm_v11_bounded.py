from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluate_tabm_v11_bounded import (
    BoundedContract,
    BoundedPolicy,
    apply_bounded_policy,
    evaluate,
    merge_oof_sources,
)


def test_frozen_bounded_contract_loads() -> None:
    contract = BoundedContract.from_path("configs/tabm_v11_bounded_contract.json")

    assert contract.primary.blend_weight == pytest.approx(0.30)
    assert contract.primary.correction_cap_fraction == pytest.approx(0.08)
    assert contract.shadow.correction_cap_fraction == pytest.approx(0.06)
    assert contract.primary_role == "promotion_decision"
    assert contract.shadow_role == "diagnostic_only"


def test_bounded_policy_uses_capacity_fraction_and_final_clip() -> None:
    policy = BoundedPolicy("primary", 0.30, 0.08)
    v3 = np.asarray([1000.0, 21000.0, 10000.0])
    tabm = np.asarray([5000.0, 10000.0, 9000.0])

    prediction, raw_delta, bounded_delta = apply_bounded_policy(
        v3, tabm, capacity=21600.0, policy=policy
    )

    assert raw_delta.tolist() == pytest.approx([4000.0, -11000.0, -1000.0])
    assert bounded_delta.tolist() == pytest.approx([1728.0, -1728.0, -1000.0])
    assert prediction.tolist() == pytest.approx([1518.4, 20481.6, 9700.0])


def test_bounded_policy_rejects_unclipped_tabm_input() -> None:
    policy = BoundedPolicy("primary", 0.30, 0.08)

    with pytest.raises(ValueError, match="TabM input"):
        apply_bounded_policy(
            np.asarray([1000.0]),
            np.asarray([22000.0]),
            capacity=21600.0,
            policy=policy,
        )


def _source_frames() -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    timestamps = pd.date_range("2023-01-01", periods=6, freq="h")
    anchor = pd.DataFrame(
        {
            "target": "kpx_group_1",
            "fold_id": ["G12-F1"] * 3 + ["G12-F2"] * 3,
            "forecast_kst_dtm": timestamps,
            "actual": [3000.0, 5000.0, 9000.0, 4000.0, 8000.0, 12000.0],
            "prediction": [2800.0, 4800.0, 8500.0, 4200.0, 7600.0, 11000.0],
        }
    )
    tabm = anchor.copy()
    tabm["prediction"] = [6000.0, 4700.0, 9200.0, 1000.0, 8100.0, 13000.0]
    return anchor, [tabm.iloc[:3].copy(), tabm.iloc[3:].copy()]


def test_merge_and_evaluate_preserve_primary_shadow_roles() -> None:
    anchor, tabm = _source_frames()
    contract = BoundedContract.from_path("configs/tabm_v11_bounded_contract.json")

    merged = merge_oof_sources(anchor, tabm, target="kpx_group_1")
    result = evaluate(merged, target="kpx_group_1", contract=contract)

    assert len(merged) == 6
    assert set(result["fold_metrics"]["candidate"]) == {
        "v3",
        "tabm",
        "unbounded_l030",
        contract.primary.candidate_id,
        contract.shadow.candidate_id,
    }
    robust = result["robust_metrics"].set_index("candidate")
    assert robust.loc[contract.primary.candidate_id, "fold_count"] == 2
    assert len(result["ficr_transitions"]) == 2 * 2 * 6


def test_merge_rejects_actual_mismatch() -> None:
    anchor, tabm = _source_frames()
    tabm[0].loc[0, "actual"] += 1.0

    with pytest.raises(ValueError, match="actual labels differ"):
        merge_oof_sources(anchor, tabm, target="kpx_group_1")
