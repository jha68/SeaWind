from __future__ import annotations

import pandas as pd

from seawind_portfolio.phase_discovery import build_stability_history


def test_stability_history_uses_only_days_before_validation() -> None:
    features = pd.DataFrame(
        {
            "protocol_id": ["nested", "nested"],
            "target": ["kpx_group_2", "kpx_group_2"],
            "fold_id": ["G12-F1", "G12-F2"],
            "operational_day_id": ["2023-06-30", "2023-07-01"],
            "feature": [1.0, 2.0],
        }
    )
    actions = pd.DataFrame(
        {
            "protocol_id": ["nested", "nested"],
            "target": ["kpx_group_2", "kpx_group_2"],
            "fold_id": ["G12-F1", "G12-F2"],
            "operational_day_id": ["2023-06-30", "2023-07-01"],
            "action_label": [0, 1],
            "status": ["ELIGIBLE", "ELIGIBLE"],
        }
    )

    history = build_stability_history(
        features,
        actions,
        target="kpx_group_2",
        validation_start=pd.Timestamp("2023-07-01"),
    )

    assert history["operational_day_id"].tolist() == ["2023-06-30"]
    assert history["action_label"].tolist() == [0]
