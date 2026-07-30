from __future__ import annotations

import pandas as pd

from seawind_portfolio.stage4_specialist import (
    combined_nested_volume,
    mean_absolute_correction,
)


def _frame(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1", "kpx_group_2"],
            "final_prediction": values,
        }
    )


def test_specialist_volume_uses_only_f2_f3_primary_target() -> None:
    evaluated = {
        "F2": (_frame([11.0, 22.0, 999.0]), _frame([10.0, 20.0, 1.0])),
        "F3": (_frame([33.0, 44.0, 999.0]), _frame([30.0, 40.0, 1.0])),
        "canonical": (_frame([100.0, 100.0, 1.0]), _frame([1.0, 1.0, 1.0])),
    }

    result = combined_nested_volume(evaluated, "kpx_group_1")

    assert result == (110.0 - 100.0) / 100.0


def test_mean_absolute_correction_is_nested_primary_only() -> None:
    evaluated = {
        "F2": (_frame([11.0, 18.0, 999.0]), _frame([10.0, 20.0, 1.0])),
        "F3": (_frame([30.0, 44.0, 999.0]), _frame([30.0, 40.0, 1.0])),
    }

    result = mean_absolute_correction(evaluated, "kpx_group_1")

    assert result == (1.0 + 2.0 + 0.0 + 4.0) / 4.0
