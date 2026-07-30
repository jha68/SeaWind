from __future__ import annotations

from pathlib import Path

import pandas as pd

from seawind_portfolio.state_reliability_contract import (
    load_state_reliability_config,
)
from seawind_portfolio.state_reliability_stability import (
    validate_dual_protocol_contract,
)


CONFIG = load_state_reliability_config(
    Path("configs/portfolio_t2_g1_state_reliability_v1.json")
)


def test_state_reliability_dual_contract_is_stability_only():
    schema = {
        "dual_protocol": {
            "role": "POST_FREEZE_STABILITY_GUARD",
            "independent_confirmation_count": 0,
        }
    }

    result = validate_dual_protocol_contract(schema)

    assert result["independent_confirmation_count"] == 0


def test_state_reliability_dual_contract_rejects_independent_claim():
    schema = {
        "dual_protocol": {
            "role": "POST_FREEZE_STABILITY_GUARD",
            "independent_confirmation_count": 1,
        }
    }

    try:
        validate_dual_protocol_contract(schema)
    except ValueError as error:
        assert "independence" in str(error)
    else:
        raise AssertionError("dual protocol was counted as independent")
