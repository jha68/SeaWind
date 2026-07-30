from __future__ import annotations

import json

import pytest

from initialize_portfolio_inherited_cycle import verify_inherited_cycle


def test_inherited_cycle_requires_exact_previous_close_hash(tmp_path) -> None:
    blueprint = tmp_path / "blueprint.json"
    close = tmp_path / "close.json"
    blueprint.write_text(
        json.dumps(
            {
                "cycle_id": "cycle_004",
                "source_previous_cycle_id": "cycle_003",
                "source_previous_cycle_close_hash": "expected",
                "source_previous_stage4_decision_hash": "decision",
                "source_parent_policy_id": "P0",
                "eligible_hypothesis_ids": ["H1"],
                "max_independent_hypotheses": 3,
            }
        )
    )
    close.write_text(
        json.dumps(
            {
                "cycle_id": "cycle_003",
                "status": "CLOSED",
                "cycle_close_hash": "wrong",
                "source_stage4_decision_hash": "decision",
                "applied_next_parent_policy_id": "P0",
            }
        )
    )

    with pytest.raises(ValueError, match="close hash"):
        verify_inherited_cycle(blueprint, close)
