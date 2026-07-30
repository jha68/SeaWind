from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the sealed Cycle 2 result in Korean."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _fmt(value: object) -> str:
    return f"{float(value):+.6f}"


def main() -> None:
    args = parse_args()
    root = args.cycle_root
    f1 = json.loads(
        (root / "metrics" / "released" / "residual_f1_discovery.json")
        .read_text(encoding="utf-8")
    )
    f2 = json.loads(
        (root / "metrics" / "released" / "residual_f2_confirmation.json")
        .read_text(encoding="utf-8")
    )
    f3 = json.loads(
        (root / "metrics" / "released" / "residual_f3_confirmation.json")
        .read_text(encoding="utf-8")
    )
    dual = json.loads(
        (root / "metrics" / "released" / "residual_dual_stability.json")
        .read_text(encoding="utf-8")
    )
    gate = json.loads(
        (root / "decisions" / "residual_stage4_gate_matrix.json")
        .read_text(encoding="utf-8")
    )
    decision = json.loads(
        (
            root
            / "registries"
            / "decisions"
            / "cycle_002_stage4.json"
        ).read_text(encoding="utf-8")
    )
    close = json.loads(
        (root / "cycle_close_record.json").read_text(encoding="utf-8")
    )
    selected = f1["selection"]["variant"]
    selected_f1 = f1["variants"][selected]
    gate_rows = gate["gate_matrix"]["results"]
    gate_table = "\n".join(
        "| {name} | {value} | {threshold} | {result} |".format(
            name=row["gate_name"],
            value=row["metric_value"],
            threshold=row["threshold"],
            result="PASS" if row["pass_fail"] else "FAIL",
        )
        for row in gate_rows
    )
    backlog = "\n".join(
        f"- `{row['hypothesis_id']}`: {row['eligibility']} — {row['reason']}"
        for row in close["next_cycle_backlog"]
    )
    text = f"""# Portfolio Cycle 2 결과 보고서

## 결론

- 자동 판정: `{decision['decision_outcome']}`
- 다음 parent: `{close['applied_next_parent_policy_id']}`
- parent 변경: `{close['parent_changed']}`
- full refit: `{close['full_refit_status']}`
- submission: `{close['submission_status']}`
- leaderboard evidence 사용: `{decision['leaderboard_evidence_used']}`

`R2_BAYESIAN_RIDGE` G1 residual specialist는 평균 성능 신호가 강했지만,
사전 동결된 hard-cohort guard와 prediction-volume guard를 통과하지 못해
승격·제출하지 않았다. 팀원 artifact는 사용하지 않았고, 로컬 frozen
parent prediction과 로컬 semantic NWP state만 사용했다.

## F1 discovery

- 선택 variant: `{selected}`
- G1 discovery Total Δ: `{_fmt(selected_f1['target_discovery']['total_delta'])}`
- Portfolio discovery Total Δ: `{_fmt(selected_f1['portfolio_discovery']['total_delta'])}`
- G2/G3 exact identity: `{selected_f1['identity_pass']}`

## Nested confirmation

| Stage | G1 Total Δ | Portfolio Total Δ | FiCR Δ |
|---|---:|---:|---:|
| F2 | {_fmt(f2['target']['total_delta'])} | {_fmt(f2['portfolio']['total_delta'])} | {_fmt(f2['portfolio']['ficr_delta'])} |
| F3 | {_fmt(f3['target']['total_delta'])} | {_fmt(f3['portfolio']['total_delta'])} | {_fmt(f3['portfolio']['ficr_delta'])} |

- Nested mean portfolio Δ: `{_fmt(gate['nested_mean_formula'] and 0.5 * (f2['portfolio']['total_delta'] + f3['portfolio']['total_delta']))}`
- Combined G1 volume Δ: `{_fmt(gate['target_volume_delta'])}`

## Dual-protocol stability

Canonical·Recent는 독립 confirmation 수를 늘리는 근거가 아니라
정책 동결 후 stability guard로만 사용했다.

| Protocol | G1 Total Δ | Portfolio Total Δ |
|---|---:|---:|
| Canonical | {_fmt(dual['protocols']['canonical']['target']['total_delta'])} | {_fmt(dual['protocols']['canonical']['portfolio']['total_delta'])} |
| Recent | {_fmt(dual['protocols']['recent']['target']['total_delta'])} | {_fmt(dual['protocols']['recent']['portfolio']['total_delta'])} |

## Machine gate matrix

| Gate | Value | Threshold | Result |
|---|---:|---:|---|
{gate_table}

핵심 실패는 Canonical G1 6월 cohort Δ
`{_fmt(gate['worst_cohort_delta'])}`로, hard guard `-0.002000`보다 낮았다.
또한 G1 volume Δ `{_fmt(gate['target_volume_delta'])}`는 자동 승격 한도
`+0.050000`을 초과했다. 동일 lineage의 cap·weight를 사후 조정하지 않았다.

## 독립 감사

- Prediction replay: tolerance contract 내 exact value parity
- FiCR transition matrix ↔ direct scorer parity: PASS
- F2/F3 chronology: PASS
- Canonical/Recent strictly-prior chronology: PASS
- G2/G3 identity: PASS

## 다음 backlog

{backlog}

다음 eligible 가설은 같은 cap grid 재탐색이 아니라, inference 시점에
알 수 있는 계절·신뢰도 state를 사용해 correction을 축소하는 별도
lineage로 사전 동결해야 한다.
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
