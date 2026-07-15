from __future__ import annotations

import csv
import json
import sqlite3
from decimal import Decimal, ROUND_HALF_UP, getcontext
from pathlib import Path


getcontext().prec = 40

OUT = Path(__file__).resolve().parent
GENERATED_AT = "2026-07-13T15:30:00Z"


def d(value: str) -> Decimal:
    return Decimal(value)


def f(value: Decimal) -> float:
    return float(value)


def q10(value: Decimal) -> Decimal:
    return value.quantize(d("0.0000000001"), rounding=ROUND_HALF_UP)


baseline = {
    "candidate": "CatBoost baseline (G1/G2/G3 α=2.25)",
    "role": "실제 제출",
    "total_score": d("0.6249280505"),
    "one_minus_nmae": d("0.8678069767"),
    "ficr": d("0.3820491243766"),
    "local_robust_delta": d("0"),
    "decision": "비교 기준선",
}

# The two component values below reconstruct the digits displaced in the pasted
# leaderboard text. Their average rounds exactly to the displayed total score.
g1 = {
    "candidate": "G1 hardening only",
    "role": "실제 제출",
    "total_score": d("0.6231895889"),
    "one_minus_nmae": d("0.8676415272"),
    "ficr": d("0.3787376506"),
    "local_robust_delta": d("0.0018424809589484"),
    "decision": "폐기: hidden test에서 기준선보다 하락",
}

g3 = {
    "candidate": "G3 α=2.75 only",
    "role": "실제 제출",
    "total_score": d("0.6270140765"),
    "one_minus_nmae": d("0.8679495764"),
    "ficr": d("0.3860785766"),
    "local_robust_delta": d("0.0009805983298296"),
    "decision": "채택: hidden test에서 기준선보다 개선",
}

gbdt_insight = {
    "candidate": "GBDT weighted ensemble v2 insight",
    "role": "참고 제출",
    "total_score": d("0.6232390404"),
    "one_minus_nmae": d("0.8720264023"),
    "ficr": d("0.3744516785"),
    "local_robust_delta": None,
    "decision": "nMAE는 우수하지만 FiCR 손실로 기준선보다 낮음",
}

gbdt_weighted = {
    "candidate": "GBDT weighted ensemble v2",
    "role": "참고 제출",
    "total_score": d("0.6181080461"),
    "one_minus_nmae": d("0.8714102352"),
    "ficr": d("0.3648058571"),
    "local_robust_delta": None,
    "decision": "insight 보정 전보다 FiCR이 낮아 총점 열세",
}

lgb_spatial_l2 = {
    "candidate": "LGB spatial L2 v2",
    "role": "참고 제출",
    "total_score": d("0.6159130069"),
    "one_minus_nmae": d("0.8715370299"),
    "ficr": d("0.360288984"),
    "local_robust_delta": None,
    "decision": "참고군 중 FiCR이 가장 낮아 총점 최하",
}


def with_deltas(row: dict[str, Decimal | str]) -> dict[str, Decimal | str]:
    result = dict(row)
    total_delta = row["total_score"] - baseline["total_score"]
    nmae_delta = row["one_minus_nmae"] - baseline["one_minus_nmae"]
    ficr_delta = row["ficr"] - baseline["ficr"]
    result["total_delta_vs_baseline"] = total_delta
    result["one_minus_nmae_delta"] = nmae_delta
    result["ficr_delta"] = ficr_delta
    result["ficr_share_abs_pct"] = (
        abs(ficr_delta / d("2")) / abs(total_delta) * d("100")
        if total_delta
        else d("0")
    )
    return result


actual_rows = [
    with_deltas(row)
    for row in (
        baseline,
        g1,
        g3,
        gbdt_insight,
        gbdt_weighted,
        lgb_spatial_l2,
    )
]

composed = {
    "candidate": "G1 hardening + G3 α=2.75",
    "role": "복원 예상값",
    "total_score": g1["total_score"] + g3["total_score"] - baseline["total_score"],
    "one_minus_nmae": g1["one_minus_nmae"] + g3["one_minus_nmae"] - baseline["one_minus_nmae"],
    "ficr": g1["ficr"] + g3["ficr"] - baseline["ficr"],
    "local_robust_delta": d("0.0028391180529899"),
    "decision": "제출 불필요: G3-only보다 G1 하락분만큼 낮을 것으로 예상",
}
all_rows = actual_rows + [with_deltas(composed)]

score_reconciliation_residuals = {}
for row in actual_rows:
    recomputed = (row["one_minus_nmae"] + row["ficr"]) / d("2")
    residual = recomputed - row["total_score"]
    score_reconciliation_residuals[str(row["candidate"])] = residual
    assert abs(residual) <= d("0.0000000001"), (row["candidate"], recomputed)

assert composed["total_score"] == d("0.6252756149")
assert composed["one_minus_nmae"] == d("0.8677841269")
assert composed["ficr"] == d("0.3827671028234")


score_fields = [
    "candidate",
    "role",
    "total_score",
    "one_minus_nmae",
    "ficr",
    "total_delta_vs_baseline",
    "one_minus_nmae_delta",
    "ficr_delta",
    "ficr_share_abs_pct",
    "local_robust_delta",
    "decision",
]

with (OUT / "actual_scores.csv").open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=score_fields)
    writer.writeheader()
    for row in all_rows:
        writer.writerow({key: str(row[key]) for key in score_fields})

delta_rows = []
for row in actual_rows[1:]:
    for metric, label in (
        ("one_minus_nmae_delta", "1-nMAE"),
        ("ficr_delta", "FiCR"),
    ):
        delta_rows.append(
            {
                "experiment": row["candidate"],
                "metric": label,
                "delta": row[metric],
                "total_delta": row["total_delta_vs_baseline"],
            }
        )

with (OUT / "actual_score_metric_deltas.csv").open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(
        fh, fieldnames=["experiment", "metric", "delta", "total_delta"]
    )
    writer.writeheader()
    for row in delta_rows:
        writer.writerow({key: str(value) for key, value in row.items()})

db_path = OUT / "actual_score_snapshot.sqlite"
if db_path.exists():
    db_path.unlink()
conn = sqlite3.connect(db_path)
conn.execute(
    """
    CREATE TABLE actual_scores (
      candidate TEXT,
      role TEXT,
      total_score REAL,
      one_minus_nmae REAL,
      ficr REAL,
      total_delta_vs_baseline REAL,
      one_minus_nmae_delta REAL,
      ficr_delta REAL,
      ficr_share_abs_pct REAL,
      local_robust_delta REAL,
      decision TEXT
    )
    """
)
conn.executemany(
    "INSERT INTO actual_scores VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
    [
        (
            str(row["candidate"]),
            str(row["role"]),
            f(row["total_score"]),
            f(row["one_minus_nmae"]),
            f(row["ficr"]),
            f(row["total_delta_vs_baseline"]),
            f(row["one_minus_nmae_delta"]),
            f(row["ficr_delta"]),
            f(row["ficr_share_abs_pct"]),
            f(row["local_robust_delta"])
            if isinstance(row["local_robust_delta"], Decimal)
            else None,
            str(row["decision"]),
        )
        for row in all_rows
    ],
)
conn.execute(
    """
    CREATE TABLE metric_deltas (
      experiment TEXT,
      metric TEXT,
      delta REAL,
      total_delta REAL
    )
    """
)
conn.executemany(
    "INSERT INTO metric_deltas VALUES (?, ?, ?, ?)",
    [
        (
            str(row["experiment"]),
            str(row["metric"]),
            f(row["delta"]),
            f(row["total_delta"]),
        )
        for row in delta_rows
    ],
)
conn.commit()
conn.close()

source_scores = {
    "id": "actual_scores_sql",
    "label": "실제 제출 점수 검산 스냅샷",
    "path": "reports/submission_experiment_2026-07-13/actual_score_snapshot.sqlite",
    "query": {
        "engine": "sqlite",
        "language": "sql",
        "sql": "SELECT candidate, role, total_score, one_minus_nmae, ficr, total_delta_vs_baseline, one_minus_nmae_delta, ficr_delta, ficr_share_abs_pct, local_robust_delta, decision FROM actual_scores ORDER BY CASE role WHEN '실제 제출' THEN 0 ELSE 1 END, total_score ASC",
        "description": "사용자가 제공한 세 실제 리더보드 점수와 동일가중 공식으로 복원한 composed 예상값.",
        "executed_at": GENERATED_AT,
        "tables_used": ["actual_scores"],
        "metric_definitions": [
            "총점 = (1-nMAE + FiCR) / 2",
            "기준선 대비 변화 = 후보 점수 - CatBoost α=2.25 기준선 점수",
            "FiCR 기여비중 = |FiCR 변화 / 2| / |총점 변화|",
        ],
    },
}

source_deltas = {
    "id": "metric_deltas_sql",
    "label": "실제 제출 지표별 변화량 스냅샷",
    "path": "reports/submission_experiment_2026-07-13/actual_score_snapshot.sqlite",
    "query": {
        "engine": "sqlite",
        "language": "sql",
        "sql": "SELECT experiment, metric, delta, total_delta FROM metric_deltas ORDER BY experiment, metric",
        "description": "G1-only와 G3-only의 1-nMAE 및 FiCR 변화량을 공통 기준선과 비교.",
        "executed_at": GENERATED_AT,
        "tables_used": ["metric_deltas"],
        "metric_definitions": [
            "지표 변화 = 후보 지표 - CatBoost α=2.25 기준선 지표"
        ],
    },
}

snapshot_scores = [
    {
        key: (f(value) if isinstance(value, Decimal) else value)
        for key, value in row.items()
    }
    for row in all_rows
]
snapshot_deltas = [
    {
        key: (f(value) if isinstance(value, Decimal) else value)
        for key, value in row.items()
    }
    for row in delta_rows
]

artifact = {
    "surface": "report",
    "manifest": {
        "version": 1,
        "surface": "report",
        "title": "실제 제출 결과: G3만 채택",
        "description": "G1 feature hardening, G3 generation-weight 재튜닝, GBDT/LGB 참고군의 hidden-test 효과 분해.",
        "generatedAt": GENERATED_AT,
        "charts": [
            {
                "id": "metric_delta_chart",
                "title": "기준선 대비 지표 변화",
                "subtitle": "G1-only와 G3-only 실제 제출, 양수는 개선",
                "type": "bar",
                "dataset": "metric_deltas",
                "encodings": {
                    "x": {
                        "field": "experiment",
                        "type": "nominal",
                        "label": "실험",
                    },
                    "y": {
                        "field": "delta",
                        "type": "quantitative",
                        "label": "기준선 대비 변화",
                        "format": "number",
                    },
                    "color": {
                        "field": "metric",
                        "type": "nominal",
                        "label": "지표",
                    },
                    "tooltip": [
                        {
                            "field": "total_delta",
                            "type": "quantitative",
                            "label": "총점 변화",
                            "format": "number",
                        }
                    ],
                },
                "valueFormat": "number",
                "layout": "full",
                "sourceId": "metric_deltas_sql",
            }
        ],
        "tables": [
            {
                "id": "actual_scores_table",
                "title": "실제 점수와 복원 예상값",
                "subtitle": "CatBoost α=2.25 기준선 대비 실제 제출 5건과 composed 예상값",
                "dataset": "actual_scores",
                "defaultSort": {"field": "total_score", "direction": "desc"},
                "density": "spacious",
                "layout": "full",
                "columns": [
                    {"field": "candidate", "label": "후보", "type": "text"},
                    {"field": "role", "label": "구분", "type": "text"},
                    {"field": "total_score", "label": "총점", "format": "number"},
                    {
                        "field": "total_delta_vs_baseline",
                        "label": "총점 변화",
                        "format": "number",
                        "movement": True,
                    },
                    {
                        "field": "one_minus_nmae_delta",
                        "label": "1-nMAE 변화",
                        "format": "number",
                        "movement": True,
                    },
                    {
                        "field": "ficr_delta",
                        "label": "FiCR 변화",
                        "format": "number",
                        "movement": True,
                    },
                    {"field": "decision", "label": "판정", "type": "text"},
                ],
                "sourceId": "actual_scores_sql",
            }
        ],
        "sources": [source_scores, source_deltas],
        "blocks": [
            {
                "id": "title",
                "type": "markdown",
                "body": "# 실제 제출 결과: G3만 채택",
            },
            {
                "id": "executive_summary",
                "type": "markdown",
                "sourceId": "actual_scores_sql",
                "body": "## Executive Summary\n\n- **G3 α=2.75만 채택합니다.** 기준선보다 총점이 `+0.0020860260` 높아 hidden test에서 업그레이드 효과가 확인됐습니다.\n- **G1 hardening은 폐기합니다.** 로컬 robust에서는 `+0.0018424810`였지만 실제 점수는 `-0.0017384616`으로 반전됐습니다.\n- **참고군은 CatBoost의 FiCR 우위를 확인해 줍니다.** GBDT/LGB 세 모델은 1-nMAE가 더 높지만 FiCR 손실이 더 커 모두 CatBoost 기준선보다 총점이 낮습니다.\n- **현재 최종 선택은 이미 제출한 G3-only 파일입니다.** G1과 G3를 합친 composed 예상 총점은 `0.6252756149`로 G3-only보다 낮습니다.",
            },
            {
                "id": "definition",
                "type": "markdown",
                "body": "## 점수 해석 기준\n\n총점은 `(1-nMAE + FiCR) / 2`입니다. 기준선은 `cat_spatial_mae_genw_a225_v3`이며, 각 단일 변경 후보의 효과는 같은 기준선 대비 변화로 비교했습니다. 붙여넣기에서 분리된 G1·G3 소수 자릿수는 이 공식과 표시 총점이 정확히 맞도록 복원했습니다.",
            },
            {
                "id": "driver_finding",
                "type": "markdown",
                "sourceId": "metric_deltas_sql",
                "body": "## G1은 악화, G3는 개선이며 방향은 FiCR이 정했습니다\n\nG1 hardening은 1-nMAE가 `-0.0001654495`, FiCR이 `-0.0033114738` 하락했습니다. 반대로 G3 α=2.75는 1-nMAE가 `+0.0001425997`, FiCR이 `+0.0040294522` 상승했습니다. 두 실험 모두 nMAE 변화는 작고 FiCR 변화가 커서, 업그레이드의 실효성 판정은 FiCR 일반화 성능에 의해 결정됐습니다.",
            },
            {
                "id": "metric_delta_chart_block",
                "type": "chart",
                "chartId": "metric_delta_chart",
                "layout": "full",
            },
            {
                "id": "reference_finding",
                "type": "markdown",
                "sourceId": "actual_scores_sql",
                "body": "## 참고군은 nMAE보다 FiCR이 현재 병목임을 보여줍니다\n\nGBDT insight는 CatBoost 기준선보다 1-nMAE가 `+0.0042194256` 높지만 FiCR이 `-0.0075974459` 낮아 총점은 `-0.0016890101`입니다. 기본 weighted ensemble과 LGB spatial L2도 같은 패턴이며 FiCR 하락폭이 각각 `-0.0172432673`, `-0.0217601404`로 더 큽니다. 즉 현재 모델 선택에서 추가 nMAE 개선보다 FiCR 보존·개선의 가치가 더 큽니다.",
            },
            {
                "id": "decision_table_intro",
                "type": "markdown",
                "sourceId": "actual_scores_sql",
                "body": "## 최종 조합을 따로 제출할 이유가 없습니다\n\n그룹 변경이 서로 다른 출력 열에만 적용되므로 composed 점수는 `G1-only + G3-only - baseline`으로 복원됩니다. 예상 총점 `0.6252756149`는 기준선보다 약간 높지만 G3-only `0.6270140765`보다 정확히 G1의 하락분만큼 낮습니다. 따라서 G1을 원복하고 G3 α=2.75만 유지하는 것이 최종 선택입니다.",
            },
            {
                "id": "actual_scores_table_block",
                "type": "table",
                "tableId": "actual_scores_table",
                "layout": "full",
            },
            {
                "id": "local_hidden_reversal",
                "type": "markdown",
                "sourceId": "actual_scores_sql",
                "body": "## 가장 중요한 학습은 G1의 local→hidden 반전입니다\n\nG1 hardening은 로컬 robust 기준으로 개선됐지만 실제 대회에서는 악화됐습니다. 특히 로컬에서도 개선의 주된 원인이 FiCR이었던 점을 고려하면, 해당 feature가 hidden test의 threshold 구간을 안정적으로 일반화하지 못했다는 신호입니다. 이 결과는 feature 자체가 항상 나쁘다는 뜻이 아니라, 현재 hardening 묶음 전체를 그대로 배포할 근거가 없다는 뜻입니다.",
            },
            {
                "id": "next_steps",
                "type": "markdown",
                "body": "## Recommended Next Steps\n\n1. 최종 예측은 `cat_g3_a275_only_experiment_v3_submit.csv`를 사용합니다.\n2. G1 hardening은 전체 묶음을 폐기하고, 다음 로컬 실험에서는 feature별 ablation으로 어떤 항목이 FiCR을 흔드는지 분리합니다.\n3. 추가 제출 기회가 생기면 G1은 고정한 채 G3 α를 2.5와 3.0처럼 2.75 주변에서만 탐색해 weighting 효과를 좁혀갑니다.",
            },
            {
                "id": "further_questions",
                "type": "markdown",
                "body": "## Further Questions\n\n- G1 hardening 묶음 중 어떤 feature가 hidden FiCR 하락을 만드는가?\n- G3 α=2.75의 이득이 private leaderboard에서도 유지되는가?\n- FiCR threshold 근처 예측 비율을 fold별로 비교하면 local→hidden 반전 위험을 더 잘 예측할 수 있는가?",
            },
            {
                "id": "caveats",
                "type": "markdown",
                "body": "## Caveats and Assumptions\n\n- G1·G3의 일부 소수 자릿수는 붙여넣기 형식이 어긋나 총점 공식으로 복원했습니다. 표시 총점과는 정확히 일치하지만, 원본 화면의 더 긴 비표시 자릿수까지 확인한 것은 아닙니다.\n- GBDT weighted와 LGB spatial L2는 제공된 구성 지표 평균과 표시 총점이 각각 `0.00000000005` 차이 납니다. 화면의 반올림·절삭 또는 생략된 뒷자리로 설명되는 수준이며 순위나 결론에는 영향이 없습니다.\n- composed 예상값은 그룹 점수의 동일가중 집계와 서로 다른 그룹 출력 열의 독립적 교체가 유지된다는 전제입니다.\n- public leaderboard 결과가 private leaderboard 일반화를 보장하지는 않습니다. 최종 판정은 private score에서 달라질 수 있습니다.",
            },
        ],
    },
    "snapshot": {
        "version": 1,
        "generatedAt": GENERATED_AT,
        "status": "ready",
        "datasets": {
            "actual_scores": snapshot_scores,
            "metric_deltas": snapshot_deltas,
        },
    },
    "sources": [source_scores, source_deltas],
}

with (OUT / "actual_score_artifact.json").open("w", encoding="utf-8") as fh:
    json.dump(artifact, fh, ensure_ascii=False, indent=2)

validation = {
    "status": "ready_to_share_with_caveats",
    "metric_formula": "total = (one_minus_nmae + ficr) / 2",
    "checks": {
        "baseline_total_recomputed": str(
            (baseline["one_minus_nmae"] + baseline["ficr"]) / d("2")
        ),
        "g1_total_recomputed": str((g1["one_minus_nmae"] + g1["ficr"]) / d("2")),
        "g3_total_recomputed": str((g3["one_minus_nmae"] + g3["ficr"]) / d("2")),
        "gbdt_insight_total_recomputed": str(
            (gbdt_insight["one_minus_nmae"] + gbdt_insight["ficr"]) / d("2")
        ),
        "gbdt_weighted_total_recomputed": str(
            (gbdt_weighted["one_minus_nmae"] + gbdt_weighted["ficr"]) / d("2")
        ),
        "lgb_spatial_l2_total_recomputed": str(
            (lgb_spatial_l2["one_minus_nmae"] + lgb_spatial_l2["ficr"]) / d("2")
        ),
        "composed_total": str(composed["total_score"]),
        "composed_one_minus_nmae": str(composed["one_minus_nmae"]),
        "composed_ficr": str(composed["ficr"]),
    },
    "decisions": {
        "g1_hardening": "reject",
        "g3_alpha_2_75": "adopt",
        "final_candidate": "cat_g3_a275_only_experiment_v3_submit.csv",
        "submit_composed": False,
    },
    "caveats": [
        "Some pasted component-score digits were reconstructed from the displayed total.",
        "Two reference runs have 5e-11 reconciliation residuals, consistent with display precision.",
        "Public leaderboard performance may differ from private leaderboard performance.",
    ],
}
with (OUT / "actual_score_validation.json").open("w", encoding="utf-8") as fh:
    json.dump(validation, fh, ensure_ascii=False, indent=2)

print(json.dumps(validation, ensure_ascii=False, indent=2))
