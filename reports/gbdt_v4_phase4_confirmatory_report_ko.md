# GBDT V4 Phase 4 Confirmatory 제출 준비 보고서

| run | target | full robust Δ | meta robust Δ | positive folds | F3 Δ | target movement | core | submit |
|---|---|---:|---:|---:|---:|---:|---|---|
| gbdt_v4_confirm_g3_xgb_a250 | kpx_group_3 | -0.002026 | +0.000000 | 0 | -0.003508 | 0.14% | FAIL | HOLD |
| gbdt_v4_confirm_g2_cat_a185 | kpx_group_2 | +0.000287 | -0.000248 | 0 | -0.000189 | 0.06% | FAIL | HOLD |
| gbdt_v4_confirm_g1_lgb_b010 | kpx_group_1 | +0.000445 | +0.000445 | 2 | +0.001032 | 0.61% | PASS | READY |

## 실제 제출 queue

1. `gbdt_v4_confirm_g1_lgb_b010` — LGB Mixed beta B0.10의 G1 이득이 V3 ensemble의 20% component에서도 유지되는가?

## 해석

- Atomic 후보의 개선은 ensemble 내부 한계 기여를 보장하지 않습니다.
- HOLD 후보는 실제 제출하지 않고 해당 source/alpha 축을 기본적으로 종료합니다.
- READY 후보의 actual 결과가 들어오기 전에는 active ensemble weight search를 열지 않습니다.

## Actual 결과 반영

제출 후 `run_id`, `submission_id`, `actual_total_score`, `actual_one_minus_nmae`, `actual_ficr`를 JSON으로 저장하고 다음 명령으로 pending registry를 갱신합니다.

```text
uv run python record_gbdt_submission_v4.py --actual-result-json <result.json>
```

공식식 오차가 `1e-7`을 넘거나 이미 결과가 기록된 run이면 갱신을 거부합니다.
