# GBDT Weighted Ensemble V3 Final 결과 보고서

생성 시각: 2026-07-13 12:50:11 UTC

## 모델 Run 설명

- 모델명: `GBDT Weighted Ensemble V3`
- 모델 버전: `gbdt_weighted_ensemble_v3`
- Run ID: `gbdt_weighted_ensemble_v3`
- 생성 시각: 2026-07-13 12:50:11 UTC

Target별 weight:
- kpx_group_1: cat_group3_target_composed_v3=0.70, xgb_group3_target_composed_v3=0.10, lgb_spatial_l1_mixed_a225_b025_v3=0.20
- kpx_group_2: cat_group3_target_composed_v3=0.25, xgb_group3_target_composed_v3=0.25, lgb_spatial_l1_mixed_a225_b025_v3=0.50
- kpx_group_3: cat_group3_target_composed_v3=0.60, xgb_group3_target_composed_v3=0.35, lgb_spatial_l1_mixed_a225_b025_v3=0.05
- family policy: cat_group3_target_composed_v3=catboost, xgb_group3_target_composed_v3=xgboost, lgb_group3_target_composed_v3=lightgbm, lgb_spatial_l1_mixed_a225_b025_v3=lightgbm
- objective policy: 0.5926545179418051
- feature policy: frozen V3 candidate feature schemas
- weight policy: target-wise constrained 0.10 coarse / 0.05 refinement
- fold schema: rolling_3fold_v3_frozen
- OOF key fingerprint: 25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100
- V2 score delta: 0.008614555851384709
- V2 test total delta: 0.04818045205217429
- p_stopped 제외 사유: Phase 2 power gate failed
- p_cutout 제외 사유: zero valid audit folds
- conditional decision: VERIFIED_NOT_APPLIED / group3_disagreement_top_decile/cat_group3_target_composed_v3>xgb_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; group3_disagreement_top_decile/lgb_group3_target_composed_v3>cat_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; group3_disagreement_top_decile/lgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3: win rate requires at least 2 independent folds at 55%; group3_disagreement_top_decile/lgb_group3_target_composed_v3>xgb_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; group3_disagreement_top_decile/lgb_spatial_l1_mixed_a225_b025_v3>cat_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; group3_disagreement_top_decile/lgb_spatial_l1_mixed_a225_b025_v3>lgb_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; group3_disagreement_top_decile/lgb_spatial_l1_mixed_a225_b025_v3>xgb_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; group3_disagreement_top_decile/xgb_group3_target_composed_v3>cat_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; group3_disagreement_top_decile/xgb_group3_target_composed_v3>lgb_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; group3_disagreement_top_decile/xgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3: win rate requires at least 2 independent folds at 55%; group3_low_wind_5/cat_group3_target_composed_v3>lgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; group3_low_wind_5/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3: condition requires at least 200 official rows in every fold; group3_low_wind_5/cat_group3_target_composed_v3>xgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; group3_low_wind_5/lgb_group3_target_composed_v3>cat_group3_target_composed_v3: condition requires at least 200 official rows in every fold; group3_low_wind_5/lgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3: condition requires at least 200 official rows in every fold; group3_low_wind_5/lgb_group3_target_composed_v3>xgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; group3_low_wind_5/lgb_spatial_l1_mixed_a225_b025_v3>cat_group3_target_composed_v3: condition requires at least 200 official rows in every fold; group3_low_wind_5/lgb_spatial_l1_mixed_a225_b025_v3>lgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; group3_low_wind_5/lgb_spatial_l1_mixed_a225_b025_v3>xgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; group3_low_wind_5/xgb_group3_target_composed_v3>cat_group3_target_composed_v3: condition requires at least 200 official rows in every fold; group3_low_wind_5/xgb_group3_target_composed_v3>lgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; group3_low_wind_5/xgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/cat_group3_target_composed_v3>lgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/cat_group3_target_composed_v3>xgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/lgb_group3_target_composed_v3>cat_group3_target_composed_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/lgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/lgb_group3_target_composed_v3>xgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/lgb_spatial_l1_mixed_a225_b025_v3>cat_group3_target_composed_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/lgb_spatial_l1_mixed_a225_b025_v3>lgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/lgb_spatial_l1_mixed_a225_b025_v3>xgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/xgb_group3_target_composed_v3>cat_group3_target_composed_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/xgb_group3_target_composed_v3>lgb_group3_target_composed_v3: condition requires at least 200 official rows in every fold; high_wind_risk_18/xgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3: condition requires at least 200 official rows in every fold; prediction_spread_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; prediction_spread_top_decile/cat_group3_target_composed_v3>xgb_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; prediction_spread_top_decile/lgb_group3_target_composed_v3>cat_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; prediction_spread_top_decile/lgb_group3_target_composed_v3>xgb_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; prediction_spread_top_decile/lgb_spatial_l1_mixed_a225_b025_v3>cat_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; prediction_spread_top_decile/lgb_spatial_l1_mixed_a225_b025_v3>lgb_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; prediction_spread_top_decile/lgb_spatial_l1_mixed_a225_b025_v3>xgb_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; prediction_spread_top_decile/xgb_group3_target_composed_v3>cat_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; prediction_spread_top_decile/xgb_group3_target_composed_v3>lgb_group3_target_composed_v3: win rate requires at least 2 independent folds at 55%; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.05: kpx_group_3: shifted weights violate constraints; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.05: condition has no applicable OOF rows; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.05: robust gain below 0.0005; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.05: fewer than two folds improved; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.10: kpx_group_3: shifted weights violate constraints; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.10: condition has no applicable OOF rows; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.10: robust gain below 0.0005; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.10: fewer than two folds improved; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.15: kpx_group_3: shifted weights violate constraints; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.15: condition has no applicable OOF rows; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.15: robust gain below 0.0005; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_group3_target_composed_v3@0.15: fewer than two folds improved; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.05: robust gain below 0.0005; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.05: fewer than two folds improved; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: kpx_group_3: shifted weights violate constraints; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: condition has no applicable OOF rows; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: robust gain below 0.0005; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: fewer than two folds improved; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: kpx_group_3: shifted weights violate constraints; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: condition has no applicable OOF rows; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: robust gain below 0.0005; group3_disagreement_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: fewer than two folds improved; prediction_spread_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.05: kpx_group_1: shifted weights violate constraints; prediction_spread_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.05: robust gain below 0.0005; prediction_spread_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: kpx_group_1: shifted weights violate constraints; prediction_spread_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: kpx_group_3: shifted weights violate constraints; prediction_spread_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: robust gain below 0.0005; prediction_spread_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: fewer than two folds improved; prediction_spread_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: kpx_group_1: shifted weights violate constraints; prediction_spread_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: kpx_group_3: shifted weights violate constraints; prediction_spread_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: robust gain below 0.0005; prediction_spread_top_decile/cat_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: fewer than two folds improved; prediction_spread_top_decile/lgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.05: robust gain below 0.0005; prediction_spread_top_decile/lgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: kpx_group_3: shifted weights violate constraints; prediction_spread_top_decile/lgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: robust gain below 0.0005; prediction_spread_top_decile/lgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: kpx_group_3: shifted weights violate constraints; prediction_spread_top_decile/lgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: robust gain below 0.0005; prediction_spread_top_decile/xgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.05: robust gain below 0.0005; prediction_spread_top_decile/xgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: kpx_group_3: shifted weights violate constraints; prediction_spread_top_decile/xgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.10: robust gain below 0.0005; prediction_spread_top_decile/xgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: kpx_group_3: shifted weights violate constraints; prediction_spread_top_decile/xgb_group3_target_composed_v3>lgb_spatial_l1_mixed_a225_b025_v3@0.15: robust gain below 0.0005


## 요약

- 예측 파일: `open/gbdt_weighted_ensemble_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 203819.54 MWh
- 최대 전체 발전량 시간: 2025-02-25 08:00:00 (60079.69 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | N/A |
| Local validation FiCR | N/A |
| Local validation Score | 0.59265 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7852.63 | 21157.95 | 68789.07 | 36.35% |
| kpx_group_2 | 8504.23 | 20942.01 | 74497.03 | 39.37% |
| kpx_group_3 | 6910.21 | 19839.63 | 60533.44 | 32.91% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 17535 | N/A | N/A | N/A | N/A | N/A |
| kpx_group_2 | 17536 | N/A | N/A | N/A | N/A | N/A |
| kpx_group_3 | 13194 | N/A | N/A | N/A | N/A | N/A |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| N/A | N/A | N/A | N/A | N/A | N/A |
