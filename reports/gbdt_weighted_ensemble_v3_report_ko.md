# GBDT Weighted Ensemble V3 Final 결과 보고서

생성 시각: 2026-07-13 13:45:06 UTC

## 모델 Run 설명

- 모델명: `GBDT Weighted Ensemble V3`
- 모델 버전: `gbdt_weighted_ensemble_v3`
- Run ID: `gbdt_weighted_ensemble_v3`
- 생성 시각: 2026-07-13 13:45:06 UTC

Target별 weight:
- kpx_group_1: cat_group3_target_composed_v3=0.70, xgb_group3_target_composed_v3=0.10, lgb_spatial_l1_mixed_a225_b025_v3=0.20
- kpx_group_2: cat_group3_target_composed_v3=0.25, xgb_group3_target_composed_v3=0.25, lgb_spatial_l1_mixed_a225_b025_v3=0.50
- kpx_group_3: cat_group3_target_composed_v3=0.60, xgb_group3_target_composed_v3=0.35, lgb_spatial_l1_mixed_a225_b025_v3=0.05
- family policy: cat_group3_target_composed_v3=catboost, xgb_group3_target_composed_v3=xgboost, lgb_group3_target_composed_v3=lightgbm, lgb_spatial_l1_mixed_a225_b025_v3=lightgbm
- candidate policy cat_group3_target_composed_v3: family=catboost; objectives=MAE; features=spatial_full,spatial_full_hardened; weights={"alpha": 2.25, "kind": "generation"} | {"alpha": 2.75, "kind": "generation"}; sources={"kpx_group_1": "cat_g1_hardened_genw_a225_v3", "kpx_group_2": "cat_spatial_mae_genw_a225_v3", "kpx_group_3": "cat_g3_genw_a275_v3"}
- candidate policy xgb_group3_target_composed_v3: family=xgboost; objectives=reg:absoluteerror; features=spatial_full; weights={"alpha": 2.25, "kind": "generation"} | {"alpha": 2.75, "kind": "generation"}; sources={"kpx_group_1": "xgb_spatial_abs_genw_a225_v3", "kpx_group_2": "xgb_spatial_abs_genw_a225_v3", "kpx_group_3": "xgb_g3_genw_a275_v3"}
- candidate policy lgb_group3_target_composed_v3: family=lightgbm; objectives=regression_l1; features=spatial_full_hardened; weights={"alpha": 2.25, "kind": "generation"}; sources={"kpx_group_1": "lgb_spatial_l1_genw_a225_v3", "kpx_group_2": "lgb_spatial_l1_genw_a225_v3", "kpx_group_3": "lgb_spatial_l1_genw_a225_v3"}
- candidate policy lgb_spatial_l1_mixed_a225_b025_v3: family=lightgbm; objectives=regression_l1; features=spatial_full_hardened; weights={"alpha": 2.25, "beta": 0.25, "kind": "mixed"}; sources={"kpx_group_1": "lgb_spatial_l1_mixed_a225_b025_v3", "kpx_group_2": "lgb_spatial_l1_mixed_a225_b025_v3", "kpx_group_3": "lgb_spatial_l1_mixed_a225_b025_v3"}
- objective policy: candidate objectives=MAE,reg:absoluteerror,regression_l1; ensemble objective=mean(9 fold official scores)-0.3*std-0.1*max(0,worst target drop)
- ensemble objective: 0.5926545179418051
- feature policy: config-derived frozen feature families/schema hashes
- weight policy: target-wise constrained 0.10 coarse / 0.05 refinement
- fold schema: rolling_3fold_v3_frozen
- OOF key fingerprint: 25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100
- V2 score delta: 0.008614555851384709
- V2 test total delta: 0.04818045205217429
- p_stopped 제외 사유: Phase 2 power gate failed
- p_cutout 제외 사유: zero valid audit folds
- conditional decision: VERIFIED_NOT_APPLIED / 15 shifts evaluated; 0 passed; best robust gain +0.0000168516 vs required +0.0005000000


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
| Local validation 1-nMAE | 0.86595 |
| Local validation FiCR | 0.34858 |
| Local validation Score | 0.60727 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7852.63 | 21157.95 | 68789.07 | 36.35% |
| kpx_group_2 | 8504.23 | 20942.01 | 74497.03 | 39.37% |
| kpx_group_3 | 6910.21 | 19839.63 | 60533.44 | 32.91% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2236.343 | 3230.969 | 0.13033 | 0.86967 | 0.33151 |
| kpx_group_2 | 10450 | 2272.383 | 3329.807 | 0.12701 | 0.87299 | 0.42629 |
| kpx_group_3 | 6877 | 2082.270 | 3139.995 | 0.14482 | 0.85518 | 0.28794 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 65.768 | 2236.343 | 5282.511 | 0.10353 | 9960 | 7533 |
| kpx_group_2 | 814.613 | 2272.383 | 5378.781 | 0.10520 | 11439 | 6051 |
| kpx_group_3 | 283.201 | 2082.270 | 5433.804 | 0.09916 | 8214 | 4963 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 20075.93 | 19323.85 | 19323.85 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19021.72 | 18992.79 | 18992.79 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18937.77 | 18836.53 | 18836.53 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19164.27 | 18831.61 | 18831.61 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19322.51 | 18816.30 | 18816.30 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18728.36 | 18728.36 | 18728.36 |
| 2023-12-16 06:00:00 | kpx_group_2 | 882.25 | 19475.71 | 18593.46 | 18593.46 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 18888.08 | 18555.43 | 18555.43 |
