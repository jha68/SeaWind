# CatBoost Weighted Ensemble 결과 보고서

생성 시각: 2026-07-09 11:59:47 UTC

## 모델 Run 설명

- 모델명: `CatBoost Weighted Ensemble`
- 모델 버전: `catboost_weighted_ensemble_v1`
- Run ID: `catboost_weighted_ensemble`
- 생성 시각: 2026-07-09 11:59:47 UTC

이 run은 기존 `lightgbm_weighted_ensemble` 후보에 순수 CatBoost 후보를 추가한 그룹별 weighted ensemble입니다.

기본 구조:
- 후보 run은 `lightgbm_initial`, `lightgbm_wind_features`, `lightgbm_high_wind_features`, `lightgbm_disagreement_features`, `catboost_high_wind_features`입니다.
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3` 각각 독립적으로 non-negative, sum=1 weight를 최적화합니다.
- CatBoost 후보는 `lightgbm_high_wind_features`와 같은 고풍속 feature set을 CatBoostRegressor로 학습한 예측값입니다.

Weight 최적화 방식:
- 2024 holdout validation prediction을 기준으로 DACON local group score를 직접 최대화했습니다.
- 기존 LightGBM weighted ensemble weight를 출발점으로 두고, CatBoost weight sweep, 0.05 coarse simplex grid, random Dirichlet 탐색, best 주변 refinement를 사용했습니다.
- 같은 score에서는 validation MAE가 더 낮은 weight를 선택했습니다.
- 최종 test 제출 예측에는 validation에서 선택된 그룹별 weight를 그대로 적용했습니다.

최종 validation 요약:
- 평균 MAE: `1991.599`
- 평균 local validation score: `0.608105`

그룹별 최종 weight:

| target | catboost_high_wind | disagreement_features | high_wind_features | initial | wind_features |
| --- | --- | --- | --- | --- | --- |
| kpx_group_1 | 0.4643 | 0.0257 | 0.5093 | 0.0007 | 0.0000 |
| kpx_group_2 | 0.4841 | 0.1448 | 0.0709 | 0.2594 | 0.0407 |
| kpx_group_3 | 0.9406 | 0.0000 | 0.0001 | 0.0346 | 0.0246 |

후보 run 평균 validation 성능:

| candidate | mean_mae | mean_score |
| --- | --- | --- |
| catboost_high_wind | 1989.99831 | 0.60390 |
| high_wind_features | 2100.59038 | 0.59949 |
| disagreement_features | 2099.38706 | 0.59644 |
| initial | 2114.83375 | 0.59563 |
| wind_features | 2111.07227 | 0.59447 |

Ensemble 그룹별 validation 성능:

| target | mae | official_one_minus_nmae | official_ficr | official_score |
| --- | --- | --- | --- | --- |
| kpx_group_1 | 2020.28169 | 0.87707 | 0.33818 | 0.60762 |
| kpx_group_2 | 1970.88464 | 0.87808 | 0.42811 | 0.65309 |
| kpx_group_3 | 1983.63021 | 0.85465 | 0.27255 | 0.56360 |

생성 산출물:
- 제출 파일: `open/catboost_weighted_ensemble_submit.csv`
- 모델/메타 디렉터리: `open/catboost_weighted_ensemble_models`
- weight 파일: `open/catboost_weighted_ensemble_models/weights.csv`
- 후보 run metric 요약: `open/catboost_weighted_ensemble_models/source_run_metrics.csv`
- validation metrics: `open/catboost_weighted_ensemble_models/validation_metrics.csv`
- validation residuals: `open/catboost_weighted_ensemble_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/catboost_weighted_ensemble_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 188004.94 MWh
- 최대 전체 발전량 시간: 2025-11-30 21:00:00 (58896.47 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86993 |
| Local validation FiCR | 0.34628 |
| Local validation Score | 0.60811 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7316.57 | 20556.86 | 64093.15 | 33.87% |
| kpx_group_2 | 7846.84 | 21199.53 | 68738.33 | 36.33% |
| kpx_group_3 | 6298.34 | 19521.90 | 55173.45 | 29.99% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2020.282 | 3043.370 | 0.12293 | 0.87707 | 0.33818 |
| kpx_group_2 | 4977 | 1970.885 | 3043.800 | 0.12192 | 0.87808 | 0.42811 |
| kpx_group_3 | 4567 | 1983.630 | 3059.234 | 0.14535 | 0.85465 | 0.27255 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -167.363 | 2020.282 | 4869.578 | 0.09353 | 4816 | 3949 |
| kpx_group_2 | 249.106 | 1970.885 | 4832.207 | 0.09124 | 5237 | 3527 |
| kpx_group_3 | -284.521 | 1983.630 | 5434.502 | 0.09446 | 4820 | 3955 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18080.92 | 18051.99 | 18051.99 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 17819.09 | 17717.85 | 17717.85 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 17703.14 | 17703.14 | 17703.14 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 17880.14 | 17547.49 | 17547.49 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 17345.25 | 17345.25 | 17345.25 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 17512.71 | 17339.15 | 17339.15 |
| 2024-01-23 08:00:00 | kpx_group_1 | 0.00 | 17120.04 | 17120.04 | 17120.04 |
| 2024-01-23 07:00:00 | kpx_group_2 | 1113.66 | 18229.39 | 17115.72 | 17115.72 |
