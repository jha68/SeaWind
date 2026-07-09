# LightGBM Weighted Ensemble 결과 보고서

생성 시각: 2026-07-09 11:40:56 UTC

## 모델 Run 설명

- 모델명: `LightGBM Weighted Ensemble`
- 모델 버전: `lightgbm_weighted_ensemble_v1`
- Run ID: `lightgbm_weighted_ensemble`
- 생성 시각: 2026-07-09 11:40:56 UTC

이 run은 기존 LightGBM 계열 run들의 validation 예측값을 사용해 그룹별 weighted ensemble을 만든 제출용 run입니다.

기본 구조:
- 새 LightGBM 모델을 다시 학습하지 않고, 이미 생성된 후보 run의 validation/test 예측값을 조합합니다.
- 후보 run은 `lightgbm_initial`, `lightgbm_wind_features`, `lightgbm_high_wind_features`, `lightgbm_disagreement_features`입니다.
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3` 각각 독립적으로 weight를 최적화합니다.
- weight는 non-negative이고 그룹별 합이 1이 되는 convex ensemble입니다.

Weight 최적화 방식:
- 2024 holdout validation prediction을 기준으로 DACON 로컬 평가 산식의 group score를 직접 최대화했습니다.
- 먼저 0.01 단위 simplex grid search를 수행하고, 해당 best weight 주변에서 고정 seed random refinement를 추가로 수행했습니다.
- 같은 score에서는 validation MAE가 더 낮은 weight를 선택했습니다.
- 최종 test 제출 예측에는 validation에서 선택된 그룹별 weight를 그대로 적용했습니다.

최종 validation 요약:
- 평균 MAE: `2087.980`
- 평균 local validation score: `0.602449`

그룹별 최종 weight:

| target | disagreement_features | high_wind_features | initial | wind_features |
| --- | --- | --- | --- | --- |
| kpx_group_1 | 0.0050 | 0.9551 | 0.0400 | 0.0000 |
| kpx_group_2 | 0.1782 | 0.7379 | 0.0799 | 0.0040 |
| kpx_group_3 | 0.0403 | 0.3714 | 0.5578 | 0.0305 |

후보 run 평균 validation 성능:

| candidate | mean_mae | mean_score |
| --- | --- | --- |
| high_wind_features | 2100.59038 | 0.59949 |
| disagreement_features | 2099.38706 | 0.59644 |
| initial | 2114.83375 | 0.59563 |
| wind_features | 2111.07227 | 0.59447 |

Ensemble 그룹별 validation 성능:

| target | mae | official_one_minus_nmae | official_ficr | official_score |
| --- | --- | --- | --- | --- |
| kpx_group_1 | 2081.97094 | 0.87638 | 0.33522 | 0.60580 |
| kpx_group_2 | 2036.39343 | 0.87800 | 0.42031 | 0.64916 |
| kpx_group_3 | 2145.57417 | 0.84758 | 0.25720 | 0.55239 |

생성 산출물:
- 제출 파일: `open/lightgbm_weighted_ensemble_submit.csv`
- 모델/메타 디렉터리: `open/lightgbm_weighted_ensemble_models`
- weight 파일: `open/lightgbm_weighted_ensemble_models/weights.csv`
- 후보 run metric 요약: `open/lightgbm_weighted_ensemble_models/source_run_metrics.csv`
- validation metrics: `open/lightgbm_weighted_ensemble_models/validation_metrics.csv`
- validation residuals: `open/lightgbm_weighted_ensemble_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/lightgbm_weighted_ensemble_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 188992.49 MWh
- 최대 전체 발전량 시간: 2025-11-30 21:00:00 (59120.94 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86732 |
| Local validation FiCR | 0.33758 |
| Local validation Score | 0.60245 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7379.73 | 20755.32 | 64646.47 | 34.17% |
| kpx_group_2 | 7924.87 | 20740.69 | 69421.87 | 36.69% |
| kpx_group_3 | 6269.88 | 19239.19 | 54924.15 | 29.86% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2081.971 | 3088.286 | 0.12362 | 0.87638 | 0.33522 |
| kpx_group_2 | 4977 | 2036.393 | 3077.592 | 0.12200 | 0.87800 | 0.42031 |
| kpx_group_3 | 4567 | 2145.574 | 3225.838 | 0.15242 | 0.84758 | 0.25720 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -83.827 | 2081.971 | 4950.202 | 0.09639 | 4962 | 3803 |
| kpx_group_2 | 337.825 | 2036.393 | 4913.146 | 0.09428 | 5369 | 3394 |
| kpx_group_3 | -208.519 | 2145.574 | 5846.290 | 0.10217 | 5366 | 3410 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 17845.42 | 17816.49 | 17816.49 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 17665.93 | 17564.69 | 17564.69 |
| 2024-01-22 12:00:00 | kpx_group_2 | 0.00 | 17523.61 | 17523.61 | 17523.61 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 17466.24 | 17422.85 | 17422.85 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 17378.29 | 17378.29 | 17378.29 |
| 2024-01-22 13:00:00 | kpx_group_2 | 0.00 | 17348.51 | 17348.51 | 17348.51 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 17521.53 | 17347.98 | 17347.98 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 17337.40 | 17279.54 | 17279.54 |
