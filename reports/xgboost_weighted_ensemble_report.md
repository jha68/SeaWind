# XGBoost Weighted Ensemble 결과 보고서

생성 시각: 2026-07-09 12:07:33 UTC

## 모델 Run 설명

- 모델명: `XGBoost Weighted Ensemble`
- 모델 버전: `xgboost_weighted_ensemble_v1`
- Run ID: `xgboost_weighted_ensemble`
- 생성 시각: 2026-07-09 12:07:33 UTC

이 run은 기존 `lightgbm_weighted_ensemble` 후보에 순수 XGBoost 후보를 추가한 그룹별 weighted ensemble입니다.

기본 구조:
- 후보 run은 `lightgbm_initial`, `lightgbm_wind_features`, `lightgbm_high_wind_features`, `lightgbm_disagreement_features`, `xgboost_high_wind_features`입니다.
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3` 각각 독립적으로 non-negative, sum=1 weight를 최적화합니다.
- XGBoost 후보는 `lightgbm_high_wind_features`와 같은 고풍속 feature set을 XGBRegressor로 학습한 예측값입니다.

Weight 최적화 방식:
- 2024 holdout validation prediction을 기준으로 DACON local group score를 직접 최대화했습니다.
- 기존 LightGBM weighted ensemble weight를 출발점으로 두고, XGBoost weight sweep, 0.05 coarse simplex grid, random Dirichlet 탐색, best 주변 refinement를 사용했습니다.
- 같은 score에서는 validation MAE가 더 낮은 weight를 선택했습니다.
- 최종 test 제출 예측에는 validation에서 선택된 그룹별 weight를 그대로 적용했습니다.

최종 validation 요약:
- 평균 MAE: `2026.930`
- 평균 local validation score: `0.605942`

그룹별 최종 weight:

| target | disagreement_features | high_wind_features | initial | wind_features | xgboost_high_wind |
| --- | --- | --- | --- | --- | --- |
| kpx_group_1 | 0.3237 | 0.5692 | 0.0026 | 0.0000 | 0.1045 |
| kpx_group_2 | 0.0181 | 0.2075 | 0.2131 | 0.0422 | 0.5191 |
| kpx_group_3 | 0.0002 | 0.0001 | 0.2724 | 0.0000 | 0.7274 |

후보 run 평균 validation 성능:

| candidate | mean_mae | mean_score |
| --- | --- | --- |
| xgboost_high_wind | 2013.14993 | 0.60225 |
| high_wind_features | 2100.59038 | 0.59949 |
| disagreement_features | 2099.38706 | 0.59644 |
| initial | 2114.83375 | 0.59563 |
| wind_features | 2111.07227 | 0.59447 |

Ensemble 그룹별 validation 성능:

| target | mae | official_one_minus_nmae | official_ficr | official_score |
| --- | --- | --- | --- | --- |
| kpx_group_1 | 2057.25466 | 0.87741 | 0.33577 | 0.60659 |
| kpx_group_2 | 1982.05394 | 0.87817 | 0.42479 | 0.65148 |
| kpx_group_3 | 2041.48259 | 0.85286 | 0.26666 | 0.55976 |

생성 산출물:
- 제출 파일: `open/xgboost_weighted_ensemble_submit.csv`
- 모델/메타 디렉터리: `open/xgboost_weighted_ensemble_models`
- weight 파일: `open/xgboost_weighted_ensemble_models/weights.csv`
- 후보 run metric 요약: `open/xgboost_weighted_ensemble_models/source_run_metrics.csv`
- validation metrics: `open/xgboost_weighted_ensemble_models/validation_metrics.csv`
- validation residuals: `open/xgboost_weighted_ensemble_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/xgboost_weighted_ensemble_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 187545.40 MWh
- 최대 전체 발전량 시간: 2025-11-29 22:00:00 (59256.17 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86948 |
| Local validation FiCR | 0.34241 |
| Local validation Score | 0.60594 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7358.65 | 20543.57 | 64461.81 | 34.07% |
| kpx_group_2 | 7844.63 | 20781.72 | 68718.96 | 36.32% |
| kpx_group_3 | 6206.01 | 19835.24 | 54364.63 | 29.55% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2057.255 | 3062.198 | 0.12259 | 0.87741 | 0.33577 |
| kpx_group_2 | 4977 | 1982.054 | 3045.655 | 0.12183 | 0.87817 | 0.42479 |
| kpx_group_3 | 4567 | 2041.483 | 3107.603 | 0.14714 | 0.85286 | 0.26666 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -104.343 | 2057.255 | 4894.321 | 0.09524 | 4948 | 3822 |
| kpx_group_2 | 220.533 | 1982.054 | 4886.672 | 0.09176 | 5226 | 3543 |
| kpx_group_3 | -278.345 | 2041.483 | 5553.309 | 0.09721 | 5127 | 3650 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18259.41 | 18230.48 | 18230.48 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 17904.52 | 17803.28 | 17803.28 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 17721.81 | 17721.81 | 17721.81 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 17834.14 | 17660.58 | 17660.58 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 17416.13 | 17416.13 | 17416.13 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 17453.03 | 17409.64 | 17409.64 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 17318.21 | 17318.21 | 17318.21 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 17283.07 | 17225.22 | 17225.22 |
