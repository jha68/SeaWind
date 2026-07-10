# GBDT Weighted Ensemble 결과 보고서

생성 시각: 2026-07-10 05:15:44 UTC

## 모델 Run 설명

- 모델명: `GBDT Weighted Ensemble`
- 모델 버전: `gbdt_weighted_ensemble_v1`
- Run ID: `gbdt_weighted_ensemble`
- 생성 시각: 2026-07-10 05:15:44 UTC

이 run은 현재 생성되어 있는 GBDT 계열 prediction run을 모두 후보로 올린 그룹별 weighted ensemble입니다.

후보 run:
- `lightgbm_initial` as `lightgbm_initial`
- `lightgbm_time_features` as `lightgbm_time_features`
- `lightgbm_wind_features` as `lightgbm_wind_features`
- `lightgbm_high_wind_features` as `lightgbm_high_wind_features`
- `lightgbm_disagreement_features` as `lightgbm_disagreement_features`
- `lightgbm_regime` as `lightgbm_regime`
- `gbdt_ensemble` as `gbdt_ensemble`
- `catboost_wind_features` as `catboost_wind_features`
- `catboost_high_wind_features` as `catboost_high_wind_features`
- `catboost_disagreement_features` as `catboost_disagreement_features`
- `xgboost_wind_features` as `xgboost_wind_features`
- `xgboost_high_wind_features` as `xgboost_high_wind_features`
- `xgboost_disagreement_features` as `xgboost_disagreement_features`
- `lightgbm_weighted_ensemble` as `lightgbm_weighted_ensemble`
- `catboost_weighted_ensemble` as `catboost_weighted_ensemble`
- `xgboost_weighted_ensemble` as `xgboost_weighted_ensemble`

기본 구조:
- 새 모델을 다시 학습하지 않고, 각 후보 run의 2024 validation prediction과 2025 test prediction을 조합합니다.
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3` 각각 독립적으로 non-negative, sum=1 weight를 최적화합니다.
- 기존 weighted ensemble 후보도 포함했습니다. 이는 중복 후보이지만 one-hot baseline 역할을 하므로 기존 최고 후보보다 validation 성능이 나빠지지 않도록 합니다.

Weight 최적화 방식:
- 2024 holdout validation prediction을 기준으로 DACON local group score를 직접 최대화했습니다.
- 후보가 16개라 full simplex grid는 쓰지 않았고, one-hot, score prior, top 후보 균등 평균, pair sweep, top triple sparse grid, random Dirichlet, best 주변 refinement, coordinate sweep을 사용했습니다.
- 같은 score에서는 validation MAE가 더 낮은 weight를 선택했습니다.
- 최종 test 제출 예측에는 validation에서 선택된 그룹별 weight를 그대로 적용했습니다.

최종 validation 요약:
- 평균 MAE: `1980.483`
- 평균 local validation score: `0.609934`

그룹별 최종 weight:

| target | catboost_disagreement_features | catboost_high_wind_features | catboost_weighted_ensemble | catboost_wind_features | gbdt_ensemble | lightgbm_disagreement_features | lightgbm_high_wind_features | lightgbm_initial | lightgbm_regime | lightgbm_time_features | lightgbm_weighted_ensemble | lightgbm_wind_features | xgboost_disagreement_features | xgboost_high_wind_features | xgboost_weighted_ensemble | xgboost_wind_features |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kpx_group_1 | 0.2543 | 0.0000 | 0.5825 | 0.0041 | 0.0000 | 0.0067 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1491 | 0.0003 | 0.0000 | 0.0000 | 0.0030 | 0.0000 |
| kpx_group_2 | 0.0006 | 0.0000 | 0.7009 | 0.0000 | 0.0001 | 0.0001 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0018 | 0.0867 | 0.2097 |
| kpx_group_3 | 0.2981 | 0.0000 | 0.0000 | 0.5760 | 0.0000 | 0.0002 | 0.0001 | 0.0084 | 0.0001 | 0.0030 | 0.0000 | 0.0001 | 0.0000 | 0.1030 | 0.0110 | 0.0000 |

후보 run 평균 validation 성능:

| candidate | mean_mae | mean_score |
| --- | --- | --- |
| catboost_weighted_ensemble | 1991.59885 | 0.60811 |
| xgboost_weighted_ensemble | 2026.93040 | 0.60594 |
| catboost_disagreement_features | 2000.51708 | 0.60459 |
| catboost_high_wind_features | 1989.99831 | 0.60390 |
| xgboost_wind_features | 2000.30544 | 0.60292 |
| catboost_wind_features | 1991.56015 | 0.60253 |
| lightgbm_weighted_ensemble | 2087.97951 | 0.60245 |
| xgboost_high_wind_features | 2013.14993 | 0.60225 |
| xgboost_disagreement_features | 2010.43519 | 0.59991 |
| lightgbm_high_wind_features | 2100.59038 | 0.59949 |
| lightgbm_disagreement_features | 2099.38706 | 0.59644 |
| lightgbm_initial | 2114.83375 | 0.59563 |
| lightgbm_wind_features | 2111.07227 | 0.59447 |
| lightgbm_time_features | 2134.25331 | 0.59237 |
| lightgbm_regime | 3794.92270 | 0.46910 |
| gbdt_ensemble | 3947.37726 | 0.46851 |

Ensemble 그룹별 validation 성능:

| target | mae | official_one_minus_nmae | official_ficr | official_score |
| --- | --- | --- | --- | --- |
| kpx_group_1 | 2018.04769 | 0.87700 | 0.34073 | 0.60886 |
| kpx_group_2 | 1962.04581 | 0.87814 | 0.42912 | 0.65363 |
| kpx_group_3 | 1961.35684 | 0.85596 | 0.27865 | 0.56731 |

생성 산출물:
- 제출 파일: `open/gbdt_weighted_ensemble_submit.csv`
- 모델/메타 디렉터리: `open/gbdt_weighted_ensemble_models`
- weight 파일: `open/gbdt_weighted_ensemble_models/weights.csv`
- 후보 run metric 요약: `open/gbdt_weighted_ensemble_models/source_run_metrics.csv`
- validation metrics: `open/gbdt_weighted_ensemble_models/validation_metrics.csv`
- validation residuals: `open/gbdt_weighted_ensemble_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/gbdt_weighted_ensemble_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 187745.38 MWh
- 최대 전체 발전량 시간: 2025-02-25 07:00:00 (58964.43 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.87037 |
| Local validation FiCR | 0.34950 |
| Local validation Score | 0.60993 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7305.31 | 20456.68 | 63994.52 | 33.82% |
| kpx_group_2 | 7831.67 | 21024.68 | 68605.47 | 36.26% |
| kpx_group_3 | 6295.14 | 19048.99 | 55145.38 | 29.98% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2018.048 | 3047.263 | 0.12300 | 0.87700 | 0.34073 |
| kpx_group_2 | 4977 | 1962.046 | 3040.179 | 0.12186 | 0.87814 | 0.42912 |
| kpx_group_3 | 4567 | 1961.357 | 3030.681 | 0.14404 | 0.85596 | 0.27865 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -185.050 | 2018.048 | 4884.886 | 0.09343 | 4781 | 3992 |
| kpx_group_2 | 215.915 | 1962.046 | 4812.572 | 0.09084 | 5229 | 3549 |
| kpx_group_3 | -283.194 | 1961.357 | 5386.024 | 0.09340 | 4834 | 3944 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18160.94 | 18132.02 | 18132.02 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 17961.67 | 17860.43 | 17860.43 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 17681.30 | 17681.30 | 17681.30 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 17660.52 | 17660.52 | 17660.52 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 17939.95 | 17607.30 | 17607.30 |
| 2024-01-23 08:00:00 | kpx_group_1 | 0.00 | 17523.25 | 17523.25 | 17523.25 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 17682.47 | 17508.91 | 17508.91 |
| 2024-01-24 06:00:00 | kpx_group_1 | 0.00 | 17239.41 | 17239.41 | 17239.41 |
