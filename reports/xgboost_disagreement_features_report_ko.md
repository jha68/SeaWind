# XGBoost Disagreement Features 결과 보고서

생성 시각: 2026-07-10 04:44:25 UTC

## 모델 Run 설명

- 모델명: `XGBoost`
- 모델 버전: `xgboost_disagreement_features_v1`
- Run ID: `xgboost_disagreement_features`
- 생성 시각: 2026-07-10 04:44:25 UTC

이 run은 `lightgbm_disagreement_features`와 같은 LDAPS-GFS 예보 불일치 feature set을 사용하되, 모델만 순수 XGBoost 회귀 모델로 바꾼 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 XGBoost 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 기존 LightGBM run들과 동일합니다.
- target은 발전량 원값 kWh입니다.

사용 feature:
- `lightgbm_disagreement_features`에서 만든 LDAPS/GFS 기본 예보 feature와 LDAPS-GFS 예보 불일치 feature를 그대로 사용합니다.
- LDAPS 50m와 GFS 100m 기준 풍속 차이, 풍속 ratio, U/V vector diff, 풍향 차이, forecast_disagreement_index, high/extreme disagreement month interaction이 포함됩니다.

실험 의도:
- LDAPS-GFS disagreement feature를 XGBoost의 histogram tree learner와 MAE objective가 어떻게 활용하는지 확인합니다.
- 단독 XGBoost 성능뿐 아니라 이후 weighted ensemble 후보로 쓸 validation/test 예측값을 생성합니다.

생성 산출물:
- 제출 파일: `open/xgboost_disagreement_features_submit.csv`
- 모델 디렉터리: `open/xgboost_disagreement_features_models`
- validation metrics: `open/xgboost_disagreement_features_models/validation_metrics.csv`
- validation residuals: `open/xgboost_disagreement_features_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/xgboost_disagreement_features_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 184826.56 MWh
- 최대 전체 발전량 시간: 2025-02-25 07:00:00 (59565.93 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86672 |
| Local validation FiCR | 0.33311 |
| Local validation Score | 0.59991 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7214.62 | 20916.79 | 63200.04 | 33.40% |
| kpx_group_2 | 7744.70 | 21160.99 | 67843.59 | 35.86% |
| kpx_group_3 | 6139.61 | 19052.40 | 53782.94 | 29.24% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2018.035 | 3070.042 | 0.12529 | 0.87471 | 0.33060 |
| kpx_group_2 | 4977 | 1993.296 | 3120.370 | 0.12647 | 0.87353 | 0.40938 |
| kpx_group_3 | 4567 | 2019.975 | 3098.428 | 0.14810 | 0.85190 | 0.25935 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -329.608 | 2018.035 | 4973.760 | 0.09343 | 4442 | 4241 |
| kpx_group_2 | 109.512 | 1993.296 | 4983.941 | 0.09228 | 4911 | 3768 |
| kpx_group_3 | -404.139 | 2019.975 | 5560.961 | 0.09619 | 4805 | 3890 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18810.55 | 18781.62 | 18781.62 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18497.74 | 18497.74 | 18497.74 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 18745.11 | 18412.46 | 18412.46 |
| 2024-01-24 05:00:00 | kpx_group_2 | 2068.23 | 20282.75 | 18214.51 | 18214.51 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18188.84 | 18087.59 | 18087.59 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18252.60 | 18079.04 | 18079.04 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 17862.68 | 17804.83 | 17804.83 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 18006.07 | 17673.42 | 17673.42 |
