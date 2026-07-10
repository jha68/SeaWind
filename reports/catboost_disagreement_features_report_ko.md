# CatBoost Disagreement Features 결과 보고서

생성 시각: 2026-07-10 04:39:09 UTC

## 모델 Run 설명

- 모델명: `CatBoost`
- 모델 버전: `catboost_disagreement_features_v1`
- Run ID: `catboost_disagreement_features`
- 생성 시각: 2026-07-10 04:39:09 UTC

이 run은 `lightgbm_disagreement_features`와 같은 LDAPS-GFS 예보 불일치 feature set을 사용하되, 모델만 순수 CatBoost 회귀 모델로 바꾼 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 CatBoost 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 기존 LightGBM run들과 동일합니다.
- target은 발전량 원값 kWh입니다.

사용 feature:
- `lightgbm_disagreement_features`에서 만든 LDAPS/GFS 기본 예보 feature와 LDAPS-GFS 예보 불일치 feature를 그대로 사용합니다.
- LDAPS 50m와 GFS 100m 기준 풍속 차이, 풍속 ratio, U/V vector diff, 풍향 차이, forecast_disagreement_index, high/extreme disagreement month interaction이 포함됩니다.

실험 의도:
- LDAPS-GFS disagreement feature를 CatBoost가 어떻게 활용하는지 확인합니다.
- 단독 CatBoost 성능뿐 아니라 이후 weighted ensemble 후보로 쓸 validation/test 예측값을 생성합니다.

생성 산출물:
- 제출 파일: `open/catboost_disagreement_features_submit.csv`
- 모델 디렉터리: `open/catboost_disagreement_features_models`
- validation metrics: `open/catboost_disagreement_features_models/validation_metrics.csv`
- validation residuals: `open/catboost_disagreement_features_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/catboost_disagreement_features_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 186689.05 MWh
- 최대 전체 발전량 시간: 2025-02-25 07:00:00 (59338.33 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86713 |
| Local validation FiCR | 0.34205 |
| Local validation Score | 0.60459 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7234.23 | 20727.63 | 63371.83 | 33.49% |
| kpx_group_2 | 7763.55 | 21521.00 | 68008.68 | 35.94% |
| kpx_group_3 | 6313.76 | 18910.15 | 55308.53 | 30.07% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2029.671 | 3114.178 | 0.12634 | 0.87366 | 0.33650 |
| kpx_group_2 | 4977 | 1979.848 | 3115.817 | 0.12660 | 0.87340 | 0.41626 |
| kpx_group_3 | 4567 | 1992.032 | 3087.622 | 0.14566 | 0.85434 | 0.27339 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -287.577 | 2029.671 | 5034.072 | 0.09397 | 4382 | 4246 |
| kpx_group_2 | 125.502 | 1979.848 | 4956.250 | 0.09166 | 4786 | 3804 |
| kpx_group_3 | -260.496 | 1992.032 | 5452.158 | 0.09486 | 4557 | 4022 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 08:00:00 | kpx_group_1 | 0.00 | 18913.07 | 18913.07 | 18913.07 |
| 2024-01-23 07:00:00 | kpx_group_1 | 0.00 | 18877.93 | 18877.93 | 18877.93 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 18686.98 | 18686.98 | 18686.98 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 18840.68 | 18508.02 | 18508.02 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18290.34 | 18261.41 | 18261.41 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 18533.59 | 18200.94 | 18200.94 |
| 2024-01-23 09:00:00 | kpx_group_1 | 0.00 | 18178.95 | 18178.95 | 18178.95 |
| 2024-01-24 06:00:00 | kpx_group_1 | 0.00 | 18042.35 | 18042.35 | 18042.35 |
