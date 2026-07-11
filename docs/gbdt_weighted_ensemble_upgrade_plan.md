# GBDT Weighted Ensemble Upgrade Plan

이 문서는 `gbdt_weighted_ensemble`의 예측 정확도와 일반화 성능을 높이기 위한 코드 수정 계획 및 실행 기록이다.

목표는 현재 대시보드의 최종 후보인 `gbdt_weighted_ensemble`을 업그레이드하는 것이다. 따라서 이 ensemble에 들어가지 않는 데이터 분석 run이나 독립 분석 스크립트는 수정 범위에 넣지 않는다.

## 현재 기준

현재 최종 run:

- run id: `gbdt_weighted_ensemble`
- script: `train_gbdt_weighted_ensemble.py`
- 제출 파일: `open/gbdt_weighted_ensemble_submit.csv`
- validation score: 평균 local score `0.609934`
- validation MAE: 평균 `1980.483`

## 단계적 실행 원칙

이 계획은 한 번에 실행하지 않는다. 변경 범위가 크기 때문에 한 번에 진행하면 성능 변화 원인을 분리하기 어렵고, validation 과적합 여부도 판단하기 어렵다.

권장 실행 단위:

| 단계 | 목적 | 산출물 | 다음 단계 진입 조건 |
|---:|---|---|---|
| 1 | rolling validation 체계 정의와 현재 후보 감사 | `validation_gbdt_v2.py`, `gbdt_validation_audit` dashboard run | 어떤 fold가 아직 OOF 미생성인지 명확히 확인 |
| 2 | 공통 feature builder 작성 | `features_gbdt_v2.py` | 기존 feature 재현 + spatial feature smoke test 통과 |
| 3 | 최소 atomic 후보 재학습 | LightGBM/CatBoost/XGBoost spatial 후보 각 1개 이상 | OOF robust score가 기존 후보와 경쟁 가능 |
| 4 | feature family 확장 | high-wind/disagreement/objective 후보 | fold별 score 표준편차가 과도하게 증가하지 않음 |
| 5 | atomic-only robust ensemble 생성 | `gbdt_weighted_ensemble_v2` | OOF robust score와 group 3 score 모두 개선 또는 유지 |

현재 진행 상태:

- 1단계 완료: rolling fold 정의와 현재 `gbdt_weighted_ensemble` 후보 16개의 validation prediction 감사
- 2단계 완료: `features_gbdt_v2.py` 공통 feature builder와 smoke test 작성
- 3단계 완료: 최소 atomic 후보 `lgb_spatial_l1_v2`, `cat_spatial_mae_v2`, `xgb_spatial_abs_v2` 학습
- 3.5단계 완료: feature builder hardening gate 통과
- 4단계 완료: LightGBM/CatBoost/XGBoost high-wind, disagreement, objective 후보 확장
- 4.5단계 완료: clipping 정책 감사 완료. 개선 폭이 미미해 기본 `capacity` clipping 유지
- 5단계 완료: `gbdt_weighted_ensemble_v2` 생성 및 dashboard 등록

최종 v2 산출물:

- 제출 파일: `open/gbdt_weighted_ensemble_v2_submit.csv`
- run id: `gbdt_weighted_ensemble_v2`
- 평균 OOF robust score: `0.583482`
- 평균 OOF official score: `0.591796`
- 평균 OOF MAE: `2108.474` kWh
- target별 max weight: group1 `0.502562`, group2 `0.587080`, group3 `0.640492`
- target별 non-zero candidate 수: group1 `4`, group2 `5`, group3 `5`

## 추가 지적사항 반영 기준

2026-07-10 기준으로 추가 검토한 feature builder 지적사항은 아래 기준으로 나눈다.

남은 단계에 바로 포함할 항목:

- 앞으로 생성할 Phase 4 후보에는 `limit_direction="both"` 보간을 사용하지 않는다.
- raw `direction_degrees`에 mean/std/min/max/p10/p90를 직접 적용하지 않는다.
- `speed_check`처럼 원본 wind speed와 100% 동일한 검증용 feature는 모델 feature로 넣지 않는다.
- `add_generic_aliases()`처럼 기존 컬럼을 그대로 복제하는 alias feature는 새 후보에서 제외한다.
- target별 독립 모델에서는 `group_id`, `group_capacity`처럼 모든 row에서 상수인 feature를 제외한다.
- `forecast_horizon_h`는 6개 통계로 복제하지 않고 단일 시간 feature로 유지한다.
- distance-weighted aggregation은 NaN grid를 제외하고 column별 유효 weight를 재정규화한다.
- target별 feature schema를 각각 저장한다.
- smoke/audit gate에 exact duplicate, constant feature, inf, train/test schema, high-wind NaN 보존 검사를 추가한다.

추후 개선점으로만 남길 항목:

- 이미 완료된 Phase 3 최소 후보 3개를 hardened feature builder로 다시 학습한다.
  - 이유: 기존 산출물을 폐기하고 Phase 3을 되돌리는 작업이다.
- native NaN, forward-only interpolation, forecast-cycle 제한 interpolation을 전체 후보군에서 비교한다.
  - 이유: 후보 수와 학습 시간이 크게 늘어난다.
- `spatial_core`, `spatial_full`, `highwind`, `disagreement` bundle을 완전히 분리해 모든 family/model 조합을 다시 학습한다.
  - 이유: 좋은 실험이지만 후보 수가 크게 늘어난다.
- exact duplicate count를 무조건 0으로 강제하기 전에 whitelist 설계를 정교화한다.
  - 이유: 일부 의도적 비교 feature가 생길 수 있어 hard fail 조건은 별도 설계가 필요하다.
- 상수 feature 제거 정책을 shared model까지 포함해 전역 규칙으로 만든다.
  - 이유: target별 독립 모델에서는 제거가 맞지만, shared model에서는 `group_id`, `group_capacity`가 의미를 가질 수 있다.

현재 `gbdt_weighted_ensemble` 후보는 아래 16개다.

| candidate label | source run id | source script | 현재 처리 계획 |
|---|---|---|---|
| `lightgbm_initial` | `lightgbm_initial` | `train_lightgbm.py` | v2 atomic LightGBM baseline으로 재생성 |
| `lightgbm_time_features` | `lightgbm_time_features` | `train_lightgbm_time_features.py` | v2 feature bundle에 시간 feature를 기본 포함하므로 별도 후보로는 통합 |
| `lightgbm_wind_features` | `lightgbm_wind_features` | `train_lightgbm_wind_features.py` | v2 wind/spatial LightGBM 후보로 재생성 |
| `lightgbm_high_wind_features` | `lightgbm_high_wind_features` | `train_lightgbm_high_wind_features.py` | high-wind feature 정리 후 재생성 |
| `lightgbm_disagreement_features` | `lightgbm_disagreement_features` | `train_lightgbm_disagreement_features.py` | disagreement feature 정리 후 재생성 |
| `lightgbm_regime` | `lightgbm_regime` | `train_lightgbm_regime.py` | SCADA regime 후보로 유지하되 CV gate 통과 시에만 ensemble 후보 포함 |
| `gbdt_ensemble` | `gbdt_ensemble` | `train_gbdt_ensemble.py` | 현재 성능 낮음. v2 shared/capacity-factor 후보로 재설계하거나 candidate 제외 |
| `catboost_wind_features` | `catboost_wind_features` | `train_catboost_wind_features.py` | v2 wind/spatial CatBoost 후보로 재생성 |
| `catboost_high_wind_features` | `catboost_high_wind_features` | `train_catboost_high_wind_features.py` | high-wind feature 정리 후 재생성 |
| `catboost_disagreement_features` | `catboost_disagreement_features` | `train_catboost_disagreement_features.py` | disagreement feature 정리 후 재생성 |
| `xgboost_wind_features` | `xgboost_wind_features` | `train_xgboost_wind_features.py` | v2 wind/spatial XGBoost 후보로 재생성 |
| `xgboost_high_wind_features` | `xgboost_high_wind_features` | `train_xgboost_high_wind_features.py` | high-wind feature 정리 후 재생성 |
| `xgboost_disagreement_features` | `xgboost_disagreement_features` | `train_xgboost_disagreement_features.py` | disagreement feature 정리 후 재생성 |
| `lightgbm_weighted_ensemble` | `lightgbm_weighted_ensemble` | `train_lightgbm_weighted_ensemble.py` | v2 최종 후보에서는 제거. baseline 비교용으로만 유지 |
| `catboost_weighted_ensemble` | `catboost_weighted_ensemble` | `train_catboost_weighted_ensemble.py` | v2 최종 후보에서는 제거. baseline 비교용으로만 유지 |
| `xgboost_weighted_ensemble` | `xgboost_weighted_ensemble` | `train_xgboost_weighted_ensemble.py` | v2 최종 후보에서는 제거. baseline 비교용으로만 유지 |

기존 weighted ensemble 3개는 현재 `gbdt_weighted_ensemble`에서 높은 weight를 받았지만, 수학적으로는 base prediction의 선형결합이다. underlying base predictions가 모두 후보에 있으면 ensemble 후보를 다시 넣어도 prediction space는 넓어지지 않고, weight 탐색 차원만 늘어난다. v2에서는 원자적인 base model만 후보로 두고 기존 weighted ensemble은 비교 baseline으로만 사용한다.

## 핵심 문제

우선순위는 아래 순서다.

| 순위 | 문제 | 영향 |
|---:|---|---|
| 1 | LDAPS 16개/GFS 9개 격자를 단순 평균해 공간정보 손실 | 모델 자체 성능 병목 |
| 2 | 2024 validation을 feature 선택, early stopping, ensemble weight에 반복 사용 | validation 과적합 위험 |
| 3 | objective, sample weight, official metric 불일치 | 학습 방향 불일치 |
| 4 | ensemble weight를 단일 validation score에 강하게 최적화 | 리더보드 일반화 악화 가능 |
| 5 | group 1/2/3에 같은 feature와 hyperparameter 사용 | 특히 group 3 과적합 위험 |
| 6 | high-wind feature 중 count/ratio/alias 중복 과다 | feature sampling bias와 과적합 |
| 7 | validation feature까지 포함한 imputer fitting | 약한 시간 누수 |
| 8 | 결측 풍속이 high-wind flag 0으로 변환 | 특정 test 결측 시점 오판 |
| 9 | validation best_iteration을 final train에 그대로 사용 | 최종 tree 수 불일치 |
| 10 | group 3 clip 상한 21,000 고정 | 상단 구간 일부 손실 가능 |

## 수정 원칙

1. 기존 run을 덮어쓰기보다 v2 산출물을 만든다.
   - 기존 결과 재현성을 지키기 위해 기존 `*_submit.csv`, `*_models/`는 보존한다.
   - 새 run id는 우선 `gbdt_weighted_ensemble_v2` 또는 `gbdt_weighted_ensemble_spatial_cv`로 둔다.
   - 검증 후 최종 제출 후보로 승격할 때만 기존 `gbdt_weighted_ensemble` 이름을 대체한다.

2. `gbdt_weighted_ensemble`에 직접 연결되는 후보만 다룬다.
   - 데이터 분석 run, SCADA 분석 view, dashboard UI 개선은 범위 밖이다.
   - 단, 새 prediction run을 dashboard에 등록하는 데 필요한 report 생성은 포함한다.

3. 단일 2024 validation score를 최적화 대상으로 삼지 않는다.
   - rolling time CV의 OOF prediction으로 모델 선택과 ensemble weight를 결정한다.
   - 최종 보고서에는 fold별 score, 평균, 표준편차를 함께 기록한다.

4. feature 생성은 공통 모듈로 통일한다.
   - 지금은 LightGBM/CatBoost/XGBoost script마다 feature 생성 로직이 복제되어 있다.
   - v2에서는 `features_gbdt_v2.py`를 만들고 모든 atomic candidate가 같은 feature generator를 사용한다.

## 구현 대상 파일 계획

새로 만들 파일:

- `features_gbdt_v2.py`
  - weather loading, spatial aggregation, feature pruning, high-wind/disagreement feature 생성 담당
- `validation_gbdt_v2.py`
  - rolling fold 생성, official metric, OOF 저장 helper 담당
- `train_gbdt_candidates_v2.py`
  - LightGBM/CatBoost/XGBoost atomic 후보들을 같은 CV 체계로 학습하고 OOF/test prediction 저장
- `train_gbdt_weighted_ensemble_v2.py`
  - atomic 후보들의 OOF/test prediction을 사용해 robust weighted ensemble 생성

수정 가능성이 있는 기존 파일:

- `docs/dashboard_usage.md`
  - v2 run 재생성 명령 추가
- `report_results.py`
  - 필요 시 v2 fold summary를 report에 표시할 수 있게 확장

되도록 수정하지 않을 파일:

- 기존 `train_lightgbm*.py`, `train_catboost*.py`, `train_xgboost*.py`
  - 기존 run 재현용으로 유지
  - v2 후보는 새 orchestration script에서 생성

## Phase 1. Rolling validation / OOF 체계 구축

파일: `validation_gbdt_v2.py`

### 1.1 문제

현재는 `2024` 하나를 아래에 반복 사용한다.

- early stopping
- feature 선택
- model 비교
- CatBoost/XGBoost 비교
- final ensemble weight 탐색
- 최종 성능 보고

이 구조는 validation 과적합 위험이 크다.

### 1.2 fold 설계

group 1/2:

| fold | train | valid |
|---|---|---|
| G12-F1 | 2022-01-01 ~ 2022-12-31 | 2023-01-01 ~ 2023-06-30 |
| G12-F2 | 2022-01-01 ~ 2023-06-30 | 2023-07-01 ~ 2023-12-31 |
| G12-F3 | 2022-01-01 ~ 2023-12-31 | 2024-01-01 ~ 2024-12-31 |

group 3:

| fold | train | valid |
|---|---|---|
| G3-F1 | 2023-01-01 ~ 2023-06-30 | 2023-07-01 ~ 2023-12-31 |
| G3-F2 | 2023-01-01 ~ 2023-12-31 | 2024-01-01 ~ 2024-06-30 |
| G3-F3 | 2023-01-01 ~ 2024-06-30 | 2024-07-01 ~ 2024-12-31 |

주의:

- 각 fold는 target별 label notna mask를 따로 적용한다.
- group 3은 2022 label이 없으므로 fold를 group 1/2와 다르게 둔다.
- Phase 4 후보들이 이미 이 schema로 학습되어 있으므로 Phase 5까지는 3-fold로 마무리한다.
- 현재 fold schema version은 `rolling_3fold_v1`이다.

### 1.3 1단계 감사 산출물

현재 1단계에서는 새 모델을 재학습하지 않고, 현재 저장된 16개 `gbdt_weighted_ensemble` 후보의 validation prediction을 새 fold 관점에서 감사한다.

산출물:

- `validation_gbdt_v2.py`
- `analyze_gbdt_validation_audit.py`
- `reports/analysis_runs/gbdt_validation_audit.json`
- `reports/analysis_runs/gbdt_validation_audit_fold_plan.csv`
- `reports/analysis_runs/gbdt_validation_audit_window_metrics.csv`
- `reports/analysis_runs/gbdt_validation_audit_candidate_summary.csv`
- `reports/gbdt_validation_audit_report_ko.md`

현재 한계:

- 기존 후보들은 2024 validation prediction만 저장되어 있다.
- group 1/2의 2023 H1/H2, group 3의 2023 H2는 기존 2024 validation prediction만으로는 채울 수 없다.
- 따라서 이번 1단계 dashboard run은 최종 모델 선택이 아니라, 어떤 fold가 재학습을 통해 채워져야 하는지 보여주는 검증체계 감사다.

### 1.4 향후 OOF 저장 형식

각 atomic candidate는 아래 파일을 저장한다.

- `open/{run_id}_models/oof_predictions.csv`
- `open/{run_id}_models/fold_metrics.csv`
- `open/{run_id}_models/validation_metrics.csv`
- `open/{run_id}_models/validation_predictions.csv`
- `open/{run_id}_submit.csv`

`oof_predictions.csv` schema:

| column | 설명 |
|---|---|
| `fold_id` | fold name |
| `forecast_kst_dtm` | validation timestamp |
| `target` | kpx group |
| `actual` | actual kWh |
| `prediction` | prediction kWh |
| `residual` | prediction - actual |
| `abs_error` | absolute error |
| `error_rate` | abs_error / capacity |
| `is_official_eval` | actual >= capacity * 0.10 |

### 1.5 metric

기존 official metric 유지:

```python
valid = actual >= capacity * 0.10
nmae = mean(abs(pred - actual) / capacity)
ficr = earned_settlement / max_settlement
score = 0.5 * (1 - nmae) + 0.5 * ficr
```

추가로 fold 안정성 metric:

```python
robust_score = mean(fold_score) - 0.3 * std(fold_score)
```

model selection과 ensemble weight selection은 `robust_score` 기준으로 한다.

## Phase 2. 공통 feature builder 작성

파일: `features_gbdt_v2.py`

### 2.1 입력 데이터 로딩

필요 데이터:

- `open/train/gfs_train.csv`
- `open/train/ldaps_train.csv`
- `open/train/train_labels.csv`
- `open/test/gfs_test.csv`
- `open/test/ldaps_test.csv`
- `open/sample_submission.csv`
- `open/info.xlsx`

함수 계획:

```python
def load_raw_data(data_dir: Path = Path("open")) -> RawData:
    ...
```

`RawData`에는 train/test weather, labels, sample submission, info metadata를 포함한다.

### 2.2 제거할 feature

모든 v2 candidate에서 제거:

- `ldaps_surface_0_lsm_*`
  - train 전부 1, test도 결측 제외 전부 1
  - 정보량 0
- raw datetime/string columns
  - `forecast_kst_dtm`
  - `data_available_kst_dtm`
- raw coordinate columns
  - `latitude`
  - `longitude`
- raw `grid_id`
  - pivot/aggregation 후에는 컬럼명 또는 distance aggregation으로만 반영

ablation 후보:

- `ldaps_surface_0_h_*`
  - 단순 전체 평균 feature에서는 제거
  - 단, grid-level nearest/distance feature에서는 지형 proxy로 별도 실험 가능
- GFS `planetaryBoundaryLayer_0_VRATE`
- 500 hPa temperature/geopotential
- 상층운, 복사, sparse precipitation/snow 계열

### 2.3 시간 feature

모든 atomic 후보에 기본 포함:

- `hour`
- `month`
- `dayofyear`
- `dayofweek`
- `season`
- `is_winter`
- `is_daytime_10_19`
- `hour_sin`, `hour_cos`
- `month_sin`, `month_cos`
- `doy_sin`, `doy_cos`

`forecast_lead_hours = forecast_kst_dtm - data_available_kst_dtm`는 raw datetime 대신 숫자 feature로만 남긴다.

### 2.4 공간 aggregation 개선

기존 문제:

```python
df.groupby("forecast_kst_dtm")[value_cols].mean()
```

이 방식은 모든 격자 위치 차이를 제거한다.

v2에서는 아래 4종류를 병행한다.

1. 전체 격자 통계
   - mean
   - std
   - min
   - max
   - p10
   - p90

2. group별 nearest grid feature
   - `group_1_nearest1_*`
   - `group_1_nearest3_mean_*`
   - `group_1_nearest4_mean_*`
   - group 2, 3도 동일

3. 터빈 좌표 기반 inverse-distance weighted aggregation
   - info.xlsx에서 group별 turbine coordinate를 읽는다.
   - weather grid latitude/longitude와 거리 계산.
   - 각 group별 터빈 centroid 또는 터빈별 평균 distance를 기준으로 weight 계산.

4. 공간 spread/gradient
   - nearest grid value - all-grid mean
   - nearest max - nearest min
   - p90 - p10
   - nearest1 - nearest2

주요 대상 변수:

- GFS 100m U/V, ws100, wd100 sin/cos
- GFS 80m U/V, ws80, wd80 sin/cos
- GFS gust
- GFS pressure, temperature, humidity
- LDAPS 50m U/V mid, ws50, wd50 sin/cos
- LDAPS BLH
- LDAPS/GFS 10m wind

### 2.5 풍속/풍향 feature

기본 생성:

- `ws10`, `ws80`, `ws100`, `ws50`
- `ws*_pow2`
- `ws*_pow3_clip25`
- `wd*_sin`
- `wd*_cos`
- `sector_W`
- `sector_SW`
- `sector_NW`
- `is_favorable_wind_dir`

추가할 feature:

- `gfs_shear_100_80 = ws100 - ws80`
- `gfs_shear_100_10 = ws100 - ws10`
- `gfs_shear_ratio_100_80 = ws100 / (ws80 + eps)`
- `ldaps_shear_50_10 = ws50 - ws10`
- `gust_minus_ws100`
- `gust_ratio_ws100 = gust / (ws100 + eps)`

### 2.6 LDAPS 50m component spread

추가할 feature:

```python
u50_mid = (50MUmax + 50MUmin) / 2
v50_mid = (50MVmax + 50MVmin) / 2
ws50_mid = sqrt(u50_mid**2 + v50_mid**2)

u50_range = 50MUmax - 50MUmin
v50_range = 50MVmax - 50MVmin
wind_component_spread_50 = sqrt(u50_range**2 + v50_range**2)
```

aggregation 대상:

- mean/std/max/p90
- nearest/distance-weighted mean
- group-specific nearest grid stats

### 2.7 LDAPS-GFS disagreement feature

기존 feature 유지:

- `gfs_ldaps_ws_diff_mean`
- `gfs_ldaps_ws_abs_diff_mean`
- `gfs_ldaps_ws_ratio_mean`
- `gfs_ldaps_u_diff`
- `gfs_ldaps_v_diff`
- `gfs_ldaps_direction_diff`
- `forecast_disagreement_index`
- high/extreme disagreement month interaction

개선:

- group별 nearest/distance-weighted 기준 disagreement도 추가
- 전체 평균 기준 disagreement와 group별 local disagreement를 분리

예시:

- `g1_gfs100_minus_ldaps50_dw`
- `g2_gfs100_minus_ldaps50_nearest1`
- `g3_direction_diff_dw`

### 2.8 high-wind feature 정리

현재 문제:

- `flag`, `ratio`, `count`가 deterministic하게 중복
- GFS와 LDAPS는 grid 개수가 달라 count 비교가 부적절
- alias duplicate 존재
- 결측 풍속이 flag 0으로 바뀜
- `cutout_risk_score`가 의도치 않게 ratio를 두 번 반영할 수 있음

v2 규칙:

1. source 간 generic summary에는 `count`를 쓰지 않고 `ratio`만 사용.
2. source별 count가 필요하면 source prefix를 유지하고 ensemble feature에서는 직접 max하지 않는다.
3. 결측은 0이 아니라 NaN으로 유지.

```python
flag = np.where(ws.isna(), np.nan, (ws >= threshold).astype(float))
```

4. cutout risk는 conditional excess를 사용.

```python
ratio = flag.mean(skipna=True)
conditional_excess = excess[flag == 1].mean()
risk = ratio * conditional_excess
```

5. threshold는 우선 아래로 축소.

- 공통: 18, 20
- group 3 보강: 21, 22
- 15는 ablation 후보로만 사용

6. exact duplicate alias는 만들지 않는다.

삭제 후보:

- `high_wind_grid_count`
- `gust_high_grid_count`
- `gust_minus_mean_wind` alias
- `group3_cutout_risk_score` alias
- ratio와 100% 동일하게 환산되는 count 계열

### 2.9 air density proxy

풍력 출력은 대략 `rho * v^3`에 비례하므로 아래 feature를 실험한다.

```python
air_density_proxy = surface_pressure / (temperature_k + eps)
wind_power_density_proxy = air_density_proxy * ws100**3
```

source별:

- GFS `surface_0_sp`, `heightAboveGround_2_2t`
- LDAPS `surface_0_sp`, `heightAboveGround_2_t`

aggregation:

- all-grid mean/std
- group distance-weighted mean
- nearest grid value

### 2.10 missing value 처리

목표:

- LDAPS test 특정 시각 전체 grid 결측을 고풍속 아님으로 오해하지 않는다.
- validation에서 validation 기간 feature 분포로 imputer를 fit하지 않는다.

전략:

1. raw weather level에서 같은 `grid_id` 기준 시간 보간.
   - train/test 각각 독립 처리
   - `groupby("grid_id").interpolate(method="time")`
2. 보간 후에도 남는 결측은 NaN 유지.
3. 모델별 native missing handling 사용.
   - LightGBM: NaN 허용
   - CatBoost: NaN 허용
   - XGBoost: NaN 허용
4. 꼭 imputer가 필요한 경우 fold별 train partition에만 fit.

## Phase 3. Atomic candidate model 재생성

파일: `train_gbdt_candidates_v2.py`

### 3.1 후보 범위

v2 최종 ensemble 후보는 원자적 base model만 둔다.

포함:

- LightGBM atomic candidates
- CatBoost atomic candidates
- XGBoost atomic candidates
- optional shared/capacity-factor candidate
- optional regime candidate, 단 CV gate 통과 시

제외:

- `lightgbm_weighted_ensemble`
- `catboost_weighted_ensemble`
- `xgboost_weighted_ensemble`

위 3개는 dashboard baseline으로만 비교한다.

### 3.2 LightGBM 후보

기존 관련 run:

- `lightgbm_initial`
- `lightgbm_time_features`
- `lightgbm_wind_features`
- `lightgbm_high_wind_features`
- `lightgbm_disagreement_features`
- `lightgbm_regime`

v2 후보:

| new candidate | objective | feature bundle | 비고 |
|---|---|---|---|
| `lgb_spatial_l1_v2` | `regression_l1` | base + spatial + wind + time | 기본 주력 |
| `lgb_spatial_huber_v2` | `huber` | same | large residual robust |
| `lgb_spatial_l2_v2` | `regression` | same | L2 baseline |
| `lgb_highwind_l1_v2` | `regression_l1` | spatial + cleaned high-wind | high-wind 특화 |
| `lgb_disagreement_l1_v2` | `regression_l1` | spatial + disagreement | forecast disagreement 특화 |
| `lgb_regime_spatial_v2` | `regression_l1` | spatial + regime proba | CV gate 후보 |

target:

- 기본은 capacity factor

```python
y = generation_kwh / capacity_kwh
prediction = clip(pred_cf, 0, upper_cf) * capacity_kwh
```

sample weight 실험:

| name | rule |
|---|---|
| `uniform` | 모든 row weight 1 |
| `official_focus` | actual < 0.1 capacity row weight 0.2 |
| `generation_weighted` | `0.3 + 0.7 * clip(actual / capacity, 0, 1)` |

우선 `uniform`과 `official_focus`만 돌리고 CV로 비교한다.

### 3.3 CatBoost 후보

기존 관련 run:

- `catboost_wind_features`
- `catboost_high_wind_features`
- `catboost_disagreement_features`

v2 후보:

| new candidate | loss | feature bundle |
|---|---|---|
| `cat_spatial_mae_v2` | `MAE` | base + spatial + wind + time |
| `cat_highwind_mae_v2` | `MAE` | cleaned high-wind |
| `cat_disagreement_mae_v2` | `MAE` | disagreement |
| `cat_spatial_rmse_v2` | `RMSE` | same, diversity 후보 |

주의:

- CatBoost는 NaN을 처리할 수 있으므로 global imputer를 쓰지 않는다.
- categorical feature는 현재 없음. `group_id`를 shared model에 넣을 때만 categorical 여부 검토.

### 3.4 XGBoost 후보

기존 관련 run:

- `xgboost_wind_features`
- `xgboost_high_wind_features`
- `xgboost_disagreement_features`

v2 후보:

| new candidate | objective | feature bundle |
|---|---|---|
| `xgb_spatial_abs_v2` | `reg:absoluteerror` | base + spatial + wind + time |
| `xgb_highwind_abs_v2` | `reg:absoluteerror` | cleaned high-wind |
| `xgb_disagreement_abs_v2` | `reg:absoluteerror` | disagreement |
| `xgb_spatial_pseudohuber_v2` | `reg:pseudohubererror` | diversity 후보 |

주의:

- `tree_method="hist"` 유지.
- NaN native handling 사용.
- early stopping은 fold별 train/valid에서만 수행.

### 3.5 group별 hyperparameter 분리

group 1/2는 label 기간이 2022~2024이고, group 3은 2023~2024다. group 3은 데이터가 적으므로 별도 regularization을 둔다.

LightGBM 예시:

| target | num_leaves | min_child_samples | reg_lambda | colsample |
|---|---:|---:|---:|---:|
| group 1 | 63~95 | 35~60 | 0.5~1.5 | 0.8~0.9 |
| group 2 | 63~95 | 35~60 | 0.5~1.5 | 0.8~0.9 |
| group 3 | 31~63 | 60~120 | 1.0~3.0 | 0.7~0.85 |

CatBoost 예시:

| target | depth | l2_leaf_reg |
|---|---:|---:|
| group 1/2 | 6~8 | 6~10 |
| group 3 | 5~6 | 8~15 |

XGBoost 예시:

| target | max_depth | min_child_weight | reg_lambda |
|---|---:|---:|---:|
| group 1/2 | 5~7 | 3~8 | 1~3 |
| group 3 | 4~6 | 8~20 | 2~5 |

### 3.6 best_iteration 처리

현재 문제:

- validation fold에서 찾은 best_iteration을 final full-train에 그대로 사용한다.
- final train은 데이터가 더 많으므로 최적 tree 수가 달라질 수 있다.

v2 규칙:

1. fold별 best_iteration 저장.
2. target/model별 final n_estimators는 아래 중 CV로 선택.
   - median best_iteration
   - mean best_iteration
   - 1.15 * median best_iteration
3. final model은 all available label로 train.
4. final model은 별도 early stopping 없이 위 n_estimators 사용.

## Phase 3.5. Feature Builder Hardening Gate

파일:

- `features_gbdt_v2.py`
- `analyze_gbdt_feature_builder_v2.py`
- `train_gbdt_candidates_v2.py`

목적:

- 이미 생성한 최소 후보 3개는 baseline으로 보존한다.
- Phase 4에서 새로 생성할 high-wind/disagreement/objective 후보는 hardening된 feature builder만 사용한다.
- 이 단계는 기존 Phase 3 후보를 다시 학습하지 않는다. 다시 학습이 필요하면 추후 개선점으로 분리한다.

### 3.5.1 interpolation 정책

현재 문제:

```python
interpolate(method="time", limit_direction="both")
```

는 train rolling fold 경계와 test 시계열에서 미래 시점 값을 사용할 수 있다.

남은 단계 적용 규칙:

1. 새 후보의 default는 `interpolate=False`로 둔다.
2. 보간이 필요한 후보는 별도 run id에 명시한다.
   - 예: `lgb_highwind_l1_v2_forward_interp`
3. `limit_direction="both"`는 금지한다.
4. forward-only 보간을 쓰더라도 train/test는 독립 처리하고, rolling fold 내부에서 validation 정보를 이용해 train feature를 만들지 않는다.
5. native NaN handling을 우선 사용한다.

추후 개선:

- native NaN, forward-only interpolation, forecast-cycle 제한 interpolation의 전체 후보 비교는 별도 개선 과제로 둔다.

### 3.5.2 풍향 circular aggregation

현재 문제:

- `*_direction_degrees`를 numeric feature로 두면 global aggregation에서 mean/std/min/max/p10/p90가 직접 계산될 수 있다.
- 풍향 359도와 1도는 거의 같은 방향이지만 단순 평균은 180도가 된다.

남은 단계 적용 규칙:

1. raw `direction_degrees`는 모델 feature에서 제외한다.
2. 방향 정보는 `sin`, `cos` 또는 평균 U/V 기반으로만 aggregate한다.
3. direction disagreement는 아래 중 하나로 계산한다.
   - 평균 U/V에서 복원한 방향 차이
   - `sin/cos` 평균으로 만든 circular mean 방향 차이
4. `direction_degrees_mean`, `direction_degrees_std`, `direction_degrees_min`, `direction_degrees_max`, `direction_degrees_p10`, `direction_degrees_p90` 패턴은 forbidden feature로 둔다.

### 3.5.3 exact duplicate 제거

현재 문제:

- `add_generic_aliases()`가 기존 컬럼과 100% 동일한 alias를 만들 수 있다.
- `speed_check`는 원본 `ws*`와 같은 값이므로 feature sampling bias를 만들 수 있다.

남은 단계 적용 규칙:

1. `speed_check`는 feature가 아니라 assert/debug check로만 사용한다.
2. generic alias는 새 후보 feature에서 제외한다.
3. feature builder audit에 exact duplicate 탐지를 추가한다.
4. hardening 이후 새 후보는 exact duplicate count가 0이어야 한다.
5. 단, 향후 shared model이나 feature ablation에서 의도적 duplicate가 필요한 경우 whitelist에 명시한다.

### 3.5.4 상수/중복 시간 feature 정리

target별 독립 모델에서 제거:

- `group_id`
- `group_capacity`

단일 feature로만 유지:

- `forecast_horizon_h`

생성하지 않을 중복 통계:

- `forecast_horizon_h_mean`
- `forecast_horizon_h_min`
- `forecast_horizon_h_max`
- `forecast_horizon_h_p10`
- `forecast_horizon_h_p90`
- `forecast_horizon_h_std`

주의:

- `group_id`, `group_capacity`는 shared capacity-factor model을 만들 때만 다시 사용한다.

### 3.5.5 distance-weighted NaN 재정규화

현재 문제:

거리 weight를 timestamp 기준으로 먼저 정규화한 뒤 value에 곱하면, value가 NaN인 grid의 weight가 사라지면서 weighted average가 과소평가될 수 있다.

수정 규칙:

각 column별로 non-null grid만 사용해 weight를 재정규화한다.

```python
valid = part[col].notna()
weighted_mean = (part[col] * weight).where(valid).sum() / weight.where(valid).sum()
```

검사:

- NaN grid가 하나 있는 synthetic case에서 non-null grid 기준 평균과 일치해야 한다.
- 모든 grid가 NaN이면 결과는 NaN으로 유지한다.

### 3.5.6 target별 feature schema 저장

현재 문제:

`feature_schema.csv`가 group 1 schema만 저장한다.

수정 규칙:

각 candidate model directory에 아래 파일을 모두 저장한다.

- `feature_schema_kpx_group_1.csv`
- `feature_schema_kpx_group_2.csv`
- `feature_schema_kpx_group_3.csv`

공통 schema를 쓰는 경우에도 target별 파일을 저장해 나중에 diff가 가능하게 한다.

### 3.5.7 audit gate 강화

`gbdt_feature_builder_v2_audit`의 PASS 조건에 아래를 추가한다.

필수 hard gate:

- train/test columns가 완전히 일치
- duplicated column name 없음
- inf / -inf 없음
- high-wind raw missing row가 flag 0으로 바뀌지 않음
- forbidden direction degree aggregation feature 없음
- exact duplicate feature count = 0

soft warning:

- constant feature count
- missing cell count
- target별 feature count 차이
- train/test dtype mismatch

dashboard 추가 표시:

- duplicate feature count
- constant feature count
- inf cell count
- schema mismatch 여부
- forbidden direction degree feature count

### 3.5.8 Phase 4 진입 조건

Phase 4 후보 확장 전에 아래 조건을 만족해야 한다.

| check | 기준 |
|---|---|
| exact duplicate | 0 |
| forbidden direction degree aggregation | 0 |
| high-wind missing bug | 0건 |
| train/test schema mismatch | 0 |
| inf cells | 0 |
| target feature schema files | 3개 모두 존재 |

위 조건을 만족하지 못하면 새 후보 학습을 진행하지 않는다.

## Phase 4. Feature Family 후보 확장

파일:

- `train_gbdt_candidates_v2.py`

목적:

- Phase 3.5 hardening gate를 통과한 feature builder만 사용한다.
- 기존 Phase 3 최소 후보는 baseline으로 보존하고, 새 후보만 추가 학습한다.
- 최종 ensemble 전에 objective, model family, feature family 차이가 실제 rolling OOF에서 의미 있는지 확인한다.

Phase 4 후보:

| candidate | family | objective | feature family |
|---|---|---|---|
| `lgb_spatial_l2_v2` | LightGBM | L2 regression | spatial_full |
| `lgb_spatial_huber_v2` | LightGBM | Huber | spatial_full |
| `lgb_highwind_l1_v2` | LightGBM | L1 / MAE | highwind |
| `lgb_disagreement_l1_v2` | LightGBM | L1 / MAE | disagreement |
| `cat_spatial_rmse_v2` | CatBoost | RMSE | spatial_full |
| `cat_highwind_mae_v2` | CatBoost | MAE | highwind |
| `cat_disagreement_mae_v2` | CatBoost | MAE | disagreement |
| `xgb_spatial_pseudohuber_v2` | XGBoost | pseudo-huber | spatial_full |
| `xgb_highwind_abs_v2` | XGBoost | absolute error | highwind |
| `xgb_disagreement_abs_v2` | XGBoost | absolute error | disagreement |

산출물:

- 각 후보별 제출 CSV
- 각 후보별 OOF prediction CSV
- 각 후보별 `prediction_raw` 포함 validation prediction
- target별 feature schema
  - `feature_schema_kpx_group_1.csv`
  - `feature_schema_kpx_group_2.csv`
  - `feature_schema_kpx_group_3.csv`
- `gbdt_phase4_candidates_audit` 분석 run

진입 조건:

- Phase 3.5 hardening audit PASS
- exact duplicate remaining count = 0
- high-wind missing-to-zero count = 0
- train/test schema mismatch = 0

## Phase 4.5. Clipping 정책 검증

현재:

```python
np.clip(pred, 0, CAPACITY_KWH[target])
```

문제:

- group 3 train label은 21,000 초과 row가 존재한다.
- 공식 제출에서 반드시 capacity 이하 clip이 요구되는지 명확하지 않다면 검증 필요.

v2에서 fold별로 비교:

| policy | upper |
|---|---|
| `capacity` | capacity |
| `capacity_1005` | capacity * 1.005 |
| `capacity_101` | capacity * 1.01 |
| `empirical_max` | train fold target max |

우선 default는 `capacity`로 유지하되, `group 3`만 별도 ablation한다. validation에서 official score가 안정적으로 좋아질 때만 상한 완화 적용.

실행 방식:

- Phase 4 후보의 OOF `prediction_raw`를 재사용한다.
- 모델을 다시 학습하지 않고 clipping upper bound만 바꿔 비교한다.
- `empirical_max`는 validation actual이 아니라 각 rolling fold의 train 구간 target max만 사용한다.
- 결과는 `gbdt_clipping_policy_v2_audit` 분석 run으로 저장한다.

## Phase 5. Ensemble weight 최적화 개선

파일: `train_gbdt_weighted_ensemble_v2.py`

### 5.1 후보

v2 ensemble 후보는 Phase 3의 atomic candidate만 사용한다.

포함 예시:

- `lgb_spatial_l1_v2`
- `lgb_spatial_huber_v2`
- `lgb_highwind_l1_v2`
- `lgb_disagreement_l1_v2`
- `cat_spatial_mae_v2`
- `cat_highwind_mae_v2`
- `cat_disagreement_mae_v2`
- `xgb_spatial_abs_v2`
- `xgb_highwind_abs_v2`
- `xgb_disagreement_abs_v2`

조건부 포함:

- `lgb_regime_spatial_v2`
- `gbdt_shared_capacity_v2`

제외:

- 기존 weighted ensemble 3개

### 5.2 candidate filtering

weight 최적화 전 후보를 줄인다.

1. fold robust score 기준 하위 후보 제거.
   - best robust score 대비 `0.015` 이상 낮으면 제외
2. residual correlation이 너무 높은 후보 제거.
   - 같은 target에서 residual correlation > 0.985이고 score가 낮은 후보 제거
3. family diversity는 보장.
   - LightGBM, CatBoost, XGBoost 중 최소 1개씩은 후보로 남긴다. 단 성능이 극단적으로 낮으면 제외 가능.

### 5.3 weight objective

현재:

- 단일 2024 validation official score 직접 최대화

v2:

```python
objective = mean(fold_score) - 0.3 * std(fold_score)
```

tie-break:

1. lower mean MAE
2. lower fold score std
3. lower number of non-zero weights

### 5.4 weight 탐색 제약

validation 과적합을 줄이기 위해 아래 constraint를 둔다.

- non-negative
- sum = 1
- per-candidate max weight = 0.65
- per-family max weight = 0.85
- non-zero weight는 target당 최대 5개 권장

family:

- `lightgbm`
- `catboost`
- `xgboost`
- `shared_or_regime`

### 5.5 탐색 방법

1. one-hot 후보 평가
2. top-N 후보 pair sweep
3. top-N 후보 sparse simplex
4. constrained random Dirichlet
5. best 주변 coordinate sweep

샘플 수는 현재보다 줄인다.

기본값:

- pair sweep step: `0.02`
- sparse simplex step: `0.05`
- random samples: `20000`
- refinement samples: `20000`

이유:

- 많은 random search는 단일 validation noise를 더 잘 맞출 수 있다.
- v2에서는 OOF fold 기반 objective이므로 과도한 탐색보다 안정성을 우선한다.

### 5.6 저장 파일

새 ensemble 산출물:

- `open/gbdt_weighted_ensemble_v2_submit.csv`
- `open/gbdt_weighted_ensemble_v2_models/weights.csv`
- `open/gbdt_weighted_ensemble_v2_models/source_run_metrics.csv`
- `open/gbdt_weighted_ensemble_v2_models/fold_metrics.csv`
- `open/gbdt_weighted_ensemble_v2_models/oof_predictions.csv`
- `open/gbdt_weighted_ensemble_v2_models/validation_metrics.csv`
- `open/gbdt_weighted_ensemble_v2_models/validation_predictions.csv`

대시보드 run:

- run id: `gbdt_weighted_ensemble_v2`
- run name: `GBDT Weighted Ensemble V2`

### 5.7 실행 결과

완료 산출물:

- `train_gbdt_weighted_ensemble_v2.py`
- `open/gbdt_weighted_ensemble_v2_submit.csv`
- `open/gbdt_weighted_ensemble_v2_models/weights.csv`
- `open/gbdt_weighted_ensemble_v2_models/source_run_metrics.csv`
- `open/gbdt_weighted_ensemble_v2_models/source_fold_metrics.csv`
- `open/gbdt_weighted_ensemble_v2_models/candidate_filter_summary.csv`
- `open/gbdt_weighted_ensemble_v2_models/fold_metrics.csv`
- `open/gbdt_weighted_ensemble_v2_models/oof_predictions.csv`
- `open/gbdt_weighted_ensemble_v2_models/validation_metrics.csv`
- `open/gbdt_weighted_ensemble_v2_models/validation_predictions.csv`
- `reports/gbdt_weighted_ensemble_v2_report_ko.md`

검증 결과:

| target | fold mean score | fold std | robust score | MAE kWh | official score |
|---|---:|---:|---:|---:|---:|
| `kpx_group_1` | 0.575954 | 0.020553 | 0.569788 | 2194.200 | 0.582099 |
| `kpx_group_2` | 0.635136 | 0.010199 | 0.632076 | 2103.814 | 0.638175 |
| `kpx_group_3` | 0.555383 | 0.022667 | 0.548582 | 2027.408 | 0.555115 |

최종 weight:

| target | non-zero candidates |
|---|---|
| `kpx_group_1` | `lgb_spatial_l1_v2` 0.502562, `cat_spatial_mae_v2` 0.060590, `cat_spatial_rmse_v2` 0.049794, `xgb_spatial_pseudohuber_v2` 0.387055 |
| `kpx_group_2` | `lgb_spatial_l1_v2` 0.587080, `cat_spatial_mae_v2` 0.115902, `lgb_spatial_l2_v2` 0.091863, `cat_disagreement_mae_v2` 0.085940, `xgb_spatial_pseudohuber_v2` 0.119215 |
| `kpx_group_3` | `lgb_spatial_l1_v2` 0.136627, `cat_spatial_mae_v2` 0.640492, `xgb_spatial_abs_v2` 0.101066, `lgb_disagreement_l1_v2` 0.010266, `cat_spatial_rmse_v2` 0.111550 |

무결성 확인:

- 제출 파일 shape: `(8760, 5)`
- 제출 파일 NaN: `0`
- target별 weight sum: `1.0`
- max candidate weight: `0.65` 이하
- target별 non-zero weight: `5` 이하
- 영어 markdown report 생성 없음

## Phase 6. 실행 순서

### 6.1 feature smoke test

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python -m py_compile features_gbdt_v2.py validation_gbdt_v2.py
```

검사:

- `ldaps_surface_0_lsm` feature가 없는지
- raw `latitude`, `longitude`, `grid_id`, `data_available_kst_dtm`가 feature에 없는지
- 결측 high-wind flag가 0이 아니라 NaN으로 유지되는지
- group별 distance-weighted feature가 서로 다르게 생성되는지

### 6.2 atomic candidate 학습

```bash
/config/workspace/.tools/seawind-lgbm/bin/python train_gbdt_candidates_v2.py
```

생성해야 하는 최소 후보:

- LightGBM 4개 이상
- CatBoost 3개 이상
- XGBoost 3개 이상

각 후보마다 확인:

- OOF row alignment
- fold별 score
- final submit shape `(8760, 5)`
- NaN 없음
- clip policy 적용 확인

### 6.3 ensemble 생성

```bash
/config/workspace/.tools/seawind-lgbm/bin/python train_gbdt_weighted_ensemble_v2.py
```

검사:

- target별 weight sum = 1
- max candidate weight <= 0.65
- 기존 `gbdt_weighted_ensemble`보다 OOF robust score가 좋아지는지
- 2024 단일 score만 좋아지고 fold std가 커지는 후보는 reject

### 6.4 대시보드 등록

`create_run_report()`로 prediction run 등록.

필수 report 내용:

- 사용 후보 목록
- fold별 score table
- robust score
- target별 최종 weight
- 기존 `gbdt_weighted_ensemble` 대비 비교
- 제거한 feature 목록
- 추가한 spatial/high-wind/disagreement feature 요약

## Phase 7. 성공 기준

1. OOF robust score가 기존 `gbdt_weighted_ensemble`보다 높다.
2. fold score 표준편차가 기존 대비 증가하지 않는다.
3. group 3 score가 악화되지 않는다.
4. target별 non-zero weight가 과도하게 많지 않다.
5. 기존 단일 2024 validation score만 좋아지고 OOF fold 안정성이 나쁘면 실패로 본다.

최소 통과 기준:

| metric | 기준 |
|---|---|
| OOF mean score | 기존보다 높음 |
| OOF robust score | 기존보다 높음 |
| group 3 score | 기존보다 낮아지지 않음 |
| fold std | 기존 이하 또는 소폭 증가만 허용 |
| submit validation | shape/NaN/clip 통과 |

## 예상 우선순위

실제 구현 순서:

1. rolling validation fold 정의와 현재 후보 prediction 감사
2. 현재 저장 후보에서 OOF가 비어 있는 fold를 확인하고 재학습 범위 확정
3. `surface_0_lsm` 제거, raw coordinate/date 제거 확인
4. group별 spatial aggregation 추가
5. high-wind feature 중복 정리와 NaN 처리 수정
6. LDAPS component spread, GFS shear, gust ratio, air density proxy 추가
7. LightGBM objective/sample weight 비교
8. CatBoost/XGBoost v2 후보 생성
9. 기존 weighted ensemble을 제외한 atomic-only robust ensemble 생성
10. dashboard/report 등록
11. 기존 `gbdt_weighted_ensemble`과 비교 후 제출 후보 결정

가장 먼저 구현해야 할 부분은 feature 추가가 아니라 spatial aggregation과 validation 체계다. 이 두 가지가 잡혀야 이후 high-wind, disagreement, objective, ensemble weight 개선이 실제로 일반화되는지 판단할 수 있다.
