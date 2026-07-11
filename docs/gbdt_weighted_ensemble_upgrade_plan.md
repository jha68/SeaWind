# GBDT Weighted Ensemble Upgrade Plan

이 문서는 기존 `gbdt_weighted_ensemble`을 `gbdt_weighted_ensemble_v2`로 업그레이드한 실행 기록과, 아직 실행하지 않은 개선 항목을 정리한다.

목표 범위는 `gbdt_weighted_ensemble` 계열 예측 성능 개선이다. SCADA 분석, dashboard UI 개선, 독립 데이터 분석 run은 이 문서의 수정 범위가 아니다.

## 현재 상태

### 기존 기준 run

| 항목 | 값 |
|---|---|
| run id | `gbdt_weighted_ensemble` |
| script | `train_gbdt_weighted_ensemble.py` |
| 제출 파일 | `open/gbdt_weighted_ensemble_submit.csv` |
| 2024 local validation score | `0.609934` |
| 2024 local validation MAE | `1980.483` |

### 업그레이드 완료 run

| 항목 | 값 |
|---|---|
| run id | `gbdt_weighted_ensemble_v2` |
| script | `train_gbdt_weighted_ensemble_v2.py` |
| 제출 파일 | `open/gbdt_weighted_ensemble_v2_submit.csv` |
| fold schema | `rolling_3fold_v1` |
| 평균 OOF robust score | `0.583482` |
| 평균 OOF official score | `0.591796` |
| 평균 OOF MAE | `2108.474` kWh |

해석:

- 기존 run의 `0.609934`는 단일 2024 validation 기준이다.
- v2의 `0.583482`는 rolling OOF 기준 robust score이므로 직접 숫자만 비교하면 안 된다.
- v2는 2024 단일 validation 과적합을 줄이기 위해 fold 평균과 fold 표준편차를 함께 반영한다.

## 완료 요약

| 단계 | 상태 | 산출물 | 핵심 결과 |
|---:|---|---|---|
| 1 | 완료 | `validation_gbdt_v2.py`, `gbdt_validation_audit` | 3-fold rolling validation 체계 정의 |
| 2 | 완료 | `features_gbdt_v2.py` | 공통 feature builder 작성 |
| 3 | 완료 | `lgb_spatial_l1_v2`, `cat_spatial_mae_v2`, `xgb_spatial_abs_v2` | 최소 atomic 후보 생성 |
| 3.5 | 완료 | `gbdt_feature_builder_v2_audit` | hardening gate PASS |
| 4 | 완료 | Phase 4 후보 10개 | high-wind/disagreement/objective 후보 확장 |
| 4.5 | 완료 | `gbdt_clipping_policy_v2_audit` | 기본 `capacity` clipping 유지 결정 |
| 5 | 완료 | `gbdt_weighted_ensemble_v2` | atomic-only robust ensemble 생성 |

## 완료된 핵심 변경

### Validation

- `rolling_3fold_v1` 사용.
- group 1/2:
  - `G12-F1`: train 2022, valid 2023 H1
  - `G12-F2`: train 2022~2023 H1, valid 2023 H2
  - `G12-F3`: train 2022~2023, valid 2024
- group 3:
  - `G3-F1`: train 2023 H1, valid 2023 H2
  - `G3-F2`: train 2023, valid 2024 H1
  - `G3-F3`: train 2023~2024 H1, valid 2024 H2
- 모델 선택과 ensemble weight 선택에 `robust_score = mean(fold_score) - 0.3 * std(fold_score)` 적용.

### Feature Builder

- `surface_0_lsm`, raw datetime, raw coordinate, raw `grid_id` 제거.
- 시간 feature 추가: hour/month/dayofyear/dayofweek/season/sin/cos/is_winter/is_daytime_10_19.
- GFS 80m/100m, LDAPS 50m, gust, shear, high-wind, disagreement, air-density proxy feature 생성.
- group별 nearest grid 및 inverse-distance weighted local spatial feature 생성.
- raw `direction_degrees` aggregation 금지.
- `speed_check` 및 exact duplicate feature 제거.
- `forecast_horizon_h`는 단일 feature로만 유지.
- high-wind missing이 flag 0으로 바뀌지 않도록 NaN 보존.
- distance-weighted aggregation에서 NaN grid 제외 후 유효 weight 재정규화.

Feature audit 결과:

| 항목 | 값 |
|---|---:|
| audit run | `gbdt_feature_builder_v2_audit` |
| status | PASS |
| target별 feature count | `1237` |
| spatial feature count | `355` |
| forbidden feature match | `0` |
| failed hardening check | `0` |
| exact duplicate dropped | `378` |
| constant feature count | `6` |
| inf cell count | `0` |

### Atomic Candidates

최종 v2 ensemble 후보에 사용 가능한 atomic candidates:

| candidate | family | feature family | objective/loss | 상태 |
|---|---|---|---|---|
| `lgb_spatial_l1_v2` | LightGBM | spatial_full | L1 | 완료, pre-hardening 후보 |
| `cat_spatial_mae_v2` | CatBoost | spatial_full | MAE | 완료, pre-hardening 후보 |
| `xgb_spatial_abs_v2` | XGBoost | spatial_full | absolute error | 완료, pre-hardening 후보 |
| `lgb_spatial_l2_v2` | LightGBM | spatial_full | L2 | 완료 |
| `lgb_spatial_huber_v2` | LightGBM | spatial_full | Huber | 완료 |
| `lgb_highwind_l1_v2` | LightGBM | highwind | L1 | 완료 |
| `lgb_disagreement_l1_v2` | LightGBM | disagreement | L1 | 완료 |
| `cat_spatial_rmse_v2` | CatBoost | spatial_full | RMSE | 완료 |
| `cat_highwind_mae_v2` | CatBoost | highwind | MAE | 완료 |
| `cat_disagreement_mae_v2` | CatBoost | disagreement | MAE | 완료 |
| `xgb_spatial_pseudohuber_v2` | XGBoost | spatial_full | pseudo-huber | 완료 |
| `xgb_highwind_abs_v2` | XGBoost | highwind | absolute error | 완료 |
| `xgb_disagreement_abs_v2` | XGBoost | disagreement | absolute error | 완료 |

주의:

- `lgb_spatial_l1_v2`, `cat_spatial_mae_v2`, `xgb_spatial_abs_v2`는 Phase 3 최소 후보라 Phase 3.5 hardening 이전 산출물이다.
- 이 3개는 baseline 후보로 보존했고, 다시 학습하지 않았다.

### Ensemble V2

`gbdt_weighted_ensemble_v2`는 기존 weighted ensemble 후보를 제외하고 atomic 후보만 사용한다.

최종 weight:

| target | non-zero candidates |
|---|---|
| `kpx_group_1` | `lgb_spatial_l1_v2` 0.502562, `cat_spatial_mae_v2` 0.060590, `cat_spatial_rmse_v2` 0.049794, `xgb_spatial_pseudohuber_v2` 0.387055 |
| `kpx_group_2` | `lgb_spatial_l1_v2` 0.587080, `cat_spatial_mae_v2` 0.115902, `lgb_spatial_l2_v2` 0.091863, `cat_disagreement_mae_v2` 0.085940, `xgb_spatial_pseudohuber_v2` 0.119215 |
| `kpx_group_3` | `lgb_spatial_l1_v2` 0.136627, `cat_spatial_mae_v2` 0.640492, `xgb_spatial_abs_v2` 0.101066, `lgb_disagreement_l1_v2` 0.010266, `cat_spatial_rmse_v2` 0.111550 |

무결성:

- 제출 파일 shape: `(8760, 5)`
- 제출 파일 NaN: `0`
- target별 weight sum: `1.0`
- max candidate weight: `0.65` 이하
- target별 non-zero weight: `5` 이하
- 영어 markdown report 생성 없음

## 실행하지 않은 항목

아래 항목은 기존 계획에 있었지만 아직 실행하지 않았다.

### 1. Hardened feature builder로 Phase 3 후보 재학습

미실행 항목:

- `lgb_spatial_l1_v2` 재학습
- `cat_spatial_mae_v2` 재학습
- `xgb_spatial_abs_v2` 재학습

이유:

- 이미 완료된 Phase 3 산출물을 되돌려 다시 학습해야 한다.
- 현재 v2 ensemble에서 세 후보가 높은 weight를 받으므로, 다음 개선에서 우선순위가 높다.

실행하면 기대되는 효과:

- L1/MAE/absolute baseline도 Phase 3.5 hardening과 동일한 feature schema를 사용하게 된다.
- `lgb_spatial_l1_v2`와 `lgb_spatial_l2_v2`를 더 공정하게 비교할 수 있다.
- target별 feature schema와 raw test prediction 저장 형식이 통일된다.

### 2. Sample weight 실험

미실행 항목:

| name | rule |
|---|---|
| `official_focus` | actual < 0.1 capacity row weight 0.2 |
| `generation_weighted` | `0.3 + 0.7 * clip(actual / capacity, 0, 1)` |

현재 상태:

- v2 후보들은 uniform weight로 학습했다.
- 공식 metric은 actual >= capacity * 0.10 구간만 평가하지만, 학습은 모든 row를 같은 weight로 사용했다.

실행하면 기대되는 효과:

- 평가 제외 구간에 모델 capacity를 덜 쓰게 만들 수 있다.
- FICR/1-nMAE에 더 맞는 학습 방향을 만들 수 있다.

### 3. Shared capacity-factor model

미실행 후보:

- `gbdt_shared_capacity_v2`

의도:

- row = 특정 시각 x 특정 group 구조로 세 그룹을 세로로 합쳐 학습.
- feature에 `group_id`, `group_capacity`, group centroid/local weather를 포함.
- 기존 group별 독립 모델과 blend 후보로 사용.

현재 상태:

- 모든 v2 후보는 target별 독립 모델이다.
- `group_id`, `group_capacity`는 target별 독립 모델에서는 상수라 제거했다.

실행하면 기대되는 효과:

- group 3처럼 label 기간이 짧은 target에 group 1/2의 패턴을 보조적으로 전달할 수 있다.
- 단, group별 특성이 달라 성능 악화 가능성도 있으므로 OOF gate가 필요하다.

### 4. Regime feature v2 후보

미실행 후보:

- `lgb_regime_spatial_v2`

의도:

- 기존 SCADA 기반 regime classifier 결과를 v2 spatial feature와 결합.
- weather 기반 regime probability를 power prediction feature로 추가.

현재 상태:

- 기존 `lightgbm_regime` run은 존재하지만 v2 atomic 후보로 재구성하지 않았다.
- `gbdt_weighted_ensemble_v2` 후보에는 regime 계열을 넣지 않았다.

실행하면 기대되는 효과:

- 정지/출력제한/저풍속/정격 구간 같은 운영 상태 정보를 간접 반영할 수 있다.
- SCADA 기반 pseudo-label 품질이 낮으면 오히려 noise가 될 수 있으므로 별도 gate가 필요하다.

### 5. Missing value 처리 방식 비교

미실행 비교:

- native NaN 유지
- forward-only interpolation
- forecast-cycle 제한 interpolation

현재 상태:

- v2 default는 `interpolate=False`.
- `features_gbdt_v2.py`에 forward-fill 기반 optional interpolation 함수는 있지만, 후보 학습에서는 사용하지 않았다.
- `limit_direction="both"` 방식은 사용하지 않는다.

실행하면 기대되는 효과:

- LDAPS test 결측 시점에서 NaN native handling과 causal interpolation 중 어떤 방식이 더 좋은지 검증할 수 있다.

### 6. `spatial_core` 후보 학습

미실행 후보:

- `lgb_spatial_core_l1_v2`
- `cat_spatial_core_mae_v2`
- `xgb_spatial_core_abs_v2`

현재 상태:

- `train_gbdt_candidates_v2.py`에는 `spatial_core` feature family 선택 로직이 있다.
- 실제 학습한 후보는 `spatial_full`, `highwind`, `disagreement` 중심이다.

실행하면 기대되는 효과:

- feature 수를 줄여 group 3 과적합 위험을 낮출 수 있다.
- full feature가 noise를 많이 포함하는지 ablation할 수 있다.

### 7. Hyperparameter 탐색 확장

부분 실행:

- group 3에 더 보수적인 고정 hyperparameter를 적용했다.
- LightGBM/CatBoost/XGBoost 모두 target별로 다른 기본값을 사용한다.

미실행:

- target별 hyperparameter grid/random search.
- group 3 전용 regularization 후보 비교.

실행하면 기대되는 효과:

- group 3의 짧은 label 기간에 맞춰 과적합을 더 줄일 수 있다.
- 현재 고정값이 최선인지 확인할 수 있다.

### 8. Objective/sample family 확장

부분 실행:

- LightGBM L1/L2/Huber.
- CatBoost MAE/RMSE.
- XGBoost absolute/pseudo-huber.

미실행:

- LightGBM `fair`.
- feature family별 L2/Huber 전체 조합.
- highwind/disagreement의 RMSE/pseudo-huber 조합.

실행하면 기대되는 효과:

- 특정 fold에서 큰 residual을 어떻게 다루는지 더 넓게 비교할 수 있다.
- 다만 후보 수가 크게 늘어 학습 시간이 증가한다.

## 남은 작업 우선순위

### Priority 1. Phase 3 baseline 후보 재학습

목표:

- pre-hardening 후보 3개를 hardened feature builder로 다시 학습한다.

대상:

- `lgb_spatial_l1_v2`
- `cat_spatial_mae_v2`
- `xgb_spatial_abs_v2`

권장 방식:

1. 기존 산출물을 덮어쓰지 않고 새 run id를 사용한다.
   - `lgb_spatial_l1_v2_hardened`
   - `cat_spatial_mae_v2_hardened`
   - `xgb_spatial_abs_v2_hardened`
2. `gbdt_weighted_ensemble_v2`를 새 후보들로 다시 생성한다.
3. 기존 v2와 아래를 비교한다.
   - 평균 robust score
   - group 3 robust score
   - target별 weight 변화
   - test prediction correlation

성공 기준:

- 평균 robust score가 유지 또는 개선.
- group 3 score 악화 없음.
- 새 후보의 target별 schema 파일과 raw prediction 파일이 모두 생성.

### Priority 2. Sample weight 후보 추가

목표:

- 공식 평가 구간에 더 맞춘 학습을 검증한다.

후보 예시:

- `lgb_spatial_l1_official_focus_v2`
- `cat_spatial_mae_official_focus_v2`
- `xgb_spatial_abs_official_focus_v2`

권장 방식:

1. 우선 `official_focus`만 추가한다.
2. 효과가 있으면 `generation_weighted`를 추가한다.
3. weight별 후보가 ensemble에서 실제 non-zero weight를 받는지 확인한다.

성공 기준:

- OOF robust score 개선.
- official_eval row에서 1-nMAE 개선.
- low-generation 구간 성능 악화가 전체 prediction 안정성을 해치지 않음.

### Priority 3. `spatial_core` ablation

목표:

- feature 수를 줄인 core 후보가 full 후보보다 일반화가 좋은지 확인한다.

후보 예시:

- `lgb_spatial_core_l1_v2`
- `cat_spatial_core_mae_v2`
- `xgb_spatial_core_abs_v2`

성공 기준:

- group 3 score 개선 또는 fold std 감소.
- ensemble에서 core 후보가 non-zero weight를 받음.

### Priority 4. Shared capacity-factor 후보

목표:

- group 3의 짧은 학습 기간 문제를 shared model로 완화할 수 있는지 확인한다.

후보:

- `gbdt_shared_capacity_v2`

필수 구현:

- long-format frame 생성: timestamp x group.
- feature에 `group_id`, `group_capacity`, group별 local weather 포함.
- validation fold는 group별 rolling fold와 맞춘다.
- target은 capacity factor.

성공 기준:

- 단독 성능이 낮더라도 ensemble에서 보조 weight를 받는지 확인.
- group 3 fold score 개선.

### Priority 5. Regime v2 후보

목표:

- weather 기반 regime probability가 발전량 예측을 개선하는지 확인한다.

후보:

- `lgb_regime_spatial_v2`

전제:

- SCADA regime classifier의 OOF 성능을 먼저 확인.
- regime probability가 validation fold에서 누수 없이 생성되어야 한다.

성공 기준:

- high-error month 또는 curtailment 의심 구간에서 MAE 감소.
- 전체 robust score 악화 없음.

### Priority 6. Missing value policy 비교

목표:

- NaN native handling과 causal interpolation의 차이를 검증한다.

후보:

- `lgb_spatial_l1_forward_interp_v2`
- `cat_spatial_mae_forward_interp_v2`
- `xgb_spatial_abs_forward_interp_v2`

금지:

- `limit_direction="both"` interpolation.
- train/test 또는 fold 경계를 넘는 비 causal 보간.

성공 기준:

- LDAPS 결측 시점 예측 안정성 개선.
- 전체 robust score 유지 또는 개선.

## 다음 실행 권장 순서

1. `*_hardened` baseline 3개 재학습.
2. 새 hardened 후보로 `gbdt_weighted_ensemble_v2_hardened` 생성.
3. 기존 `gbdt_weighted_ensemble_v2`와 OOF/test prediction 비교.
4. 효과가 있으면 sample weight 후보 추가.
5. 이후 `spatial_core`, shared model, regime 후보 순서로 확장.

## 보류 항목

아래는 지금 바로 진행하지 않는다.

- 모든 objective x feature family x model family 조합 전수 학습.
- large random hyperparameter search.
- smoothing/post-processing grid search.
- 기존 `gbdt_weighted_ensemble` 이름 덮어쓰기.
- SCADA 분석 dashboard 구조 변경.

이유:

- 후보 수가 크게 늘고 학습 시간이 증가한다.
- 현재는 `gbdt_weighted_ensemble_v2`가 재현 가능한 기준점이므로, 다음 변경은 작은 단위로 성능 원인을 분리하는 편이 낫다.
