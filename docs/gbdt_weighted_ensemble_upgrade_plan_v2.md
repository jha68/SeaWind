# GBDT Weighted Ensemble Upgrade Plan v2

이 문서는 현재 `gbdt_weighted_ensemble_v2` 이후에 남은 개선 작업을 정리한다. 기준은 현재 v2 feature/model 구조에서 부분 반영된 인사이트와, 아직 반영되지 않았지만 적용 가치가 충분한 인사이트다.

범위는 `gbdt_weighted_ensemble` 계열 예측 성능 개선으로 제한한다. 독립 SCADA 분석 dashboard, UI 개편, 기존 v1 run 재현 실험은 이 문서의 실행 범위가 아니다.

## 기준 상태

현재 기준 run:

- run id: `gbdt_weighted_ensemble_v2`
- script: `train_gbdt_weighted_ensemble_v2.py`
- candidate training script: `train_gbdt_candidates_v2.py`
- feature builder: `features_gbdt_v2.py`
- validation: `rolling_3fold_v1`
- 제출 파일: `open/gbdt_weighted_ensemble_v2_submit.csv`

기본 원칙:

- 기존 v2 산출물은 덮어쓰지 않고 새 run id를 사용한다.
- 모든 신규 후보는 rolling OOF 기준으로 비교한다.
- 최종 ensemble은 atomic candidate 중심으로 유지한다.
- 영어 markdown report는 생성하지 않는다.
- dashboard 등록은 한글 markdown report만 사용한다.

## 3차 분할 실행 계획

이 계획은 한 번에 실행하지 않는다. 후보 수가 많고 SCADA classifier처럼 gate가 필요한 작업이 포함되어 있어, 변경 원인을 분리하려면 3차로 나누는 편이 안전하다.

| 차수 | 포함 phase | 목적 | 주요 산출물 |
|---:|---|---|---|
| 1차 | `V2-0`, `V2-1` | 기존 v2 baseline을 hardened schema로 맞추고, 비용 낮은 시간/풍향/disagreement 정리 feature를 검증 | `*_v2_hardened`, `lgb_time_interaction_l1_v2`, `lgb_direction_interaction_l1_v2` |
| 2차 | `V2-2`, `V2-3` | GFS/LDAPS source ablation과 group 3 저풍속/고풍속 feature 검증 | `lgb_gfs_only_l1_v2`, `lgb_ldaps_only_l1_v2`, `lgb_lowwind_l1_v2`, `lgb_group_highwind_l1_v2` |
| 3차 | `V2-4`, `V2-5`, `V2-6` | SCADA probability gate, 기존 계획 승계 후보, 최종 insight ensemble 생성 | `scada_*_classifier_v2_audit`, 조건부 SCADA 후보, `gbdt_weighted_ensemble_v2_insight` |

1차 완료 기준:

- hardened baseline 3개가 rolling OOF와 submit 파일을 생성한다.
- V2-1 LightGBM 후보가 최소 2개 생성된다.
- candidate summary가 dashboard에 등록된다.
- 최종 insight ensemble은 아직 만들지 않는다. 2차와 3차 후보까지 모은 뒤 `V2-6`에서 생성한다.

1차 실행 결과:

| candidate | feature family | mean score | robust score | mean MAE |
|---|---|---:|---:|---:|
| `cat_spatial_mae_v2_hardened` | `spatial_full_hardened` | 0.589714 | 0.575241 | 2107.57 |
| `lgb_spatial_l1_v2_hardened` | `spatial_full_hardened` | 0.588549 | 0.572874 | 2131.32 |
| `xgb_spatial_abs_v2_hardened` | `spatial_full_hardened` | 0.587079 | 0.571753 | 2126.28 |
| `lgb_direction_interaction_l1_v2` | `direction_interaction` | 0.581761 | 0.567816 | 2172.40 |
| `lgb_time_interaction_l1_v2` | `time_interaction` | 0.581664 | 0.567742 | 2175.94 |

해석:

- hardened baseline 3개가 V2-1 interaction 후보보다 안정적으로 높았다.
- 1차 기준 best 후보는 `cat_spatial_mae_v2_hardened`다.
- `time_interaction`, `direction_interaction`은 단독 robust score가 낮아 현재 상태에서는 최종 ensemble에 들어가더라도 보조 후보로만 검토한다.
- 최종 `gbdt_weighted_ensemble_v2_insight`는 아직 만들지 않았다. 2차/3차 후보까지 생성한 뒤 한 번에 weighted ensemble을 만든다.

생성 산출물:

- `reports/analysis_runs/gbdt_v2_stage1_candidates_audit_summary.csv`
- `reports/gbdt_v2_stage1_candidates_audit_report_ko.md`
- `open/lgb_spatial_l1_v2_hardened_submit.csv`
- `open/cat_spatial_mae_v2_hardened_submit.csv`
- `open/xgb_spatial_abs_v2_hardened_submit.csv`
- `open/lgb_time_interaction_l1_v2_submit.csv`
- `open/lgb_direction_interaction_l1_v2_submit.csv`

2차 실행 결과:

| candidate | feature family | mean score | robust score | mean MAE |
|---|---|---:|---:|---:|
| `lgb_gfs_plus_disagreement_l1_v2` | `gfs_plus_disagreement` | 0.585419 | 0.570374 | 2147.02 |
| `lgb_group_highwind_l1_v2` | `group_highwind` | 0.582152 | 0.568568 | 2170.35 |
| `lgb_lowwind_l1_v2` | `lowwind` | 0.581692 | 0.568424 | 2176.05 |
| `lgb_gfs_only_l1_v2` | `gfs_only` | 0.578783 | 0.563495 | 2223.07 |
| `lgb_ldaps_only_l1_v2` | `ldaps_only` | 0.563533 | 0.550912 | 2360.70 |

해석:

- GFS-only가 LDAPS-only보다 명확히 높아, 현재 v2 구조에서도 GFS 80m/100m 계열이 더 강한 주력 신호임을 확인했다.
- 단독 GFS-only보다 GFS+disagreement가 높아, LDAPS는 단독 주력보다 GFS 보조/불확실성 신호로 쓰는 편이 낫다.
- low-wind와 group-highwind 후보는 GFS+disagreement보다는 낮지만 GFS-only보다 높아, 최종 ensemble 후보로 유지할 가치가 있다.
- 최종 `gbdt_weighted_ensemble_v2_insight`는 아직 만들지 않았다. 3차 SCADA gate와 최종 ensemble 단계에서 함께 평가한다.

생성 산출물:

- `reports/analysis_runs/gbdt_v2_stage2_candidates_audit_summary.csv`
- `reports/gbdt_v2_stage2_candidates_audit_report_ko.md`
- `open/lgb_gfs_only_l1_v2_submit.csv`
- `open/lgb_ldaps_only_l1_v2_submit.csv`
- `open/lgb_gfs_plus_disagreement_l1_v2_submit.csv`
- `open/lgb_lowwind_l1_v2_submit.csv`
- `open/lgb_group_highwind_l1_v2_submit.csv`

3차 실행 결과:

| candidate | feature / role | mean score | robust score | mean MAE |
|---|---|---:|---:|---:|
| `lgb_spatial_l1_generation_weighted_v2` | generation-weighted sample weight | 0.599365 | 0.584187 | 2158.11 |
| `lgb_spatial_l1_official_focus_v2` | official-eval focused sample weight | 0.593885 | 0.578885 | 2261.37 |
| `lgb_spatial_l1_g3_regularized_v2` | group 3 stronger regularization | 0.587792 | 0.572943 | 2121.18 |
| `lgb_spatial_l1_forward_interp_v2` | forward-only missing value policy | 0.586149 | 0.571064 | 2132.72 |
| `lgb_spatial_core_l1_v2` | reduced spatial core feature set | 0.581191 | 0.567667 | 2169.42 |
| `gbdt_shared_capacity_v2` | shared capacity-factor model | dashboard run 생성 | ensemble 후보 포함 | - |

SCADA probability gate 결과:

| gate | target | mean AUC | robust AUC | AP lift | gate |
|---|---|---:|---:|---:|---|
| cutout | `kpx_group_3` | N/A | N/A | N/A | fail |
| stopped | `kpx_group_1` | 0.823400 | 0.800272 | 5.879610 | pass |
| stopped | `kpx_group_2` | 0.827911 | 0.806654 | 7.931514 | pass |
| stopped | `kpx_group_3` | 0.763786 | 0.728873 | 8.059863 | pass |

해석:

- `generation_weighted` sample weight 후보가 3차 후보 중 가장 높았다.
- cutout classifier는 유효 fold가 부족해 gate를 통과하지 못했다.
- stopped classifier는 gate를 통과했지만, 이번 v2 완료 범위에서는 발전량 모델에 probability feature를 추가하지 않고 분석 산출물로 남겼다. 확률 feature 통합은 별도 구현/검증 비용이 커서 후속 개선으로 분리한다.
- `gbdt_shared_capacity_v2`는 group 3 ensemble에 소량 포함되어 diversity 후보로 활용됐다.

최종 ensemble 결과:

| run | mean score | mean MAE | 제출 파일 |
|---|---:|---:|---|
| `gbdt_weighted_ensemble_v2` | 0.591796 | 2108.47 | `open/gbdt_weighted_ensemble_v2_submit.csv` |
| `gbdt_weighted_ensemble_v2_insight` | 0.599230 | 2139.56 | `open/gbdt_weighted_ensemble_v2_insight_submit.csv` |

최종 `gbdt_weighted_ensemble_v2_insight` target별 non-zero weight:

| target | selected candidates |
|---|---|
| `kpx_group_1` | `cat_spatial_mae_v2_hardened` 0.1561, `lgb_gfs_plus_disagreement_l1_v2` 0.0458, `lgb_spatial_l1_official_focus_v2` 0.1536, `lgb_spatial_l1_generation_weighted_v2` 0.6444 |
| `kpx_group_2` | `cat_spatial_mae_v2_hardened` 0.1518, `lgb_spatial_l1_official_focus_v2` 0.2476, `lgb_spatial_l1_generation_weighted_v2` 0.5930, `lgb_spatial_l2_v2` 0.0034, `xgb_spatial_pseudohuber_v2` 0.0042 |
| `kpx_group_3` | `lgb_spatial_l1_official_focus_v2` 0.2466, `lgb_spatial_l1_generation_weighted_v2` 0.4738, `gbdt_shared_capacity_v2` 0.0923, `cat_highwind_mae_v2` 0.1873 |

최종 제출 파일 검증:

- shape: `(8760, 5)`
- NaN: 0
- 기간: `2025-01-01 01:00:00` ~ `2026-01-01 00:00:00`

## 남은 작업에 포함할 항목

아래 항목은 현재 모델에 부분 반영되었거나, 아직 미반영이지만 적용 가치가 충분한 항목이다.

### 1. 그룹3 저풍속 feature 명시화

현재 상태:

- v2는 group별 nearest/distance-weighted spatial wind feature를 이미 사용한다.
- 하지만 그룹3 저풍속 인사이트를 직접 표현하는 feature는 없다.

수정 계획:

- `features_gbdt_v2.py`에 low-wind feature 생성 함수를 추가한다.
- threshold는 우선 `3`, `4`, `5` m/s를 사용한다.
- group별 local wind 기준으로 아래 feature를 만든다.
  - `g{group}_low_wind_flag_{threshold}`
  - `g{group}_low_wind_deficit_{threshold}`
  - `g{group}_low_wind_grid_ratio_{threshold}`
- 대상 풍속 source:
  - `gfs_ws100`
  - `gfs_ws80`
  - `ldaps_ws50`
  - group별 distance-weighted/local nearest wind

후보 run:

- `lgb_lowwind_l1_v2`
- `cat_lowwind_mae_v2`
- `xgb_lowwind_abs_v2`

성공 기준:

- group 3 OOF score 개선 또는 fold score std 감소.
- 전체 robust score 악화 없음.
- 신규 low-wind 후보가 최종 ensemble에서 non-zero weight를 받는지 확인.

### 2. 그룹3 cut-out / 고풍속 feature 정교화

현재 상태:

- v2는 18/20/21/22m/s high-wind threshold, high-wind ratio, excess, cutout risk를 이미 사용한다.
- 하지만 SCADA 기준 그룹3 21m/s 이상 정지 패턴을 NWP 풍속과 보정해 연결하지는 않는다.

수정 계획:

- 기존 NWP high-wind feature는 유지하되, 그룹별 threshold 해석을 분리한다.
  - group 1: 18m/s 이후 감소 후보
  - group 2: 20m/s 이후 감소 후보
  - group 3: 18m/s 이후 급감, 21m/s 이후 cut-out 후보
- 그룹3 전용 high-wind local feature를 추가한다.
  - `g3_highwind_excess_18`
  - `g3_highwind_excess_20`
  - `g3_cutout_risk_21`
  - `g3_cutout_risk_22`
- NWP 풍속이 21m/s 이상이라는 이유만으로 예측값을 0으로 만드는 hard rule은 사용하지 않는다.

후보 run:

- `lgb_group_highwind_l1_v2`
- `cat_group_highwind_mae_v2`
- `xgb_group_highwind_abs_v2`

성공 기준:

- 고풍속 validation subset에서 MAE 감소.
- group 3 OOF score 개선.
- 일반 구간 score 악화가 전체 robust score를 해치지 않음.

### 3. GFS-LDAPS disagreement feature 정리

현재 상태:

- v2는 GFS-LDAPS 풍속/벡터/풍향 차이와 disagreement index를 사용한다.
- 하지만 특정 월에 2배/4배를 주는 수동 weighting은 검증 결론과 맞지 않는다.

수정 계획:

- `forecast_disagreement_index_weighted`처럼 월별 수동 2배/4배 weighting feature는 제거하거나 별도 ablation 후보로만 둔다.
- 기본 후보에서는 raw disagreement와 month interaction만 사용한다.
  - `gfs_ldaps_ws_abs_diff`
  - `gfs_ldaps_vector_diff`
  - `gfs_ldaps_direction_diff`
  - `forecast_disagreement_index`
  - `forecast_disagreement_index_x_month`
- month는 model이 interaction을 학습하게 두고, 사람이 배수를 고정하지 않는다.

후보 run:

- `lgb_disagreement_clean_l1_v2`
- `cat_disagreement_clean_mae_v2`
- `xgb_disagreement_clean_abs_v2`

성공 기준:

- 기존 disagreement 후보 대비 robust score 유지 또는 개선.
- fold별 score std 감소.
- 특정 월에만 과하게 맞는 현상 감소.

### 4. GFS-only / LDAPS-only atomic 후보 추가

현재 상태:

- v2는 GFS와 LDAPS feature를 함께 사용한다.
- GFS가 LDAPS보다 낫다는 인사이트를 ensemble 후보 구조로 직접 검증하지 않았다.

수정 계획:

- feature family를 추가한다.
  - `gfs_only`
  - `ldaps_only`
  - `gfs_plus_disagreement`
- 동일 rolling CV에서 같은 모델 family로 비교한다.

후보 run:

- `lgb_gfs_only_l1_v2`
- `lgb_ldaps_only_l1_v2`
- `cat_gfs_only_mae_v2`
- `cat_ldaps_only_mae_v2`
- `xgb_gfs_only_abs_v2`
- `xgb_ldaps_only_abs_v2`

성공 기준:

- GFS-only가 LDAPS-only보다 반복적으로 우수한지 확인.
- GFS-only 후보가 최종 ensemble에서 non-zero weight를 받는지 확인.
- LDAPS-only가 단독 성능은 낮아도 diversity 후보로 유효한지 residual correlation 확인.

### 5. 시간/월 feature 보강

현재 상태:

- v2는 `hour`, `hour_sin`, `hour_cos`, `month`, `month_sin`, `month_cos`, `is_winter`, `is_daytime_10_19`를 사용한다.
- 하지만 1월/12월만 별도로 잡는 feature와 daytime interaction은 없다.

수정 계획:

- `is_jan_or_dec` 추가.
- daytime interaction 추가.
  - `gfs_ws100_mean_x_daytime_10_19`
  - `gfs_ws80_mean_x_daytime_10_19`
  - `ldaps_ws50_mean_x_daytime_10_19`
  - `forecast_disagreement_index_x_daytime_10_19`
- interaction은 core wind/disagreement feature에만 제한해 feature 폭증을 피한다.

후보 run:

- `lgb_time_interaction_l1_v2`
- `cat_time_interaction_mae_v2`
- `xgb_time_interaction_abs_v2`

성공 기준:

- 10~19시 validation subset MAE 감소.
- 1월/12월 validation subset MAE 감소.
- 전체 robust score 악화 없음.

### 6. 풍향 feature 정리와 interaction 추가

현재 상태:

- v2는 풍향 `sin/cos`, `sector_W`, `sector_SW`, `sector_NW`, `is_favorable_wind_dir`를 사용한다.
- W/SW는 유효해 보이지만 NW는 그룹별 일관성이 약하다.
- 풍향 효과의 상당 부분은 풍속 차이와 섞여 있다.

수정 계획:

- 기본 후보에서는 `sector_W`, `sector_SW`를 유지한다.
- `sector_NW`, `is_favorable_wind_dir = W|SW|NW`는 ablation 대상으로 내린다.
- 풍속 x 풍향 interaction을 추가한다.
  - `gfs_ws100_mean_x_sector_W`
  - `gfs_ws100_mean_x_sector_SW`
  - `gfs_ws100_mean_x_wd_sin`
  - `gfs_ws100_mean_x_wd_cos`
  - `ldaps_ws50_mean_x_sector_W`
  - `ldaps_ws50_mean_x_sector_SW`

후보 run:

- `lgb_direction_interaction_l1_v2`
- `cat_direction_interaction_mae_v2`
- `xgb_direction_interaction_abs_v2`

성공 기준:

- W/SW sector validation subset에서 bias 감소.
- NW 제거 또는 분리 후 robust score 유지 또는 개선.
- direction interaction 후보가 ensemble에서 non-zero weight를 받는지 확인.

### 7. SCADA 기반 cut-out / stopped probability 후보

현재 상태:

- 기존 SCADA regime 분석과 `lightgbm_regime` 계열 run은 존재한다.
- 하지만 v2 atomic 후보에는 SCADA 기반 regime probability가 들어가지 않았다.

수정 계획:

- 먼저 SCADA 기반 pseudo-label을 fold-safe하게 생성한다.
  - `cutout_label`: 그룹3 SCADA 평균풍속 고풍속 + 저출력
  - `stopped_or_fault_suspected_label`: SCADA 풍속 충분 + 출력 0 근처
- NWP feature만으로 classifier를 학습한다.
  - output: `p_cutout`, `p_stopped_or_fault_suspected`
- 발전량 모델 feature로 probability만 추가한다.
- classifier 성능 gate를 통과하지 못하면 최종 ensemble 후보에 넣지 않는다.

필수 gate:

- OOF ROC-AUC
- PR-AUC
- Brier score
- probability calibration
- 발전량 OOF robust score 개선 여부

후보 run:

- `lgb_scada_cutout_l1_v2`
- `lgb_scada_stopped_l1_v2`

성공 기준:

- group 3 high-wind/stopped 의심 구간 MAE 감소.
- 전체 robust score 악화 없음.
- classifier 성능이 낮으면 후보를 폐기한다.

### 8. Phase 3 baseline 후보 hardened 재학습

현재 상태:

- `lgb_spatial_l1_v2`, `cat_spatial_mae_v2`, `xgb_spatial_abs_v2`는 Phase 3 최소 후보로 생성됐다.
- 이 3개 후보는 feature builder hardening 이전 산출물이다.
- 현재 v2 ensemble에서 높은 weight를 받았기 때문에, 같은 hardened schema로 다시 학습할 가치가 높다.

수정 계획:

- 기존 산출물은 덮어쓰지 않고 새 run id를 사용한다.
  - `lgb_spatial_l1_v2_hardened`
  - `cat_spatial_mae_v2_hardened`
  - `xgb_spatial_abs_v2_hardened`
- target별 feature schema, raw prediction, OOF prediction 저장 형식을 Phase 4 후보와 통일한다.

성공 기준:

- 기존 Phase 3 후보 대비 robust score 유지 또는 개선.
- group 3 score 악화 없음.
- hardened 후보가 최종 ensemble에서 기존 후보를 대체하거나 보조 weight를 받음.

### 9. Sample weight 후보 추가

현재 상태:

- 현재 v2 후보들은 기본적으로 uniform sample weight로 학습했다.
- 공식 metric은 actual >= capacity * 0.10 구간만 평가하지만, 학습은 모든 row를 같은 비중으로 사용한다.

수정 계획:

- 우선 아래 두 가지 sample weight 정책을 LightGBM 후보로 검증한다.

| policy | rule |
|---|---|
| `official_focus` | actual < 0.1 capacity row weight 0.2 |
| `generation_weighted` | `0.3 + 0.7 * clip(actual / capacity, 0, 1)` |

후보 run:

- `lgb_spatial_l1_official_focus_v2`
- `lgb_spatial_l1_generation_weighted_v2`
- 효과 확인 후 CatBoost/XGBoost 동등 후보

성공 기준:

- official_eval row에서 1-nMAE 개선.
- 전체 robust score 개선 또는 유지.
- 저발전 구간 성능 악화가 전체 prediction 안정성을 해치지 않음.

### 10. `spatial_core` 후보 학습

현재 상태:

- `train_gbdt_candidates_v2.py`에는 `spatial_core` feature family 선택 로직이 있다.
- 실제 학습한 후보는 `spatial_full`, `highwind`, `disagreement` 중심이다.

수정 계획:

- feature 수를 줄인 core 후보를 학습해 full feature가 noise를 포함하는지 검증한다.

후보 run:

- `lgb_spatial_core_l1_v2`
- `cat_spatial_core_mae_v2`
- `xgb_spatial_core_abs_v2`

성공 기준:

- group 3 score 개선 또는 fold score std 감소.
- full 후보와 residual correlation이 낮아 ensemble diversity에 기여.
- 최종 ensemble에서 non-zero weight를 받는지 확인.

### 11. Shared capacity-factor model

현재 상태:

- 모든 v2 후보는 target별 독립 모델이다.
- target별 독립 모델에서는 `group_id`, `group_capacity`가 상수라 제거했다.

수정 계획:

- 세 그룹을 long-format으로 합쳐 shared model을 학습한다.
- row는 특정 timestamp x group 구조로 둔다.
- target은 발전량 원값이 아니라 capacity factor를 사용한다.
- feature에는 아래를 포함한다.
  - `group_id`
  - `group_capacity`
  - group별 local weather
  - group별 nearest/distance-weighted weather

후보 run:

- `gbdt_shared_capacity_v2`

성공 기준:

- group 3 fold score 개선.
- 단독 성능이 낮더라도 ensemble에서 보조 weight를 받는지 확인.
- group 1/2 성능을 해치지 않음.

### 12. Missing value policy 비교

현재 상태:

- v2 default는 `interpolate=False`이고 native NaN handling을 사용한다.
- forward-fill 기반 optional interpolation 함수는 있지만 실제 후보 학습에서는 사용하지 않았다.
- `limit_direction="both"` 보간은 사용하지 않는다.

수정 계획:

- 아래 정책을 후보 단위로 비교한다.
  - native NaN 유지
  - forward-only interpolation
  - forecast-cycle 제한 interpolation
- train/test 또는 fold 경계를 넘는 비 causal 보간은 금지한다.

후보 run:

- `lgb_spatial_l1_forward_interp_v2`
- `cat_spatial_mae_forward_interp_v2`
- `xgb_spatial_abs_forward_interp_v2`

성공 기준:

- LDAPS 결측 시점 예측 안정성 개선.
- 전체 robust score 유지 또는 개선.
- 결측 처리 때문에 high-wind flag가 0으로 바뀌지 않음.

### 13. Hyperparameter 탐색 확장

현재 상태:

- group 3에는 더 보수적인 고정 hyperparameter를 적용했다.
- LightGBM/CatBoost/XGBoost 모두 target별 기본값은 다르지만, 넓은 탐색은 하지 않았다.

수정 계획:

- 우선 group 3 전용 regularization 후보를 소규모로 비교한다.
- 대규모 random search가 아니라, 현재 설정 주변의 작은 grid만 사용한다.
- 검토 대상:
  - LightGBM `num_leaves`, `min_child_samples`, `reg_lambda`
  - CatBoost `depth`, `l2_leaf_reg`
  - XGBoost `max_depth`, `min_child_weight`, `reg_lambda`

성공 기준:

- group 3 robust score 개선.
- fold score std 감소.
- 학습 시간이 과도하게 늘지 않음.

### 14. Objective/sample family 확장

현재 상태:

- 이미 실행한 objective:
  - LightGBM L1/L2/Huber
  - CatBoost MAE/RMSE
  - XGBoost absolute/pseudo-huber
- 아직 `fair` objective와 feature family별 전체 objective 조합은 실행하지 않았다.

수정 계획:

- 우선 성능이 좋은 feature family에만 objective를 추가한다.
- 모든 조합을 전수 학습하지 않는다.
- 후보 예시:
  - `lgb_spatial_fair_v2`
  - `lgb_highwind_huber_v2`
  - `xgb_disagreement_pseudohuber_v2`

성공 기준:

- 큰 residual이 많은 fold에서 score 개선.
- 전체 robust score 개선.
- 후보 수 증가 대비 ensemble 기여도가 명확함.

## 실행 순서

### Phase V2-0. 기존 v2 baseline hardened 재학습

목표:

- 기존 계획서의 최우선 미실행 항목을 먼저 처리한다.
- pre-hardening Phase 3 후보 3개를 hardened feature builder 기준으로 다시 만든다.

작업:

1. `lgb_spatial_l1_v2_hardened` 학습.
2. `cat_spatial_mae_v2_hardened` 학습.
3. `xgb_spatial_abs_v2_hardened` 학습.
4. 기존 Phase 3 후보와 OOF/test prediction 차이를 비교한다.

산출물:

- `lgb_spatial_l1_v2_hardened`
- `cat_spatial_mae_v2_hardened`
- `xgb_spatial_abs_v2_hardened`

### Phase V2-1. 저비용 feature 정리

목표:

- 새 학습 전에 위험한 feature를 정리하고, 구현 비용이 낮은 feature를 먼저 추가한다.

작업:

1. 월별 2배/4배 disagreement weighting 제거 또는 ablation 분리.
2. `is_jan_or_dec` 추가.
3. daytime interaction 추가.
4. W/SW direction interaction 추가.
5. `sector_NW`, `is_favorable_wind_dir` 사용 여부를 feature family로 분리.

산출물:

- `gbdt_feature_builder_v2_1_audit`
- `lgb_time_interaction_l1_v2`
- `lgb_direction_interaction_l1_v2`
- 필요 시 CatBoost/XGBoost 동등 후보

### Phase V2-2. GFS/LDAPS source ablation

목표:

- GFS가 실제로 더 강한 signal인지 rolling OOF에서 검증한다.

작업:

1. `gfs_only`, `ldaps_only`, `gfs_plus_disagreement` feature family 추가.
2. LightGBM부터 학습.
3. 개선 또는 diversity가 확인되면 CatBoost/XGBoost로 확장.

산출물:

- `lgb_gfs_only_l1_v2`
- `lgb_ldaps_only_l1_v2`
- `lgb_gfs_plus_disagreement_l1_v2`

### Phase V2-3. 그룹3 low-wind / high-wind 후보

목표:

- 그룹3 저풍속 많음, 18~21m/s 이후 급감 인사이트를 명시적으로 반영한다.

작업:

1. group-local low-wind feature 추가.
2. group-specific high-wind/cutout feature 추가.
3. LightGBM 후보로 먼저 검증.
4. 효과가 있으면 CatBoost/XGBoost 후보를 추가한다.

산출물:

- `lgb_lowwind_l1_v2`
- `lgb_group_highwind_l1_v2`
- 효과 확인 후 CatBoost/XGBoost 동등 후보

### Phase V2-4. SCADA probability 후보

목표:

- SCADA에서 보이는 cut-out/stopped 패턴이 NWP로 예측 가능한지 검증한다.

작업:

1. fold-safe SCADA pseudo-label 생성.
2. NWP-only classifier OOF 생성.
3. classifier gate 통과 시 power model 후보 생성.
4. gate 실패 시 보류한다.

산출물:

- `scada_cutout_classifier_v2_audit`
- `scada_stopped_classifier_v2_audit`
- 조건부 `lgb_scada_cutout_l1_v2`

### Phase V2-5. 기존 계획 승계 후보

목표:

- 기존 업그레이드 계획에서 남아 있던 후보를 v2 insight 후보와 같은 기준으로 검증한다.

작업:

1. sample weight 후보 추가.
2. `spatial_core` 후보 학습.
3. missing value policy 비교.
4. shared capacity-factor 후보 학습.
5. group 3 중심 hyperparameter 소규모 비교.
6. 성능 좋은 feature family에만 objective 추가.

산출물:

- `lgb_spatial_l1_official_focus_v2`
- `lgb_spatial_core_l1_v2`
- `gbdt_shared_capacity_v2`
- `lgb_spatial_l1_forward_interp_v2`
- 조건부 objective/hyperparameter 후보

### Phase V2-6. Ensemble 재생성

목표:

- 새 후보를 포함해 atomic-only robust ensemble을 다시 만든다.

작업:

1. 기존 `gbdt_weighted_ensemble_v2`는 보존한다.
2. 새 run id를 사용한다.
   - `gbdt_weighted_ensemble_v2_insight`
3. 후보 filtering:
   - robust score 하위 후보 제거
   - residual correlation이 너무 높은 중복 후보 제거
   - target별 max candidate weight 0.65 유지
   - target별 non-zero weight 최대 5개 유지
4. dashboard에는 한글 report만 등록한다.

성공 기준:

- 평균 robust score 개선.
- group 3 robust score 악화 없음.
- fold score std 증가가 과도하지 않음.
- 제출 파일 shape `(8760, 5)`, NaN 0.

## 보류 항목

아래 항목은 적용 가치가 낮거나, 직접 적용하면 위험하거나, 구현 대비 검증 비용이 커서 현재 단계에서는 보류한다.

### 1. NWP 풍속 hard rule

보류 내용:

- `GFS ws100 >= 21`이면 group 3 예측을 0으로 강제.
- `LDAPS ws50 >= 21`이면 group 3 예측을 0으로 강제.

보류 이유:

- SCADA 21m/s와 NWP 21m/s는 같은 의미가 아니다.
- hard rule은 특정 test 시점에서 큰 오차를 만들 수 있다.
- classifier 또는 estimated SCADA wind 방식이 더 안전하다.

### 2. 월별 disagreement 2배/4배 hard weighting

보류 내용:

- 1월/7월 disagreement 4배.
- 2/3/5/12월 disagreement 2배.

보류 이유:

- 검증 결론상 정확한 2배/4배는 재현되지 않았다.
- raw disagreement와 month interaction을 모델에 주는 방식이 더 안전하다.

### 3. NW를 공통 유리 풍향으로 취급

보류 내용:

- `is_favorable_wind_dir = W | SW | NW`를 기본 핵심 feature로 유지.

보류 이유:

- W/SW는 비교적 강하지만 NW는 그룹별 일관성이 약하다.
- NW는 별도 ablation 후보로만 다룬다.

### 4. NWP 기반 stopped/fault hard flag

보류 내용:

- NWP 풍속만 보고 `stopped_or_fault` flag를 직접 생성.

보류 이유:

- stopped/fault는 기상만으로 설명되지 않을 수 있다.
- classifier OOF 성능 gate 없이 hard feature로 넣으면 noise가 될 가능성이 크다.

### 5. 전수 조합 학습

보류 내용:

- 모든 feature family x model family x objective 조합 전수 학습.
- large random hyperparameter search.

보류 이유:

- 학습 시간이 크게 늘어난다.
- 현재는 인사이트별 효과를 분리해야 하므로 작은 후보 단위 실험이 더 낫다.

### 6. Smoothing / post-processing grid search

보류 내용:

- rolling mean smoothing 비율 grid search.
- 월별/시간대별 후처리 보정 grid search.
- group별 clipping upper bound 재탐색.

보류 이유:

- 현재는 feature/model 후보의 일반화 성능을 먼저 분리해야 한다.
- post-processing은 validation에 쉽게 과적합될 수 있다.
- clipping 정책은 기존 audit에서 기본 `capacity` 유지로 결정했다.

### 7. 기존 `gbdt_weighted_ensemble` 이름 덮어쓰기

보류 내용:

- 새 v2 insight run이 생성되더라도 기존 `gbdt_weighted_ensemble` 산출물을 덮어쓰지 않는다.

보류 이유:

- 기존 run은 비교 기준으로 남겨야 한다.
- 새 후보는 `gbdt_weighted_ensemble_v2_insight`처럼 별도 run id로 검증한 뒤 승격 여부를 판단한다.

### 8. SCADA 분석 dashboard 구조 변경

보류 내용:

- SCADA 분석 dashboard UI/구조 변경.
- 독립 데이터 분석 run 재구성.

보류 이유:

- 이 문서의 범위는 예측 모델과 ensemble 개선이다.
- SCADA probability feature는 포함하지만, 분석 dashboard 구조 변경은 별도 작업으로 분리한다.

## 완료 상태와 다음 후보 작업

v2 계획의 1차, 2차, 3차 실행은 완료됐다.

완료 산출물:

- `open/gbdt_weighted_ensemble_v2_insight_submit.csv`
- `open/gbdt_weighted_ensemble_v2_insight_models/`
- `reports/gbdt_weighted_ensemble_v2_insight_report_ko.md`
- `reports/analysis_runs/gbdt_v2_stage3_candidates_audit_summary.csv`
- `reports/analysis_runs/scada_cutout_classifier_v2_audit_summary.csv`
- `reports/analysis_runs/scada_stopped_classifier_v2_audit_summary.csv`

후속 개선 후보:

1. stopped classifier probability를 OOF-safe feature로 발전량 모델에 통합한다.
2. cutout pseudo-label 정의를 완화하거나 fold window를 재설계해 유효 fold를 확보한다.
3. `generation_weighted` sample-weight 후보를 CatBoost/XGBoost 계열에도 확장한다.
4. 최종 ensemble의 group 3 score 개선을 위해 high-wind/SCADA stopped feature를 별도 후보로 분리한다.
