# GBDT Weighted Ensemble Upgrade Plan V8 — Selective External Rescue

작성일: 2026-07-18

상태: Phase 0~4 실행 완료 — `CLOSED_INSUFFICIENT_CONFIRMATORY_EVIDENCE`; Phase 5~6 미개방

주 대상: `kpx_group_3`

Open-Meteo: 전면 제외

외부 데이터: GEFS·KMA-safe·ECMWF만 local 실험 허용, submission-grade provenance 승인 전 제출 금지

실행 요약:

- Phase 0 integrity gate: `PASS`
- F1 direct discovery survivor: `ecmwf_det`, `ecmwf_det_enfo`
- F2 matched residual survivor: `ecmwf_det` (`External - Base-only` total `+0.006007`, FiCR `+0.009614`)
- Phase 2 detector selection: `INSUFFICIENT_CONFIRMATORY_EVIDENCE` (`26` positive rows < frozen minimum `50`)
- Phase 3·4: policy/confirmation 미개방, F3 outcome read·fit·bootstrap 모두 `0`
- promotion/submission/test prediction: 미승인

기준선:

- 인과 anchor: 동일 GFS+LDAPS feature·family·objective·weighting을 재현한 native 모델
- composition anchor: `gbdt_weighted_ensemble_v3`
- 실제 제출 점수: total `0.6291529638`, `1-nMAE=0.8698336600`, `FiCR=0.3884722676`
- 팀 benchmark: `NEXT_SUBMIT_coordinate_spatial_gridcoords_w0p30`, public `0.6337835672` — exact prediction 파일 확보 전 descriptive only

> V8의 질문은 “외부 데이터가 hard failure를 더 잘 탐지하는가?”가 아니다. 먼저 GFS+LDAPS 발전량 예측이 실패한 행에서 외부 데이터가 실제 예측을 반복적으로 복구하는지 확인하고, 복구되는 행의 inference-safe 공통점을 찾은 뒤, 그 조건에서만 외부 데이터를 제한적으로 사용했을 때 전체 공식 점수가 개선되는지 검증한다.

## 1. V8 핵심 가설

V8은 다음 인과 사슬을 순서대로 검증한다.

```text
GFS+LDAPS hard failure가 존재한다
  -> 외부 데이터가 그중 일부를 실제로 복구한다
  -> 복구되는 행에는 forecast-time observable 공통점이 있다
  -> 그 공통점을 fold 밖에서 탐지할 수 있다
  -> 탐지된 행에만 bounded external correction을 적용하면
     base-only correction보다 공식 점수가 개선된다
```

Detector부터 만들지 않는다. Oracle hard-row benefit audit에서 외부 데이터의 실제 복구 여지가 확인되지 않으면 V8을 즉시 닫는다.

V8의 primary causal contrast는 다음이다.

```text
External incremental benefit
  = Conditional external correction
  - Matched conditional base-only correction
```

`External - Anchor`만으로는 residual modeling, calibration, regression-to-mean과 외부 데이터 효과가 섞이므로 승격 근거로 사용하지 않는다.

## 2. V6·V7·G3 Version A와의 차이

| Lineage | Trigger 또는 label | 외부 데이터 역할 | 종료 결과 |
|---|---|---|---|
| V6 Phase 4A | 2% capacity correction으로 회복 가능한 FiCR 실패 | 오류 detector feature | strong pass 0/4 |
| V7 | 자연 결측 또는 GFS-LDAPS gap | fallback·source arbitration | 자연 결측 근거 부족, 독립 consensus 부족 |
| G3 Version A | 외부 feature의 global/family transfer | 발전량 predictor feature | A4 point estimate 미재현, A5 HOLD |
| **V8** | GFS+LDAPS hard failure이면서 외부 예측이 실제로 개선되는 행 | hard row에서만 bounded prediction rescue | Phase 2 evidence floor 미달로 Phase 3·4 미개방 |

GFS-LDAPS gap은 V8의 deterministic trigger가 아니다. Native failure detector의 여러 inference-safe feature 중 하나이거나 진단 slice로만 사용한다.

## 3. 범위와 closure

### 3.1 G3-first

V8 core는 G3만 학습·보정한다.

- G3에서만 기존 외부 데이터 신호가 관측됐다.
- G1/G2는 모든 composition에서 V3 prediction과 exact parity를 유지한다.
- G3가 최종 promotion gate를 통과한 뒤에만 별도 V8.x lineage로 G1/G2 transfer를 검토한다.

### 3.2 유지할 closure

- V6 Phase 4A의 cap2 recoverable-error detector를 동일 label로 반복하지 않는다.
- V7 missingness fallback과 high-gap arbitration을 V8 primary branch로 다시 열지 않는다.
- G3 Version A의 CatBoost external diversity를 그대로 승격하지 않는다. A5 동일 환경 2-seed 확인에서 재현에 실패했다.
- XGBoost external branch는 native replay integrity가 복구되기 전까지 닫는다.
- Cat/XGB alpha sweep과 external feature 실험을 결합하지 않는다.
- Open-Meteo, target-time observation, SCADA actual state를 사용하지 않는다.

### 3.3 초기 외부 block discovery pool

F1 discovery-only에서 기존 완전 OOF artifact를 재사용해 다음 block을 screening한다.

```text
gefs_mean
gefs_spread
kma_safe
ecmwf_det
ecmwf_enfo
ecmwf_det_enfo
```

동일 LightGBM native replay와 block별 external LightGBM만 비교한다. F1 결과로 최대 2개 block만 Phase 1 paired residual 학습에 연다. Cat external package는 descriptive reference만 허용한다.

## 4. Metric·label contract

모든 threshold와 부등호는 Phase 0에서 hash와 함께 동결한다.

### 4.1 Official population

```text
official = actual >= 0.10 * capacity
```

### 4.2 FiCR unit price

```text
error_rate <= 0.06  -> 4
error_rate <= 0.08  -> 3
error_rate >  0.08  -> 0
```

`8%` 경계에는 반드시 strict `>`를 사용한다.

### 4.3 Primary hard row

```text
anchor_signed_error_rate = (anchor_oof - actual) / capacity
anchor_error_rate = abs(anchor_signed_error_rate)

hard_primary = official & (anchor_error_rate > 0.08)
hard_over = official & (anchor_signed_error_rate > 0.08)
hard_under = official & (anchor_signed_error_rate < -0.08)
```

Canonical cohort 이름은 `official_error_gt_8`로 고정한다.

### 4.4 Diagnostic cohorts

```text
near_8      = official & (0.07 < anchor_error_rate <= 0.09)
severe_hard = official & (anchor_error_rate > 0.12)
```

`12%`는 diagnostic only이며 승격 threshold로 사용하지 않는다.

Secondary tail은 outer-training row 기준 quantile을 사용한다.

```text
hard_top20_nmae
  = official rows ranked by anchor_error_rate, top 20% of row count

row_ficr_loss_mass
  = actual * (4 - anchor_unit_price)

hard_top20_ficr_loss
  = official rows ranked by row_ficr_loss_mass, top 20% of row count
```

Held-out validation threshold는 해당 outer-training history에서 계산한 quantile을 고정 적용한다. Test에는 actual-based diagnostic cohort label을 만들지 않는다. 누적 loss mass 20%로 cohort를 정의하지 않는다.

### 4.5 Error gain과 materiality

각 candidate `X`에 대해 다음을 계산한다.

```text
error_rate_X = abs(prediction_X - actual) / capacity
error_gain_X_vs_anchor = anchor_error_rate - error_rate_X

external_incremental_error_gain
  = error_rate_base_only - error_rate_external
```

진단 threshold:

```text
error_gain > 0.000  -> improved_any
error_gain >= 0.005 -> improved_material, primary material threshold
error_gain >= 0.010 -> improved_strong
error_gain <= -0.005 -> harmed_material
```

반드시 다음을 함께 기록한다.

- `improved_any_rate`
- `improved_material_rate`
- `improved_strong_rate`
- `harmed_material_rate`
- mean·median·P10 error gain
- actual-weighted error gain
- FiCR migration count와 actual-weighted migration value

### 4.6 External-help label namespaces

Direct external forecast와 matched residual pair의 label을 섞지 않는다. 모든 label row에는 `help_label_source`를 저장한다.

#### Phase 1A discovery labels

기존 same-family direct model의 잠재력 screening 전용이다.

```text
discovery_help_vs_anchor_ficr_any = (
    hard_primary
    & (direct_external_unit_price > native_anchor_unit_price)
)

discovery_help_vs_anchor_nmae_material = (
    hard_primary
    & (
        native_anchor_error_rate
        - direct_external_error_rate
        >= 0.005
    )
)

help_label_source = direct_external_forecast
```

이 label은 external block screening에만 사용하며 deployment detector target이 될 수 없다.

#### Phase 1B residual labels

Matched base-only/external residual prediction으로 다시 만든다.

```text
residual_help_vs_anchor_ficr_any = (
    hard_primary
    & (external_residual_unit_price > anchor_unit_price)
)

residual_help_vs_anchor_nmae_material = (
    hard_primary
    & (
        anchor_error_rate
        - external_residual_error_rate
        >= 0.005
    )
)

incremental_external_help_vs_base_only_ficr_any = (
    hard_primary
    & (
        external_residual_unit_price
        > base_only_residual_unit_price
    )
)

incremental_external_help_vs_base_only_nmae_material = (
    hard_primary
    & (
        base_only_residual_error_rate
        - external_residual_error_rate
        >= 0.005
    )
)

help_label_source = matched_external_residual
```

Primary detector target은 `incremental_external_help_vs_base_only_ficr_any`다. FiCR label에는 `0.005` error-gain 조건을 붙이지 않는다. 실제 발전량 가중 FiCR gain은 다음 continuous value로 학습·평가한다.

```text
incremental_ficr_gain_mass
  = actual * (
      external_residual_unit_price
      - base_only_residual_unit_price
    )
```

Secondary detector target은 `incremental_external_help_vs_base_only_nmae_material`이다. Direct/residual 및 FiCR/nMAE label overlap을 별도 보고한다.

## 5. Prediction·cross-fitting contract

Label 생성에 사용하는 모든 prediction은 해당 행의 actual을 학습하지 않은 prediction이어야 한다.

```text
anchor_oof_prediction
native_family_oof_prediction
external_family_oof_prediction
base_only_residual_oof_prediction
external_residual_oof_prediction
stopped_probability
family prediction context
```

Forward evaluation은 다음으로 고정한다.

```text
F1 direct discovery:
  기존 same-family direct external OOF로 block screening만 수행
  matched residual prediction은 생성하지 않음

F2 matched-residual discovery/selection:
  F1 OOF residual history로 matched residual pair 학습 -> F2 prediction

F3 held-out accept/reject:
  F1+F2 OOF residual history로 재학습
  -> F2 evidence로 동결한 single policy만 F3에 적용

Test inference:
  full OOF history로 frozen winner refit -> test prediction
```

G3 anchor·family의 leakage-safe OOF는 F1 validation 시작점인 `2023-07-01`부터만 존재한다. 따라서 F1 matched residual을 위한 pre-F1 inner OOF를 임의로 만들지 않으며, in-sample anchor/family prediction으로 대체하지 않는다. F2는 selection evidence이고 F3만 held-out policy evidence다. F2+F3 pooled 점수는 descriptive only이며 독립 confirmation으로 해석하지 않는다.

Outer-training 내부 label이 추가 prediction model을 요구하면 inner-OOF로 생성한다. Actual, residual, error rate, FiCR class는 detector inference feature에 들어갈 수 없다.

## 6. Phase별 실행 요약

V8은 총 7개 Phase다.

| Phase | 목적 | 최대 신규 forecast run | 최대 detector run | policy/audit run | 실제 제출 |
|---|---|---:|---:|---:|---:|
| 0 | 계약·무결성·후보 freeze | 0 | 0 | 2 | 0 |
| 1 | Oracle hard-row benefit과 paired residual audit | 3 | 0 | 2 | 0 |
| 2 | 공통 조건·factorized/joint detector | 0 | 5 | 2 | 0 |
| 3 | bounded conditional policy nested 평가 | 0 | 0 | 최대 30 policy | 0 |
| 4 | paired confirmation·bootstrap | 2 | 최대 2 | 3 | 0 |
| 5 | portfolio·test distribution·final refit | 1 | 1 | 2 | 0 |
| 6 | 정보획득형 public 확인·closeout | 0 | 0 | 1 | 0~3 |
| **최대 합계** | 모든 gate가 열린 경우 | **6** | **8** | gate로 축소 | **0~3** |

Forecast artifact run과 내부 model fit 수를 별도로 기록한다. Phase 1은 residual artifact `3개 × F2/F3 2 fit = 6 fit`, Phase 4는 confirm artifact `2개 × F2/F3 2 fit = 4 fit`으로 Phase 0~4 총 `5 artifact run / 10 residual LightGBM fit`이다. 여섯 번째 forecast run은 Phase 5 final refit에 남겨 둔다. V3 Cat/XGB/LGB base family nested refit은 V8 budget에 포함하지 않고 실행하지 않는다.

## 7. Phase 0 — Contract, integrity, and hypothesis freeze

신규 forecast 학습: **0개**

### 7.1 Teacher-blind contract freeze

Actual과 residual을 열기 전에 다음을 동결한다.

- external source availability·cutoff·feature lineage
- G3 target scope
- hard/near/severe/top20 label 식
- `0.005`, `0.010` error-gain threshold
- candidate discovery pool과 최대 survivor `2개`
- detector feature allowlist
- direct discovery/residual/incremental label namespace·source contract
- A/B/C/D arm schema와 `D-B`, `D-A` primary contrast
- residual model objective·complexity·weighting
- `configs/gbdt_v8_residual_contract.json`의 exact 52 native/context feature order와 ECMWF physical-only delta
- F1 matched residual `UNAVAILABLE_NO_PRE_F1_OOF_CONTEXT`, F2/F3-only fit chronology
- blend weight와 shift cap catalog
- F2/F3 single-policy tie-break와 F3 accept/reject-only contract
- promotion tolerance·hard-cohort·distribution guard
- seed robustness의 material opposite threshold
- Open-Meteo forbidden scan

Teacher-blind config hash를 만든 뒤 Phase 0B의 actual-based audit가 이를 바꾸지 못하게 한다.

다음 수치는 candidate 결과를 보기 전 contract에 고정한다.

| 계약 | 동결값 |
|---|---:|
| nMAE material error gain | `0.005` |
| strong error gain | `0.010` |
| Phase 1 discovery positive | `100 rows`, `20 days` |
| discovery oracle portfolio gain | `+0.0003` |
| D-A promotion gain | `+0.0003` |
| D-B incremental promotion gain | `+0.0002` |
| availability flag capture-drop block | `0.10` |
| opposite D-B portfolio delta | `-0.0002` |
| opposite D-B FiCR delta | `-0.0004` |
| opposite hard-cohort delta | `-0.0010` |
| F3 policy count | `1` |

Residual LightGBM은 `regression_l1`, fixed `200 trees`, learning rate `0.03`, leaves `15`, depth `4`, min child `96`, subsample `0.90`, colsample `0.75`, L1 `0.10`, L2 `4.0`, max bin `127`, seed `42`, deterministic/force-col-wise, `n_jobs=4`, no early stopping으로 고정한다. Weight는 mixed `A2.25/B0.25`를 stage fit history에서만 normalization한다. 정확한 feature 목록·artifact path·fit budget은 별도 residual contract hash로 동결한다.

### 7.2 Integrity audit

- OOF key exact match와 timestamp uniqueness
- anchor/native/external actual·capacity exact alignment
- candidate별 clipping `0 <= prediction <= capacity`
- 동일 family replay compatibility
- source feature schema·height·unit·cutoff
- G1/G2 exact parity path
- external candidate artifact의 seed·library·environment fingerprint
- submission-grade provenance와 local-only 상태 분리

### 7.3 산출물

```text
configs/gbdt_v8_hard_row_contract.json
configs/gbdt_v8_external_candidate_catalog.json
reports/analysis_runs/gbdt_v8_integrity_audit.json
reports/analysis_runs/gbdt_v8_candidate_inventory.csv
```

Integrity 실패 시 `BLOCKED_INTEGRITY`로 종료한다.

## 8. Phase 1 — Oracle hard-row benefit and paired residual audit

신규 forecast 학습: **최대 3개**

### 8.1 F1 same-family oracle screening

기존 G3 LightGBM native/external OOF를 사용한다.

```text
native LGB vs GEFS mean LGB
native LGB vs GEFS spread LGB
native LGB vs KMA-safe LGB
native LGB vs ECMWF DET LGB
native LGB vs ECMWF ENFO LGB
native LGB vs ECMWF DET+ENFO LGB
```

F1 hard row에서 `discovery_help_vs_anchor_*` prevalence, gain·harm, FiCR recovery mass와 oracle policy upper bound를 계산한다. F1 결과로 최대 2개 external block을 동결한다. F2/F3 결과를 보고 Phase 1 candidate를 추가할 수 없다.

### 8.2 Matched residual forecast runs

동일한 residual architecture를 사용한다.

```text
v8_g3_residual_base_only_seed42
v8_g3_residual_ext_<survivor_1>_seed42
v8_g3_residual_ext_<survivor_2>_seed42
```

Base-only 입력:

- residual contract에 동결된 GFS·LDAPS physical/time feature `41개`
- V3 anchor prediction CF
- fold-safe Cat/LGB/XGB prediction CF와 family disagreement `10개`

`scada_stopped_classifier_v2_audit_predictions.csv`는 outer-valid stopped label이 early-stopping iteration 선택에 관여하므로 V8 residual feature에서 제외한다. Stopped probability는 별도 chronology-safe cache와 budget이 승인된 후에만 ablation으로 재검토한다.

External residual model은 정확히 같은 입력·objective·hyperparameter에 frozen external block만 추가한다. Feature order와 dtype 차이도 manifest에 기록한다.

각 run은 다음 prediction을 생성한다.

```text
F1: UNAVAILABLE_NO_PRE_F1_OOF_CONTEXT, prediction row 0
F2: aligned F1 OOF 4,416 rows fit -> F2 4,368 rows prediction
F3: aligned F1+F2 OOF 8,784 rows fit -> F3 4,410 rows prediction
FINAL: promotion 이후 full OOF history refit -> test prediction
```

F1 inner-OOF prediction 없이 in-sample residual prediction으로 external-help label을 만들 수 없다. Training label은 repository의 signed residual 열을 재사용하지 않고 `(actual - anchor_prediction) / 21000`으로 재계산한다.

### 8.3 Oracle audit metrics

세 수준을 분리한다.

```text
Level A: oracle external switch
  actual을 알고 external이 더 좋은 행만 선택하는 비현실적 상한

Level B: hard-row constant blend
  outer-train에서 고른 fixed weight를 held-out hard row에 적용

Level C: matched residual pair
  base-only residual vs external residual
```

Oracle은 가능성 진단일 뿐 promotion evidence가 아니다.

### 8.4 Phase 1 opening gate

Phase 1A의 F1 discovery gate는 다음과 같다.

- `discovery_help_vs_anchor_ficr_any` positive `>=100 rows`와 `>=20 distinct days`
- mean error gain `>0`
- actual-weighted FiCR migration net value `>0`
- `improved_material_rate > harmed_material_rate`
- oracle portfolio-equivalent total gain `>=+0.0003`

Phase 1B의 첫 held-out F2 progression gate는 다음과 같다.

- matched external residual의 official score가 base-only residual보다 나쁘지 않음
- `external_incremental_error_gain`의 actual-weighted mean `>0`
- external incremental FiCR migration net value `>0`
- material-help mass에서 `External - Base-only >0`

Positive가 100행 또는 20일에 못 미치지만 oracle portfolio-equivalent gain이 `+0.0003` 이상이면 승격하지 않고 `INSUFFICIENT_FREQUENCY_HIGH_VALUE`로 기록한다. 희소 고가치 사건은 현재 V8 제출 정책이 아니라 다음 lineage의 descriptive evidence다.

후보가 하나도 통과하지 못하면 `CLOSED_NO_ORACLE_EXTERNAL_BENEFIT`로 종료한다.

### 8.5 산출물

```text
reports/analysis_runs/gbdt_v8_hard_row_oracle_metrics.csv
reports/analysis_runs/gbdt_v8_hard_row_oracle_migration.csv
reports/analysis_runs/gbdt_v8_discovery_help_labels.parquet
reports/analysis_runs/gbdt_v8_incremental_residual_help_labels.parquet
reports/analysis_runs/gbdt_v8_paired_residual_metrics.csv
configs/gbdt_v8_phase2_survivors.json
```

## 9. Phase 2 — Common-condition discovery and detector comparison

신규 forecast 학습: **0개**

Detector artifact run: **최대 5개**

### 9.1 F1 direct common-condition discovery

Detector에 앞서 F1 direct-discovery help 행의 공통점을 descriptive로 기술한다. 이 label은 deployment detector target으로 사용하지 않는다.

- predicted CF, wind speed, direction sector, hour·season
- family disagreement
- GFS-LDAPS disagreement
- external-native prediction delta
- external–GFS/LDAPS distance와 ensemble spread

Univariate와 사전 정의된 bivariate slice만 사용한다. 행 `>=100`, distinct day `>=20`을 만족하는 slice만 descriptive 후보가 될 수 있다. `month == 특정 월`처럼 과거 사건을 직접 암기하는 rule은 금지한다.

Deployment detector selection은 F2 matched-residual label로만 수행한다. Detector candidate 선택용 chronology는 다음으로 동결한다.

```text
F2-D1 train: 2024-01-01 <= timestamp < 2024-05-01
F2-D1 valid: 2024-05-01 <= timestamp < 2024-07-01
F3 refit: all F2 matched labels -> predict F3
```

### 9.2 Hard detector

외부 데이터 없이 anchor failure를 예측한다.

```text
p_hard_over
p_hard_under
p_hard_any
```

입력은 GFS·LDAPS weather, anchor/family prediction context와 time feature만 허용한다. GFS-LDAPS gap은 feature일 수 있지만 trigger는 아니다.

### 9.3 Help detector

두 구조를 필수 비교한다.

#### Factorized gate

```text
gate_factorized
  = P(hard | native inference-safe X)
  * P(
      incremental external help vs base-only
      | hard, native + external inference-safe X
    )
```

`p_help`는 actual hard row에서 학습한다. Train/inference cohort shift를 보고한다.

#### Joint gate

```text
use_external
  = incremental_external_help_vs_base_only_ficr_any
gate_joint = P(use_external | native + external inference-safe X)
```

두 확률의 calibration error가 곱해지는 factorized 구조와 희소 positive를 직접 학습하는 joint 구조를 F2-D1에서 비교한다. F2-D1 valid evidence로 detector/policy를 하나 고정하고 F2 전체로 refit해 F3에 단 한 번 적용한다. F3에서 factorized와 joint를 동시 비교해 winner를 재선정하지 않는다.

`predicted_hard_control`은 F2-D1 train 내부에서 chronological hard prediction을 생성할 수 있을 때만 열며, 최대 1개 run으로 제한한다. F3에 임의 추가할 수 없다.

### 9.4 Detector families

```text
factorized_logistic
factorized_shallow_lgb
joint_logistic
joint_shallow_lgb
predicted_hard_control  # conditional max 1
```

Shallow LightGBM은 leaves·depth·minimum leaf를 동결하고 inner-OOF calibration을 사용한다. Default unconstrained GBDT는 금지한다.

### 9.5 Inference-safe feature contract

- GFS·LDAPS wind·direction·dispersion
- predicted CF와 hour/month/season
- Cat/LGB/XGB OOF prediction과 disagreement
- external prediction minus native prediction
- external–GFS 및 external–LDAPS vector distance
- GEFS/ENFO spread
- `external_available_flag`
- `fallback_cycle_flag`
- bounded forecast-lead category

SCADA actual state, actual output band, residual, error rate, FiCR class와 target-time observation은 금지한다.

다음 metadata는 detector feature로 금지한다.

- raw issue datetime
- raw availability datetime
- absolute calendar lead
- source collection timestamp
- provider file sequence처럼 기간 identity를 직접 나타내는 값

Primary detector는 availability flag를 제외한 physical feature로 평가한다. Secondary ablation만 bounded availability flag를 추가한다. Availability-aware model만 detector gate를 통과하고 physical-only model은 통과하지 못하거나, flag 제거 시 top-10% incremental FiCR gain-mass capture가 `0.10` 이상 하락하면 `BLOCKED_AVAILABILITY_PATTERN_DEPENDENCE`로 닫는다.

### 9.6 Detector gate

Primary는 operational value이며 AUC 단독으로 승격하지 않는다.

- mean ROC-AUC `>=0.65`
- each held-out ROC-AUC `>=0.60`
- each held-out PR-AUC lift `>=1.5`
- top-10% actual-weighted `incremental_ficr_gain_mass` capture `>=0.25`
- precision lift at 5%·10% coverage 기록, primary 10%
- F2-D1 valid capture 양수와 frozen F3 capture 양수
- Brier score·ECE와 gate probability distribution 기록
- held-out label positive가 50행 미만이거나 10일 미만이면 `INSUFFICIENT_CONFIRMATORY_EVIDENCE`

어느 detector도 통과하지 못하면 `CLOSED_UNDETECTABLE_EXTERNAL_HELP`로 종료한다.

### 9.7 산출물

```text
configs/gbdt_v8_detector_catalog.json
reports/analysis_runs/gbdt_v8_detector_operating_points.csv
reports/analysis_runs/gbdt_v8_detector_row_scores.parquet
reports/analysis_runs/gbdt_v8_detector_calibration.csv
reports/analysis_runs/gbdt_v8_common_condition_slices.csv
reports/analysis_runs/gbdt_v8_availability_ablation.csv
reports/analysis_runs/gbdt_v8_detector_decision.json
```

## 10. Phase 3 — Bounded conditional policy evaluation

신규 forecast 학습: **0개**

Deterministic policy: **최대 30개**

### 10.1 Prediction mechanisms

External feature가 gate와 residual model 중 어디에서 기여했는지 분리하기 위해 동일 held-out row에서 네 arm을 비교한다.

```text
A. Anchor

B. Native-only gate
   + Base-only residual
   # gate와 residual 모두 external-free

C. External-aware gate
   + Base-only residual
   # external gate contribution

D. External-aware gate
   + External residual
   # full V8 policy
```

효과는 다음으로 분해한다.

```text
External gate contribution     = C - B
External residual contribution = D - C
Total external contribution    = D - B
Deployment improvement         = D - A
```

Primary causal contrast는 `D - B`, deployment contrast는 `D - A`다. Phase 1A direct external forecast는 discovery control일 뿐 Phase 3 promotion arm이 아니다.

### 10.2 Bounded correction

```text
raw_shift = candidate_prediction - anchor_prediction

bounded_shift = clip(
    raw_shift,
    -max_shift_ratio * capacity,
    +max_shift_ratio * capacity,
)

final = clip(
    anchor_prediction
    + gate * weight * bounded_shift,
    0,
    capacity,
)
```

Frozen catalog:

```text
weight = {0.05, 0.10, 0.15, 0.20}
max_shift_ratio = {0.10, 0.15, 0.20}
coverage budget = {0.05, 0.10, 0.20}
```

모든 조합을 무차별 평가하지 않는다.

1. `weight=0.10`, `max_shift_ratio=0.15`, `coverage=0.10` fixed control로 gate×arm을 screening한다.
2. F2-D1 train/valid에서 detector·arm·weight·cap·coverage를 평가한다.
3. F2-D1 valid 결과만으로 F3 평가 policy를 정확히 1개 선택한다.
4. External block·detector·arm·weight·cap·coverage의 tie-break 순서를 Phase 0에서 고정한다.
5. F3는 frozen policy의 accept/reject만 수행한다. F3 결과로 component·weight·cap·coverage를 변경하거나 둘 중 더 높은 후보를 winner로 선택할 수 없다.
6. 둘째 후보는 `EXPLORATORY_NEXT_LINEAGE`로 분리하며 V8 F3 winner 경쟁에 넣지 않는다.
7. F2/F3 결과를 본 뒤 새로운 threshold·weight·cap을 추가하면 별도 exploratory lineage다.

### 10.3 Policy metrics

- official total, 1-nMAE, FiCR
- G3 score와 full portfolio score를 분리
- `C-B`, `D-C`, `D-B`, `D-A` paired delta
- hard_over/hard_under/near_8/severe/top20 cohort
- actual-weighted FiCR migration matrix
- correction coverage·magnitude·sign
- improved/harmed material mass
- gate별 external source usage
- daily·monthly prediction volume과 upper-tail frequency

## 11. Phase 4 — Paired confirmation and robustness

신규 forecast 학습: **최대 2개**

Detector confirmation: **최대 2개**

F2-D1 valid evidence로 동결되어 F3에 단 한 번 적용된 single policy에 대해 second perturbation을 실행한다. 이 단계는 새 policy를 선택하는 confirmation이 아니라 frozen F3 policy의 seed·resampling robustness check다.

```text
v8_g3_residual_base_only_confirm_seed20260718
v8_g3_residual_external_confirm_seed20260718
```

같은 environment fingerprint, feature schema, fold, early-stopping, clipping과 sample weighting을 사용한다. Deterministic detector는 seed 대신 다음 equivalent perturbation을 적용한다.

- day-block bootstrap 1,000회, seed `20260718`
- cold-season-only와 warm-season-only sensitivity
- correction cap `±1 step` sensitivity
- F2/F3 direction과 calendar-month stability

### Phase 4 promotion gate

모두 만족해야 한다.

```text
F3 D-A portfolio total delta >= +0.0003
F3 D-B external incremental delta >= +0.0002
F3 D-A FiCR delta > 0
F3 D-B external incremental FiCR delta > 0
F3 1-nMAE delta vs anchor >= -0.0002
worst frozen hard-cohort delta >= -0.002
F3 paired day-block bootstrap D-B 95% lower bound > 0
actual-weighted FiCR migration net value > 0
```

F2-D1 valid 및 pooled F2+F3 점수는 descriptive/selection audit로만 보고하고 promotion threshold의 모집단으로 사용하지 않는다.

Bootstrap positive rate는 descriptive metric으로만 기록한다. 두 seed/perturbation 중 하나라도 다음 중 하나를 만족하면 `HOLD_UNSTABLE_CONFIRMATION`이다.

```text
D-B external incremental portfolio delta <= -0.0002
OR D-B external incremental FiCR delta <= -0.0004
OR worst frozen hard-cohort delta <= -0.0010
```

### 산출물

```text
reports/analysis_runs/gbdt_v8_confirmation_metrics.csv
reports/analysis_runs/gbdt_v8_confirmation_bootstrap.csv
reports/analysis_runs/gbdt_v8_confirmation_migration.csv
reports/analysis_runs/gbdt_v8_confirmation_decision.json
```

## 12. Phase 5 — Portfolio integration and test distribution

신규 forecast 학습: **최대 1개**

Final detector refit: **1개**

통과 후보만 full OOF history로 refit한다.

```text
G1 = exact V3 anchor
G2 = exact V3 anchor
G3 = V3 anchor + frozen arm D conditional external correction
```

필수 proof:

- G1/G2 changed row `0`
- G3에 concrete nonzero change 존재
- prediction column과 `kpx_group_3` 제출 열 exact equality
- row·timestamp·column order exact
- NaN·Inf `0`
- capacity clipping exact
- no `_submit.csv` before authorization

### Test distribution guard

- OOF gate coverage의 target×fold×year_month median·IQR
- test month별 gate coverage
- correction magnitude와 sign distribution
- G3 prediction volume
- `>=90% capacity` upper-tail frequency
- external source availability와 fallback count

Warning:

```text
moderate absolute coverage shift
OR coverage ratio outside [0.5, 2.0]
```

Block:

```text
severe absolute coverage shift
OR coverage ratio outside [1/3, 3]
OR abs(candidate_volume / anchor_volume - 1) > 0.05
```

Low-base-rate route는 별도 absolute threshold를 사용한다. Warning/block 수치는 Phase 0 contract에 exact value로 고정한다.

```text
For OOF median coverage m >= 0.01:
  warning if abs(test - m) > max(0.02, 2 * IQR)
          OR coverage ratio outside [0.5, 2.0]
  block   if abs(test - m) > max(0.05, 3 * IQR)
          OR coverage ratio outside [1/3, 3]

For m < 0.01:
  warning if abs(test - m) > 0.02
  block   if abs(test - m) > 0.05
```

## 13. Phase 6 — Information-gain submissions and closeout

신규 forecast 학습: **0개**

실제 제출: **0~3개**

다음 조건을 모두 만족하기 전에는 제출 파일을 만들지 않는다.

- Phase 4 promotion gate PASS
- Phase 5 integrity·distribution PASS
- GEFS·KMA·ECMWF submission-grade provenance 승인
- 외부 source raw-to-feature reconstruction package 완성
- artifact manifest와 publication manifest freshness PASS

승인 후 정보가치 제출 순서는 다음과 같다.

| 우선순위 | 제출 후보 | 변경점 | 얻는 정보 |
|---:|---|---|---|
| 1 | `v8_g3_conditional_external_primary` | arm D: external-aware gate + external residual | V8 전체 정책의 public 재현성 |
| 2 | `v8_g3_conditional_base_only_control` | arm B: native-only gate + base-only residual | external-free conditional correction 대비 `D-B` 총 external value |
| 3 | `v8_g3_external_gate_base_residual_control` | arm C: external-aware gate + base-only residual | `C-B` gate 기여와 `D-C` residual 기여 분리 |

각 제출은 G1/G2 exact parity와 changed-target proof를 가져야 한다. Local gate를 통과하지 못한 control은 정보가치만으로 제출하지 않는다. 자동 업로드는 금지한다.

Closeout status:

```text
CLOSED_NO_ORACLE_EXTERNAL_BENEFIT
INSUFFICIENT_FREQUENCY_HIGH_VALUE
CLOSED_UNDETECTABLE_EXTERNAL_HELP
CLOSED_NO_INCREMENTAL_EXTERNAL_GAIN
BLOCKED_AVAILABILITY_PATTERN_DEPENDENCE
HOLD_UNSTABLE_CONFIRMATION
HOLD_TEST_DISTRIBUTION
BLOCKED_PROVENANCE
PROMOTED_LOCAL_ONLY
READY_FOR_INFORMATION_SUBMISSION
```

## 14. Selection objective

V8 primary objective는 다음 lexicographic rule이다.

1. Leakage·provenance·integrity PASS
2. `D-B` total external incremental official score 양수
3. `D-A` V3 anchor 대비 pooled official total material 개선
4. FiCR actual-weighted migration net positive
5. F2/F3 direction·bootstrap·hard cohort 안정성
6. test gate coverage·volume guard PASS
7. 동률이면 작은 correction magnitude와 낮은 external usage 선택

Public leaderboard 결과는 fitted selection objective가 아니며, 승인된 정보획득형 제출의 tie-break·lineage calibration에만 사용한다.

## 15. Testing strategy

### Label·metric tests

- exact `6%`, `8%`, `>8%` FiCR boundary
- `hard_over`, `hard_under`, `near_8`, `severe_hard`
- top20가 row-count quantile인지 확인
- FiCR loss mass 단위와 actual weighting
- error gain `0`, `0.005`, `0.010` boundary
- `8.2% -> 7.9%` FiCR migration은 error gain `0.005` 미만이어도 FiCR-help positive
- anchor `12%`, base-only `6%`, external `7%`인 행은 discovery-help positive일 수 있지만 incremental-help negative
- `help_label_source` 값과 direct/residual namespace 분리
- migration matrix delta와 직접 FiCR delta reconciliation
- oracle gain cap monotonicity

### Leakage·cross-fitting tests

- held-out label mutation이 held-out prediction을 바꾸지 않음
- outer-valid actual 접근 시 fail
- external-help label의 anchor/external prediction이 모두 OOF
- direct discovery label을 deployment detector target으로 넣으면 fail
- stopped probability와 family prediction이 fold-safe
- detector inference frame에 actual/residual/error/FiCR class 열 없음
- F2/F3 catalog가 allowed earlier-history만 사용
- F3 catalog은 frozen F2 detector-valid evidence에서 동결된 policy 정확히 1개이며 F3 metric으로 변경 불가
- raw issue·availability datetime과 absolute lead feature 사용 시 fail

### Attribution tests

- base-only와 external residual의 schema difference가 frozen external block과 availability 열뿐임
- arm B의 gate와 residual schema에 external lineage가 하나도 없음
- objective·hyperparameter·seed·weighting·row key exact parity
- same-family native/external replay contract
- `C-B`, `D-C`, `D-B`, `D-A` metric이 동일 evaluation key에서 재계산되고 직접 score delta와 일치

### Policy·submission tests

- correction cap과 capacity clipping 동시 적용
- material-opposite exact boundary `-0.0002`, `-0.0004`, `-0.0010`
- G1/G2 exact parity
- G3 concrete change
- `prediction == kpx_group_3`
- gate coverage test shift fail-closed
- publication manifest hash binding
- Open-Meteo path·column·feature absence
- provenance 미승인 시 `_submit.csv` 생성 실패

## 16. Dashboard·문서 산출물

V8 진행 중 다음을 메인 dashboard와 README에 단계별로 노출한다.

- Phase별 lifecycle과 run budget
- hard row prevalence·direction·month
- external-help rate와 gain/harm distribution
- base-only vs external paired result
- factorized vs joint detector operating point
- FiCR migration matrix
- conditional policy와 test distribution
- final submission authorization과 information queue

최종 보고서:

```text
reports/gbdt_v8_selective_external_rescue_report_ko.md
reports/analysis_runs/gbdt_v8_closeout.json
configs/gbdt_v8_artifact_manifest.json
configs/gbdt_v8_publication_manifest.json
```

## 17. 최종 판단 원칙

V8은 “hard row가 많다” 또는 “external detector AUC가 높다”만으로 성공하지 않는다.

성공하려면 다음 세 문장이 모두 데이터로 성립해야 한다.

1. GFS+LDAPS hard failure에서 외부 데이터가 실제 예측을 material하게 복구한다.
2. 그 복구 가능한 행을 forecast-time 정보만으로 fold 밖에서 찾을 수 있다.
3. 동일 gate·architecture의 base-only correction보다 external correction이 공식 점수를 더 개선한다.

하나라도 성립하지 않으면 해당 branch를 닫고 V3 anchor를 유지한다.
