# GBDT Weighted Ensemble Upgrade Plan V8 — Selective External Rescue

작성일: 2026-07-18

상태: 설계 완료, 실행 전

주 대상: `kpx_group_3`

Open-Meteo: 전면 제외

외부 데이터: GEFS·KMA-safe·ECMWF만 local 실험 허용, submission-grade provenance 승인 전 제출 금지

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
| **V8** | GFS+LDAPS hard failure이면서 외부 예측이 실제로 개선되는 행 | hard row에서만 bounded prediction rescue | 실행 전 |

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

### 4.6 External-help labels

FiCR와 nMAE label을 분리한다.

```text
external_help_ficr = (
    hard_primary
    & (external_unit_price > anchor_unit_price)
    & (error_gain_external_vs_anchor >= 0.005)
)

external_help_nmae = (
    hard_primary
    & (error_gain_external_vs_anchor >= 0.005)
)
```

다음 overlap도 별도 보고한다.

```text
FiCR + nMAE 모두 개선
FiCR만 개선
nMAE만 개선
둘 다 개선 없음 또는 악화
```

Primary detector target은 `external_help_ficr`, secondary target은 `external_help_nmae`다.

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
Discovery:
  F1 OOF만 사용해 block·feature·label·policy catalog 동결

First held-out policy evaluation:
  F1 label과 feature로 학습 -> F2 prediction

Confirmatory evaluation:
  F1+F2 OOF label과 feature로 재학습 -> F3 prediction

Test inference:
  full OOF history로 frozen winner refit -> test prediction
```

F2는 F3 model/component selection에 사용될 수 있으므로 F2+F3를 두 개의 독립 confirmation으로 부르지 않는다. F2+F3는 `prequential evidence`다.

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

Forecast artifact run과 내부 model fit 수를 별도로 기록한다. 각 run은 F1 label을 만들기 위한 time-respecting inner-OOF fit, F2 fit, F3 fit과 선택 후 final refit을 가질 수 있다. 따라서 `6 forecast run`을 단순히 `18 fit`으로 환산하지 않는다. Exact inner/outer/final fit budget은 Phase 0 catalog에 결과 확인 전에 고정한다. Factorized detector는 hard/help model을 별도로 가지므로 detector fit budget도 따로 기록한다.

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
- residual model objective·complexity·weighting
- blend weight와 shift cap catalog
- promotion tolerance·hard-cohort·distribution guard
- Open-Meteo forbidden scan

Teacher-blind config hash를 만든 뒤 Phase 0B의 actual-based audit가 이를 바꾸지 못하게 한다.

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

F1 hard row에서만 external-help prevalence, gain·harm, FiCR recovery mass와 oracle policy upper bound를 계산한다. F1 결과로 최대 2개 external block을 동결한다. F2/F3 결과를 보고 Phase 1 candidate를 추가할 수 없다.

### 8.2 Matched residual forecast runs

동일한 residual architecture를 사용한다.

```text
v8_g3_residual_base_only_seed42
v8_g3_residual_ext_<survivor_1>_seed42
v8_g3_residual_ext_<survivor_2>_seed42
```

Base-only 입력:

- GFS·LDAPS inference-safe weather
- V3 anchor prediction과 predicted CF
- fold-safe Cat/LGB/XGB prediction과 disagreement
- fold-safe stopped probability
- time·season

External residual model은 정확히 같은 입력·objective·hyperparameter에 frozen external block만 추가한다. Feature order와 dtype 차이도 manifest에 기록한다.

각 run은 다음 prediction을 생성한다.

```text
F1: time-respecting inner-OOF prediction, discovery label 전용
F2: F1 history fit -> F2 held-out prediction
F3: F1+F2 history fit -> F3 held-out prediction
FINAL: promotion 이후 full OOF history refit -> test prediction
```

F1 inner-OOF prediction 없이 in-sample residual prediction으로 external-help label을 만들 수 없다.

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

- `external_help_ficr` positive `>=100 rows`와 `>=20 distinct days`
- mean error gain `>0`
- actual-weighted FiCR migration net value `>0`
- `improved_material_rate > harmed_material_rate`
- oracle portfolio-equivalent total gain `>=+0.0003`

Phase 1B의 첫 held-out F2 progression gate는 다음과 같다.

- matched external residual의 official score가 base-only residual보다 나쁘지 않음
- `external_incremental_error_gain`의 actual-weighted mean `>0`
- external incremental FiCR migration net value `>0`
- material-help mass에서 `External - Base-only >0`

후보가 하나도 통과하지 못하면 `CLOSED_NO_ORACLE_EXTERNAL_BENEFIT`로 종료한다.

### 8.5 산출물

```text
reports/analysis_runs/gbdt_v8_hard_row_oracle_metrics.csv
reports/analysis_runs/gbdt_v8_hard_row_oracle_migration.csv
reports/analysis_runs/gbdt_v8_external_help_labels.parquet
reports/analysis_runs/gbdt_v8_paired_residual_metrics.csv
configs/gbdt_v8_phase2_survivors.json
```

## 9. Phase 2 — Common-condition discovery and detector comparison

신규 forecast 학습: **0개**

Detector artifact run: **최대 5개**

### 9.1 F1 common-condition discovery

Detector에 앞서 F1에서만 external-help 행의 공통점을 기술한다.

- predicted CF, wind speed, direction sector, hour·season
- family disagreement와 stopped probability
- GFS-LDAPS disagreement
- external-native prediction delta
- external–GFS/LDAPS distance와 ensemble spread

Univariate와 사전 정의된 bivariate slice만 사용한다. 행 `>=100`, distinct day `>=20`을 만족하는 slice만 후보가 될 수 있다. 최대 5개 rule을 hash와 함께 동결하고 F2/F3에서 그대로 평가한다. `month == 특정 월`처럼 과거 사건을 직접 암기하는 rule은 금지한다. Rule gate는 learned detector의 cheap interpretable control이다.

### 9.2 Hard detector

외부 데이터 없이 anchor failure를 예측한다.

```text
p_hard_over
p_hard_under
p_hard_any
```

입력은 GFS·LDAPS weather, anchor/family prediction context, stopped probability와 time feature만 허용한다. GFS-LDAPS gap은 feature일 수 있지만 trigger는 아니다.

### 9.3 Help detector

두 구조를 필수 비교한다.

#### Factorized gate

```text
gate_factorized
  = P(hard | native inference-safe X)
  * P(external_help | hard, native + external inference-safe X)
```

`p_help`는 actual hard row에서 학습한다. Train/inference cohort shift를 보고한다.

#### Joint gate

```text
use_external = hard_primary & external_help_ficr
gate_joint = P(use_external | native + external inference-safe X)
```

두 확률의 calibration error가 곱해지는 factorized 구조와 희소 positive를 직접 학습하는 joint 구조를 F2/F3에서 비교한다.

Conditional third control은 F1 inner-OOF predicted-hard cohort에서 `p_help`를 학습하는 구조다. F1에서 사전 opening gate를 통과한 경우에만 최대 1개 run을 열며, actual-hard/joint 결과를 본 뒤 F3에 임의 추가할 수 없다.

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
- fold-safe stopped probability
- external prediction minus native prediction
- external–GFS 및 external–LDAPS vector distance
- GEFS/ENFO spread
- source availability와 lead time

SCADA actual state, actual output band, residual, error rate, FiCR class와 target-time observation은 금지한다.

### 9.6 Detector gate

Primary는 operational value이며 AUC 단독으로 승격하지 않는다.

- mean ROC-AUC `>=0.65`
- each held-out ROC-AUC `>=0.60`
- each held-out PR-AUC lift `>=1.5`
- top-10% actual-weighted external-help value capture `>=0.25`
- precision lift at 5%·10% coverage 기록, primary 10%
- F2와 F3의 external-help capture 방향이 모두 양수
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
reports/analysis_runs/gbdt_v8_detector_decision.json
```

## 10. Phase 3 — Bounded conditional policy evaluation

신규 forecast 학습: **0개**

Deterministic policy: **최대 30개**

### 10.1 Prediction mechanisms

동일 gate와 동일 held-out row에서 세 mechanism을 비교한다.

```text
A. Anchor no-op
B. Matched base-only residual correction
C. Matched external residual correction
D. Direct external expert shift control
```

Primary causal contrast는 `C - B`, deployment contrast는 `C - A`다. `D`는 external residual model이 아닌 기존 external expert 자체의 가치 진단용이다.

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

1. `weight=0.10`, `max_shift_ratio=0.15`, `coverage=0.10` fixed control로 gate×mechanism을 screening한다.
2. Earlier-history에서 통과한 최대 2개 policy만 weight×cap grid를 연다.
3. F2용 catalog는 F1만, F3용 catalog는 F1+F2만 사용해 고정한다.
4. F2/F3 결과를 본 뒤 새로운 threshold·weight·cap을 추가하면 별도 exploratory lineage다.

### 10.3 Policy metrics

- official total, 1-nMAE, FiCR
- G3 score와 full portfolio score를 분리
- `External - Base-only` incremental delta
- hard_over/hard_under/near_8/severe/top20 cohort
- actual-weighted FiCR migration matrix
- correction coverage·magnitude·sign
- improved/harmed material mass
- gate별 external source usage
- daily·monthly prediction volume과 upper-tail frequency

## 11. Phase 4 — Paired confirmation and robustness

신규 forecast 학습: **최대 2개**

Detector confirmation: **최대 2개**

Phase 3의 best paired configuration에 대해 second perturbation을 실행한다.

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
pooled F2+F3 portfolio total delta vs anchor >= +0.0003
pooled F2+F3 external incremental delta vs base-only >= +0.0002
FiCR delta vs anchor > 0
external incremental FiCR delta vs base-only > 0
1-nMAE delta vs anchor >= -0.0002
F2 delta >= -0.0001
F3 delta >= -0.0001
worst frozen hard-cohort delta >= -0.002
paired day-block bootstrap positive rate >= 0.70
paired bootstrap 95% lower bound > 0
actual-weighted FiCR migration net value > 0
```

두 seed/perturbation 중 하나라도 material하게 반대 방향이면 `HOLD_UNSTABLE_CONFIRMATION`이다.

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
G3 = V3 anchor + frozen conditional external correction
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
| 1 | `v8_g3_conditional_external_primary` | G3 conditional external correction | V8 전체 정책의 public 재현성 |
| 2 | `v8_g3_conditional_base_only_control` | 같은 gate·cap, external feature 제외 | 외부 데이터의 순수 public incremental value |
| 3 | `v8_g3_external_always_on_control` | 같은 external candidate를 gate 없이 제한 혼합 | 조건 탐지 자체의 public 가치 |

각 제출은 G1/G2 exact parity와 changed-target proof를 가져야 한다. Local gate를 통과하지 못한 control은 정보가치만으로 제출하지 않는다. 자동 업로드는 금지한다.

Closeout status:

```text
CLOSED_NO_ORACLE_EXTERNAL_BENEFIT
CLOSED_UNDETECTABLE_EXTERNAL_HELP
CLOSED_NO_INCREMENTAL_EXTERNAL_GAIN
HOLD_UNSTABLE_CONFIRMATION
HOLD_TEST_DISTRIBUTION
BLOCKED_PROVENANCE
PROMOTED_LOCAL_ONLY
READY_FOR_INFORMATION_SUBMISSION
```

## 14. Selection objective

V8 primary objective는 다음 lexicographic rule이다.

1. Leakage·provenance·integrity PASS
2. `External conditional - Base-only conditional` incremental official score 양수
3. V3 anchor 대비 pooled official total material 개선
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
- migration matrix delta와 직접 FiCR delta reconciliation
- oracle gain cap monotonicity

### Leakage·cross-fitting tests

- held-out label mutation이 held-out prediction을 바꾸지 않음
- outer-valid actual 접근 시 fail
- external-help label의 anchor/external prediction이 모두 OOF
- stopped probability와 family prediction이 fold-safe
- detector inference frame에 actual/residual/error/FiCR class 열 없음
- F2/F3 catalog가 allowed earlier-history만 사용

### Attribution tests

- base-only와 external residual의 schema difference가 frozen external block과 availability 열뿐임
- objective·hyperparameter·seed·weighting·row key exact parity
- same-family native/external replay contract
- `External - Base-only` metric이 동일 evaluation key에서 재계산됨

### Policy·submission tests

- correction cap과 capacity clipping 동시 적용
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
