# GBDT Weighted Ensemble Upgrade Plan V5 — Revision 3

작성일: 2026-07-15
상태: 설계 확정, 실행 전
설계 기준: `docs/superpowers/specs/2026-07-15-gbdt-upgrade-v5-design.md`

기준선:

- 내부 인과 anchor: `gbdt_weighted_ensemble_v3` — public `0.6291529638`, `1-nMAE=0.8698336600`, `FiCR=0.3884722676`
- 팀 leaderboard benchmark: `NEXT_SUBMIT_coordinate_spatial_gridcoords_w0p30` — public `0.6337835672`

> 이 문서는 V5의 실행 순서와 승격 기준만 정의한다. V5 코드 개발, 신규 학습, 제출 파일 생성, 실제 제출은 아직 시작하지 않는다.

## 1. 실행 요약

V5는 일반 MAE가 큰 구간을 무조건 고치지 않는다. 공식 평가 row에서 FiCR의 6%·8% 경계 손실 중 **방향과 correction cap을 고려했을 때 실제로 회복 가능한 손실**을 찾고, inference-safe detector가 그 row를 시간 외 구간에서도 탐지할 수 있을 때만 correction을 학습한다.

전체 Phase는 7개다.

| Phase | 목적 | 신규 forecast 학습 | 기타 실행 | 실제 제출 |
|---|---|---:|---:|---:|
| 0 | metric·label·clipping·guard 계약 고정 | 0 | 무결성 테스트 | 0 |
| 1 | official-only·FiCR 손실 진단 | 0 | 기존 OOF 재집계 | 0 |
| 2 | 원인·탐지성·cheap policy 검증과 가설 동결 | 0 | diagnostic fit | 0 |
| 3 | gate를 통과한 후보 생성 | 최대 13 또는 17 | catalog gate | 0 |
| 4 | forward-nested 조건부 조합 | 0 | 16~30개 composition | 0 |
| 5 | 동등한 확인 교란 | 0~6 | seed·시간창·bootstrap | 0 |
| 6 | 정보획득형 public 검증 | 0 | 제출 결과 해석 | 3~5 |
| **최대 합계** |  | **19 또는 23** | gate로 축소 | **3~5** |

Shared detector가 성립하면 Phase 3은 최대 13개, 그룹별 detector가 필요하면 최대 17개다. Phase 5의 stochastic confirmatory fit은 최대 6개다. Oracle 이득이 작거나 cheap policy로 충분하면 해당 complex branch를 닫으므로 실제 run 수는 이보다 적다.

## 2. 현재 가설

상위 제출은 `1-nMAE`가 비슷하지만 FiCR 차이가 총점 순서를 크게 바꿨다.

```text
total = 0.5 * (1 - nMAE) + 0.5 * FiCR
```

월별 discovery 결과는 서로 다른 원인을 가리킨다.

| Cohort | 용량 대비 Bias | 구성 효과 | 구간 내부 효과 | V5 가설 |
|---|---:|---:|---:|---|
| G1 2023-12 | -1.8% | 56.0% | 44.0% | 구성+공간/풍향 혼합형 |
| G1 2024-01 | **+8.5%** | 6.5% | 93.5% | 8% 경계 근처 broad regime |
| G2 2023-12 | +4.7% | 26.7% | 73.3% | 소수 event day 중심 |
| G2 2024-01 | **+13.5%** | 6.0% | 94.0% | broad regime+extreme event |
| G3 2023-11 | +0.1% | 81.1% | 18.9% | 구성 변화+bimodal residual |
| G3 2024-01 | +3.9% | 37.9% | 62.1% | weighting+conditional correction |

이 수치는 discovery 근거다. Official-only 진단, 10% CF bin, matched baseline에서도 반복되어야 학습 branch를 연다.

2024-01 세 그룹의 공통 과대예측은 shared latent regime일 수 있다. 그러나 `2024-01`을 positive label로 사용하지 않는다. Outer-training residual에서 같은 timestamp의 official target 중 최소 2개가 `signed_error_rate > +8%`인 상태를 shared hard state로 정의한다. 2024-01은 detector가 그 상태를 설명하는지 확인하는 audit cohort일 뿐이다.

### 2.1 Revision 3 actual public evidence

세 파일은 모두 8,760개 timestamp와 제출 schema가 V3와 일치하며, 비변경 target의 최대 차이는 `3.64e-12`다. 공식 점수식도 `5e-11` 이내로 일치한다.

| 제출 run | 변경 | Δ Total | Δ 1-nMAE | Δ FiCR | 판정 |
|---|---|---:|---:|---:|---|
| `gbdt_v4_info_g2_no_lgb_mixed` | G2 LGB Mixed 50% 제거 후 Cat/XGB 재정규화 | -0.0013418234 | -0.0003822388 | -0.0023014080 | reject |
| `gbdt_v4_confirm_g3_xgb_a250` | G3 XGB A2.75 → A2.50, weight 35% | +0.0000528197 | +0.0000849510 | +0.0000206883 | neutral |
| `gbdt_v4_confirm_g2_cat_a185` | G2 Cat A2.25 → A1.85, weight 25% | -0.0000308238 | -0.0000362264 | -0.0000254212 | neutral |

G2 no-LGB total 손실의 `85.76%`는 FiCR component에서 발생했다. 이는 현재 G2 V3 blend에 LGB Mixed presence가 필요하다는 actual 근거지만, hidden row를 보지 못하므로 특정 고발전량 band의 원인까지 확정하지 않는다. 두 alpha 대비는 material 기준 `+0.0003`보다 작다. 따라서 incumbent A2.25/A2.75를 유지하되, 이를 전역 최적점으로 주장하지 않는다.

```text
G2_LGB_GLOBAL_REMOVAL_CURRENT_V3_BLEND
  status = CLOSED_BY_ACTUAL
  incumbent = LGB Mixed 50%
  reopen = inference-safe conditional regime weighting only

G2_CAT_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT25
  status = CLOSED_BY_ACTUAL_NO_MATERIAL
  incumbent = A2.25
  reopen = new backbone/objective/weighting mechanism lineage only

G3_XGB_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT35
  status = CLOSED_BY_ACTUAL_NO_MATERIAL
  incumbent = A2.75
  reopen = new regime-specific mechanism or backbone lineage only
```

이 closure는 동일 global alpha 세분화와 full-family removal 반복만 금지한다. FiCR boundary-risk correction, event expert, inference-safe conditional weighting은 계속 허용한다.

## 3. 동결할 metric 계약

### 3.1 Official population과 FiCR class

설비용량을 `C`라고 한다.

```text
official = actual >= 0.10 * C
signed_error_rate = (prediction - actual) / C
absolute_error_rate = abs(signed_error_rate)

p4: absolute_error_rate <= 0.06
p3: 0.06 < absolute_error_rate <= 0.08
p0: absolute_error_rate > 0.08
```

양수는 과대예측, 음수는 과소예측이다. FiCR은 actual generation으로 가중한다.

```text
capacity_normalized_bias = mean(prediction - actual) / C
```

이는 설명값이며 평균 bias만으로 correction 방향을 결정하지 않는다.

### 3.2 Descriptive class와 operational target

설명용 3-class 확률은 다음과 같다.

```text
p4 = P(inside_6)
p3 = P(between_6_and_8)
p0 = P(outside_8)
expected_ficr_loss = 0*p4 + 1*p3 + 4*p0
```

Multiclass ROC-AUC와 class별 PR은 진단값이다. 승격 gate는 cap·방향별 binary target `recoverable_failure_under_cap_c_direction`에 대한 ROC-AUC, PR-AUC lift, correction-budget capture를 사용한다.

### 3.3 방향별·cap별 recovery

필수 error band는 `<=4%, 4~6%, 6~8%, 8~10%, 10~15%, 15~20%, >20%`다. 다음 actual-weighted mass를 과대·과소 방향으로 나눈다.

- `near_6_overprediction_mass`, `near_6_underprediction_mass`
- `near_8_overprediction_mass`, `near_8_underprediction_mass`
- `hard_tail_overprediction_mass`, `hard_tail_underprediction_mass`, `hard_tail_mass`

정확한 signed 구간은 다음과 같다.

```text
near_6_over:  +6% < signed_error_rate <= +7%
near_6_under: -7% <= signed_error_rate < -6%
near_8_over:  +8% < signed_error_rate <= +10%
near_8_under: -10% <= signed_error_rate < -8%
hard_tail_over:  signed_error_rate > +20%
hard_tail_under: signed_error_rate < -20%
```

`>20%`는 어려운 tail이지 이론적으로 회복 불가능한 영역이 아니므로 `unrecoverable`이라고 부르지 않는다.

Correction cap은 capacity의 1%, 2%, 3%다. 각 cap·방향에 대해 다음을 계산한다.

```text
q34 = P(3원 -> 4원)
q03 = P(0원 -> 3원)
q04 = P(0원 -> 4원)
recoverable_probability = q34 + q03 + q04
expected_recoverable_value = 1*q34 + 3*q03 + 4*q04
```

5%, 10% gate coverage budget에서 precision, recall, actual-weighted recall, FiCR loss capture를 cap·방향이 일치하는 denominator로 계산한다. 강한 operating point는 top-10% precision lift `>=1.5`이면서 recoverable FiCR loss capture `>=25%`여야 한다.

### 3.4 Oracle, feasible gain, clipping

설명용 상한은 `optimistic_boundary_gain_ceiling`으로 부른다.

```text
oracle_gain_under_cap
cross_fitted_feasible_gain
oracle_feasible_gap = oracle_gain_under_cap - cross_fitted_feasible_gain
```

모든 oracle, cheap policy, calibration, composition, migration, OOF, submission은 같은 clipping을 적용한다.

```text
bounded_delta = clip(raw_delta, -cap*C, +cap*C)
corrected_prediction = clip(base_prediction + bounded_delta, 0, C)
```

Migration matrix의 settlement delta는 직접 계산한 `FiCR_after - FiCR_before`와 `1e-12` 이내로 일치해야 한다.

## 4. Phase 0 수치와 안전 계약

후보 결과를 보기 전에 다음을 고정한다.

```text
robust_score_tolerance = -0.0005
mean_score_material_gain = +0.0003
ficr_material_gain = +0.0006
minimum_material_oracle_gain = +0.0012
worst_target_score_tolerance = -0.0010
worst_hard_cohort_score_tolerance = -0.0020
prediction_volume_warning_fraction = 0.05
prediction_volume_block_fraction = 0.10
g3_near_zero_threshold = 0.04
```

Branch 규칙:

- Oracle gain `<0.0012`이면 닫는다.
- Cheap policy가 모든 guard를 통과하고 FiCR gain `>=0.0006`, positive migration, oracle gain의 `>=80%`를 회수하면 complex branch를 제거한다.
- Complex branch는 남은 oracle gap `>=0.0006`이고 detector gate도 통과할 때만 연다.

공통 안전 규칙:

- SCADA는 원인 발견용 teacher signal로만 사용한다.
- Candidate inference에는 GFS, LDAPS, disagreement, 풍향, NWP ramp, base prediction, family disagreement, stopped probability만 허용한다.
- Actual, actual CF, residual, 실제 FiCR class·boundary band는 inference에서 금지한다.
- Boundary 후보는 `P(recoverable failure | inference-safe X) * capped_delta(X)` 구조여야 한다.
- Event threshold·prototype·operating point는 outer-training history에서만 만든다.
- Shared label은 같은 timestamp와 같은 held-out role에서 official target이 최소 2개일 때만 만든다.
- 다른 target base prediction은 동일 timestamp의 OOF/test prediction이고 schema parity를 통과할 때만 쓴다.
- Phase 2 이후 가설·방향·feature·cap·metric을 동결하고 locked nested replay만 수행한다.
- V2/V3/V4 artifact를 덮어쓰지 않는다.

## 5. Phase별 계획

### Phase 0 — 무결성·metric contract

신규 forecast 학습: **0개**

- 기존 official metric과 그룹별 `1e-12` 일치 검증
- Canonical OOF key와 fold 중복 정책 검증
- Threshold·direction·cap recovery·clipping·migration 테스트
- Cap3 oracle gain `>=` cap2 `>=` cap1 테스트
- Outer-validation residual을 바꿔도 outer-trained threshold·model·operating point·prediction이 변하지 않는 isolation test
- Label, temporal block, nested evaluation, lineage, dual benchmark 계약 고정
- Public registry 11건과 세 신규 submission SHA·점수 component·target-only 범위 재검산
- 세 scoped `CLOSED_BY_ACTUAL` 상태와 reopening rule을 hypothesis freeze에 고정

실패하면 Phase 1을 시작하지 않는다.

### Phase 1 — Official-only·FiCR 진단

신규 forecast 학습: **0개**
진단 대상: canonical key와 metric contract를 통과한 기존 OOF **예상 60개 run**

- All-row peak와 official-only peak 비교
- 월×그룹 official score, `1-nMAE`, FiCR, signed bias, 7개 error band
- 방향별 near-6/near-8와 hard-tail mass
- Cap 1/2/3%별 oracle recoverable mass와 gain
- Daily/event official FiCR loss concentration
- Official top-5 day와 제거 후 peak
- 일반·hard cohort·near-boundary·high-wind·stopped proxy residual correlation
- FiCR class disagreement와 raw run/cluster/family/core consensus 분리

### Phase 2 — 원인·detectability·cheap policy

신규 forecast 학습: **0개**

1. CF를 10% 단위로 재분해하고 전체 월, cold season, CF+weather matched baseline에서 within-bin effect를 재검증한다.
2. Shared hard-state detector는 month가 아니라 outer-training 동시 residual label을 사용한다.
3. G2 event day는 다음 eligibility를 통과해야 한다.

```text
official_rows >= 12
actual_mass >= max(1.2 * capacity, outer_train_daily_actual_mass_q10)
```

Family daily FiCR loss가 outer-training 90th percentile을 넘고 Cat/LGB/XGB 3개 중 2개 이상 또는 독립 residual cluster 2개 이상이 동의해야 event branch를 연다.

4. G3 sign class는 아래처럼 동결한다.

```text
underprediction: signed_error_rate < -0.04
near_zero: abs(signed_error_rate) <= 0.04
overprediction: signed_error_rate > +0.04
```

5. G1/G2의 `pred_cf` 차이, 절대차이와 family별 G1-G2 spread를 진단한다.
6. 모든 branch에 cheap policy ladder를 먼저 적용한다.

```text
Level A: clipping을 포함한 oracle cap bound
Level B: constant {-3,-2,-1,-0.5,0,+0.5,+1,+2,+3}% correction
Level C: clip(a + b*predicted_cf, -cap, +cap) linear shrinkage
```

Inner objective는 guard를 먼저 적용한 뒤 official total score를 최대화한다. `1e-6` tie는 FiCR, migration net value, 작은 correction 순으로 결정하며 outer validation에는 선택값을 고정 적용한다.

Temporal block은 다음처럼 고정한다.

```text
winter_2022_23 = [2022-12-01, 2023-03-01)
winter_2023_24 = [2023-12-01, 2024-03-01)
winter_2024_25 = [2024-12-01, 2025-03-01)

S1 = [2023-07-01, 2024-01-01)
S2 = [2024-01-01, 2024-07-01)
S3 = [2024-07-01, 2025-01-01)
```

G1/G2는 2023-01~02에서 2023-12~2024-02로 한 번의 partial winter transfer만 가능하다. G3 cross-winter는 `NOT_AVAILABLE`이며 forward seasonal stability만 보고한다. Shared detector는 `S1 -> S2`와 `S1+S2 -> S3`를 쓴다.

마지막으로 `reports/analysis_runs/gbdt_v5_hypothesis_freeze.json`에 target/cohort, label/direction, inference feature allowlist, cap, budget, metric, guard, cheap 결과, complex branch 여부, evidence hash를 고정한다.

### Phase 3 — Gate 기반 후보 생성

신규 forecast 학습: **최대 13개(shared) 또는 17개(group-specific)**

| Branch | 최대 run |
|---|---:|
| Shared/group broad calibration | 2 또는 6 |
| 그룹별 boundary slot | 3 |
| G2 event detector/expert | 2 |
| G3 sign/magnitude | 2 |
| Group-specific weighting | 4 |
| **합계** | **13 또는 17** |

G1/G3 weighting은 generation bin, FiCR boundary risk, inference-safe regime에 기반한 새 정책만 허용하며 G2 Cat/G3 XGB global alpha sweep을 다시 열 수 없다. G2 LGB Mixed 50%는 Phase 3 base anchor로 유지한다. 이 weight에서 벗어나는 실험은 Phase 4의 frozen conditional composition에서 특정 regime에만 적용할 수 있으며, Phase 3에 G2 global weight sweep을 추가하지 않는다.

그룹별 boundary slot은 최대 1개다. 선택 메커니즘에 따라 ID를 구분한다.

- Detector: `gbdt_v5_boundary_risk_g1_tiny` 등
- Cheap constant: `gbdt_v5_boundary_constant_g1_tiny` 등
- Cheap linear: `gbdt_v5_boundary_linear_g1_tiny` 등

Detector 강한 gate:

- Binary ROC-AUC `>=0.75`
- PR-AUC lift `>=1.5`
- 각 held-out block AUC `>=0.65`
- Applicable temporal transfer 통과
- 5%·10% budget precision lift `>=1.5`
- Top-10% cap-matched FiCR loss capture `>=25%`

`[0.60, 0.75)`는 exploratory-only, `<0.60`은 branch 종료다.

Gate coverage shift는 다음 OR 규칙을 쓴다.

```text
m = median historical fold coverage
ratio = (test_coverage + 0.005) / (m + 0.005)

WARN:
  abs(test - m) > max(0.02, 2*IQR)
  OR ratio outside [0.5, 2.0]

BLOCK:
  abs(test - m) > max(0.05, 3*IQR)
  OR ratio outside [1/3, 3]
```

WARN은 aggressive-only, BLOCK은 제출 금지다.

### Phase 4 — Forward-nested composition

신규 forecast 학습: **0개**
Composition: **16~30개**

평가 전에 `configs/gbdt_v5_composition_catalog.json`을 만들고 component, weight, gate threshold, cap, target, objective, tie-break, evaluation key와 hash를 고정한다. 결과를 본 뒤 추가한 조합은 exploratory catalog version으로 분리한다.

```text
F1 optimize -> F2 evaluate
F1+F2 optimize -> F3 evaluate
F1 = discovery-only
```

Shared gate는 `S1 -> S2`, `S1+S2 -> S3`를 사용한다. Candidate와 anchor는 정확히 같은 key에서 계산한다.

```text
candidate_nested_F2_F3_score
anchor_nested_F2_F3_score
delta_nested_F2_F3
nested_target_robust = mean(F2, F3) - 0.3*std(F2, F3)
candidate_full_oof_refit_score_descriptive
anchor_full_oof_score_descriptive
```

두-block robust는 기존 3-fold robust와 다른 지표다. Full-OOF refit은 설명용이다. Conditional weight도 inner에서 정하고 outer에 고정 적용한다.

Component-level gate PASS는 최종 승격 근거가 아니다. G3 XGB A2.50은 component alpha gate를 통과했지만 V3 composition에 삽입한 confirmatory gate에서 실패했다. 모든 component는 동일 ensemble weight에서 forward-nested final-composition gate를 별도로 통과해야 한다.

### Phase 5 — 동등한 확인 교란

Confirmatory slot: **4~6개**, 추가 stochastic fit: **0~6개**

- Stochastic model: seed `42`, `2026`
- Fitted deterministic policy: expanding window와 recent-12-month window
- 완전 deterministic policy: 1,000회 day-block bootstrap와 미리 고정한 adjacent-cap sensitivity

동일한 deterministic 실행을 두 번 돌린 것을 독립 확인으로 세지 않는다.

### Phase 6 — 정보획득형 제출

실제 제출: **3~5개**

1. 안전형 anchor 또는 cheap policy
2. FiCR boundary-risk correction
3. Shared/broad regime 또는 G2 event branch
4. Nested conditional composition
5. 필요 시 team-best와 prediction diversity가 큰 후보

각 제출은 질문, 예상 방향, 성공/실패 시 해석, 다음 의사결정을 사전에 기록한다. Gate BLOCK 후보와 provenance 없는 team-best 파일은 제출·블렌드 대상이 아니다.

Scoped `CLOSED_BY_ACTUAL` hypothesis의 반복 제출과 이미 답한 mechanism lineage에서 `abs(prediction_delta_correlation) >= 0.995`인 제출은 금지한다. 새 inference-safe mechanism과 새 frozen question을 가진 lineage만 재개할 수 있다.

## 6. 후보 승격 규칙

모든 후보는 다음을 만족해야 한다.

1. Nested robust delta `>= -0.0005`
2. Nested mean score `>= +0.0003` 또는 FiCR `>= +0.0006`인 Pareto 개선이며 1-nMAE guard 통과
3. Actual-weighted migration net positive
4. Worst target delta `>= -0.0010`
5. Worst hard cohort delta `>= -0.0020`
6. Prediction volume 변화 5% 초과 WARN, 10% 초과 reject
7. Correction cap, clipping, schema, hypothesis hash 유효
8. Complex candidate가 cheap policy보다 material하게 우수

통과 후보 중 `delta_nested_F2_F3`를 최대화한다. Tie는 nested FiCR, migration net value, 적은 component, 작은 correction 순이다.

## 7. Public alignment와 dual benchmark

Public 제출의 독립성은 raw count가 아니라 lineage와 prediction delta cluster로 계산한다.

```text
lineage_id = hash(
  root ancestor SHA,
  base model family,
  target scope,
  mechanism family,
  feature lineage,
  training-data lineage
)

prediction_delta = candidate - anchor
abs(Pearson(delta_i, delta_j)) >= 0.995 -> same cluster
effective_count = min(unique_lineages, delta_clusters)
```

- Effective count <8: 경고만
- 8~14: 방향성 참고
- >=15: 안정적 metric만 tie-break 후보

Spearman, lineage-bootstrap 95% CI, rank-direction consistency, leave-one-lineage-out sign consistency를 본다. Public 결과로 Phase 2 가설 방향을 바꾸지 않는다.

Revision 3 registry의 scored raw count는 11개다. 신규 세 prediction delta의 pairwise 절대 상관은 최대 `0.141193`(`<= 0.142`)이므로 서로 중복 cluster는 아니지만, 전체 11개의 effective count는 모든 traceable lineage를 함께 clustering한 뒤 확정한다. Raw count만으로 fitted public selection을 만들지 않는다.

팀 최고 benchmark 파일은 현재 workspace에 없으므로 상태는 `metadata_only`다. Exact file과 provenance를 받기 전에는 correlation, diversity, blend를 계산하지 않는다.

## 8. 필수 산출물

```text
reports/analysis_runs/gbdt_v5_metric_contract.json
reports/analysis_runs/gbdt_v5_directional_boundary_mass.csv
reports/analysis_runs/gbdt_v5_cap_recovery.csv
reports/analysis_runs/gbdt_v5_detector_operating_points.csv
reports/analysis_runs/gbdt_v5_event_consensus.csv
reports/analysis_runs/gbdt_v5_cheap_policy_bounds.csv
reports/analysis_runs/gbdt_v5_hypothesis_freeze.json
reports/analysis_runs/gbdt_v5_gate_coverage_shift.csv
reports/analysis_runs/gbdt_v5_temporal_transfer.csv
reports/analysis_runs/gbdt_v5_nested_composition_evaluation.csv
reports/analysis_runs/gbdt_v5_public_lineages.csv
reports/benchmarks/gbdt_v5_dual_benchmark.json
reports/gbdt_v5_candidate_catalog.json
configs/gbdt_v5_composition_catalog.json
reports/analysis_runs/gbdt_v5_confirmatory_results.csv
reports/submissions/gbdt_v5_submission_registry.csv
reports/submissions/gbdt_v4_submission_registry.csv
reports/submissions/gbdt_v4_submission_registry.json
reports/submissions/gbdt_v4_info_g2_no_lgb_mixed_actual_result.json
reports/submissions/gbdt_v4_confirm_g3_xgb_a250_actual_result.json
reports/submissions/gbdt_v4_confirm_g2_cat_a185_actual_result.json
```

Dashboard/main에는 directional boundary, cap recovery, migration, conditional diversity, detector operating point, cheap-vs-oracle, gate shift, nested candidate-anchor parity, public lineage, dual benchmark, Phase gate와 run budget을 표시한다.

## 9. 중단 조건과 완료 정의

중단 조건:

- Metric reconciliation, canonical key, clipping 또는 leakage isolation 실패
- Oracle gain `<0.0012`
- Cheap policy가 complex branch 필요성을 제거
- Detector AUC `<0.60` 또는 temporal stability 실패
- Event consensus·minimum daily mass 실패
- Nested robust/target/hard-cohort guard 실패
- Migration net non-positive
- Test gate coverage BLOCK
- Prediction volume 10% 초과
- Hypothesis/catalog hash 불일치

V5 core 완료는 최고 OOF 모델 하나를 만드는 것이 아니다. FiCR 손실을 방향·cap·actual mass로 설명하고, 실제값 없이 탐지 가능한 branch만 학습하며, cheap policy와 complex model의 필요성을 분리하고, candidate와 anchor를 같은 nested population에서 비교해야 한다. 마지막 3~5회 제출은 각각 다음 의사결정을 바꾸는 정보를 제공해야 한다.

실행 우선순위는 **official FiCR 진단 → cheap upper bound → detectability → gated candidate → forward-nested composition → 동등한 확인 교란 → 정보획득형 제출**이다.
