# Diverse Model Tournament and Bounded Specialist Portfolio Design

- 작성일: 2026-07-29
- 구현 저장소: `/config/workspace/SeaWind-v92-tabm-dashboard`
- 영구 비교 기준: `gbdt_v93_g3_xgb_c5_relaxed_probe_on_v92_tabm`
- 기준 실제 Total: `0.6322882665`
- 참고 실제 champion: `exp140_submission.csv`, 사용자 제공 Total `0.6412998842`
- 설계 상태: 승인 완료

## 1. 결정

다음 업그레이드는 GBDT weight·feature를 계속 미세 조정하는 단일 계보가 아니다.
서로 다른 역할의 base prediction, bounded specialist, diversity graft를 동일한
chronology·OOF·scorer 계약에서 비교하고, nested cross-fitting으로 조합하는
모델 포트폴리오를 구축한다.

팀원 실험 117·140의 exact CSV, OOF, embedding, compact bundle은 필수 입력이
아니다. 두 실험에서 확인된 다음 원리만 현재 데이터에 독립적으로 적용한다.

1. 강한 parent prediction을 보존한다.
2. timing, amplitude, target transfer처럼 오류 축을 분리한다.
3. correction을 제한하고 불확실하면 identity로 돌아간다.
4. 현재 validation보다 이전인 label·feature만 사용한다.
5. 최종 선택은 공식 Total과 FiCR migration으로 수행한다.
6. 신규 모델은 standalone 점수뿐 아니라 실제 paired graft gain으로 평가한다.

팀원 artifact를 나중에 확보하면 기존 실험을 대체하지 않고
`EXTERNAL_PREDICTION_GRAFT` 신규 lineage로만 추가한다.

## 2. 근거

### 2.1 팀원 실험에서 분리된 신호

| 비교 | 로컬 selection 변화 | 사용자 제공 실제 변화 | 해석 |
|---|---:|---:|---|
| Experiment 101 → 117 | `+0.001186850` | `+0.0009744103` | GEFS 기반 timing correction |
| Experiment 117 → 140 | `+0.0007220979` | `+0.0022134739` | G3 cross-group Bayesian residual |

실험 117은 원본 예측을 50% 보존한 확률가중 시간 이동으로 timing 오류를
수정했다. 실험 140은 G1/G2 representation과 strictly-prior G3 residual을 이용한
bounded Bayesian adapter로 G3 amplitude 오류를 수정했다.

### 2.2 현재 모델 계보에서 확인된 신호

- V9.3 실제 Total은 `0.6322882665`다.
- G1 bounded TabM은 로컬 3-fold에서 양수 신호가 있었다.
- G1 Residual TabR는 F2/F3에서 양수 신호가 있었다.
- CatBoost·XGBoost·LightGBM의 target별 방향이 달라 family disagreement를
  residual state로 사용할 가능성이 있다.
- 고비용 external fusion과 일부 GBDT 후보는 F2 양수 뒤 F3에서 반전됐다.
- 따라서 F1 discovery, F2 confirmation, F3 final confirmation을 분리해야 한다.

## 3. 목표와 비목표

### 3.1 목표

1. 실제 제출점수 최대화를 우선한다.
2. V9.3에 종속되지 않는 모델·오류 축을 탐색한다.
3. 팀원 artifact 없이 phase와 G3 transfer 가설을 독립 재구현한다.
4. candidate selection과 F2/F3 label 접근을 기술적으로 분리한다.
5. 하나의 policy를 구성하는 모든 fold·protocol·seed artifact를 완전한 lineage로
   연결한다.
6. 자동 승격과 제한적 leaderboard probe를 별도 경로로 운영한다.

### 3.2 비목표

1. Exp117·Exp140을 exact reproduction으로 주장하지 않는다.
2. Public score로 fold 가중치, cap, router coefficient를 사후 조정하지 않는다.
3. 첫 cycle부터 TCN, Transformer, router, G2 neural search를 동시에 열지 않는다.
4. validation support가 부족한 fold를 평가에서 제거하지 않는다.
5. standalone 점수가 낮다는 이유만으로 독립 residual source를 폐기하지 않는다.

## 4. 기준 모델과 연구 상태

### 4.1 Immutable benchmark anchor

V9.3은 장기 비교를 위한 영구 benchmark다.

- Exact key-aligned signed V9.3 prediction이 있으면 V9.3 대비 delta를 기록한다.
  없으면 `UNAVAILABLE_EXACT_ANCHOR`로 기록하고 reconstructed parent delta를
  V9.3 delta라고 부르지 않는다.
- cycle parent가 교체돼도 V9.3 benchmark는 바뀌지 않는다.
- V9.3이 실제 최종 parent가 아니어도 유지한다.

### 4.2 Cycle parent

Cycle parent는 한 연구 cycle 동안 specialist와 blend가 수정하는 동결 부모다.

- cycle 시작 시 한 번 동결한다.
- cycle 중 더 높은 후보가 나와도 즉시 교체하지 않는다.
- cycle 종료 후 promotion gate를 통과한 policy만 다음 cycle parent가 된다.

Cycle 1 parent는 다음 우선순위로 동결한다.

1. Exact signed V9.3 OOF/test package가 있으면 `EXACT_IMPORTED` V9.3
2. 없으면 현재 frozen code·data로 재생성한 `RECONSTRUCTED_EXACT_POLICY`
3. Exact policy 복원이 불가능하면 `RECONSTRUCTED_APPROXIMATION`

V9.3 public submission과 실제 Total은 어떤 경우에도 immutable leaderboard
benchmark로 별도 유지한다. Reconstructed parent를 V9.3 원본 lineage라고
표시하지 않는다.

### 4.3 Submission champion

Submission champion은 실제 점수가 가장 높은 제출 기록이다.

- OOF promotion과 별도 registry로 관리한다.
- 다음 제출 포트폴리오의 정보로만 사용한다.
- 자동으로 cycle parent가 되지 않는다.

Exp140은 exact CSV, SHA-256, 제출 ID, OOF lineage가 검증되기 전까지 사용자 제공
champion evidence로만 보존한다.

## 5. 역할 기반 Lane

### 5.1 Lane A — Base prediction pool

- V9.3 GBDT
- 재현 가능한 CatBoost·XGBoost·LightGBM component
- 검증된 TabM standalone 또는 base prediction
- 현재 환경에서 재생성 가능한 강한 tabular prediction
- 향후 검증된 외부 anchor prediction

### 5.2 Lane B — Bounded specialist

- GEFS timing phase reconstruction
- G1 amplitude·FiCR residual adapter
- G3 semantic-aligned cross-group Bayesian adapter
- GBDT·NWP disagreement specialist
- phase confidence·entropy shrinkage
- 제한적 regime calibration

모든 specialist는 다음 계약을 공유한다.

1. 하나의 오류 축만 수정한다.
2. correction 크기를 제한한다.
3. 증거가 약하면 exact identity를 사용한다.
4. 비대상 target은 exact parity를 유지한다.
5. actual 기반 inference gate를 금지한다.
6. official Total로 선택하고 1-nMAE·FiCR을 별도 보고한다.
7. FiCR 3×3 class transition을 저장한다.

### 5.3 Lane C — Diversity graft

- 기존 TabM prediction
- Residual TabR prediction
- GBDT family component prediction
- 확보 가능한 TCN prediction
- 확보 가능한 Coordinate Transformer prediction

TCN·Transformer artifact가 없으면 즉시 전체 재학습하지 않는다. Tier 1·2에서
새로운 다양성이 부족하거나 소형 pilot에서 paired graft gain이 확인될 때만
재학습한다.

### 5.4 Lane D — Combination and governance

- convex blend
- target별 blend
- cross-fitted residual stacking
- router complexity ladder
- cycle·lineage·hash·promotion 관리
- leaderboard evidence registry

## 6. Tier와 Cycle

### 6.1 정의

`Tier`는 실험의 우선순위와 선행조건을 나타내는 backlog다. `Cycle`은 동결된
parent를 공유하는 실제 연구 실행 단위다.

- 한 cycle당 독립 가설은 최대 3개다.
- 한 Tier에서 네 개 이상이 eligible이어도 사전 우선순위에 따라 최대 3개만
  실행한다.
- 남은 가설은 다음 cycle로 이월한다.

### 6.2 Tier 1

1. GEFS timing phase reconstruction
2. Exp140-inspired semantic-aligned G3 Bayesian adapter
3. 기존 local prediction을 이용한 G1 static diversity graft

### 6.3 Tier 2

사전 우선순위:

1. G1 small residual adapter
2. GBDT disagreement를 G3 adapter state에 추가
3. phase confidence shrinkage
4. G1 seasonal router

G1 small residual adapter의 첫 lineage는 G1 primary다. G2는 conditional shadow로
제한하고 parent를 변경할 수 없다.

### 6.4 Tier 3

사전 우선순위:

1. monthly router
2. limited nonlinear G3 adapter
3. Raw flat TCN
4. Coordinate Transformer

### 6.5 Tier 4

- month×6시간×부호 router
- G2 전용 대규모 neural discovery
- 대형 Transformer·spectral·graph operator
- historical OOF error-atlas 기반 고자유도 correction discovery

Tier 4는 앞 단계가 닫히거나 명시적인 미해결 오류가 확인된 경우에만 별도
cycle로 연다. Leaderboard evidence는 조사할 오류 축의 우선순위에만 사용하고
동일 lineage의 cap·weight·router coefficient를 선택하는 데 사용하지 않는다.

## 7. 검증 Track

### 7.1 Nested promotion track

저장소의 `rolling_3fold_v3_frozen`을 promotion의 주된 confirmation 증거로
사용한다.

| Target | F1 Discovery | F2 Confirmation | F3 Final confirmation |
|---|---|---|---|
| G1·G2 | 2023 H1 | 2023 H2 | 2024 전체 |
| G3 | 2023 H2 | 2024 H1 | 2024 H2 |

```text
nested_mean_delta
  = 0.5 × F2_delta
  + 0.5 × F3_delta
```

F2·F3 row를 합쳐 점수를 계산하지 않는다.

### 7.2 Dual-protocol stability track

- Canonical: 5개 × 90일, gap 0
- Recent: 4개 × 60일, gap 24시간

```text
dual_selection_delta
  = 0.5 × canonical_delta
  + 0.5 × recent_delta
```

Canonical·Recent는 F1/F2/F3와 시간적으로 겹치므로 추가 독립 holdout이 아니다.
정책 동결 후 기간 민감성과 장기·최근 방향성을 확인하는 stability guard다.
독립 표본 수 증가나 통계적 유의성 확대의 근거로 사용하지 않는다.

### 7.3 Immutable benchmark track

모든 후보에 다음 두 비교를 함께 기록한다.

```text
candidate - immutable V9.3
candidate - frozen cycle parent
```

Promotion은 cycle parent 대비로 결정한다.
Immutable V9.3 OOF/test package가 없으면 첫 비교는
`UNAVAILABLE_EXACT_ANCHOR`이며 leaderboard Total은 별도 benchmark evidence로만
유지한다.

## 8. 공식 Scorer 계약

행별 error rate:

```text
error_rate_i
  = abs(final_prediction_i - actual_i)
    / capacity_i
```

공식 평가 행:

```text
actual_i >= 0.10 × capacity_i
```

FiCR unit price:

```text
error_rate <= 0.06        → 4
0.06 < error_rate <= 0.08 → 3
error_rate > 0.08         → 0
```

정확히 6%는 class 4, 정확히 8%는 class 3에 포함한다.

```text
NMAE
  = official row의 error_rate 단순 평균

FiCR
  = Σ(actual_i × unit_price_i)
    / Σ(actual_i × 4)

Total
  = 0.5 × (1 - NMAE)
    + 0.5 × FiCR
```

Portfolio score는 target score의 단순 평균이 아니다. 모든 target의 matched
official row를 합쳐 NMAE는 row 평균, FiCR은 actual-weighted 합으로 계산한다.
Target score는 해당 target 행만 분리해 같은 공식으로 계산한다.

## 9. Gate Calibration

Tier 1 신규 결과를 보기 전에 과거 artifact만 이용해 threshold를 봉인한다.

### 9.1 Null and replay calibration

- 동일 prediction 반복 채점 차이
- 동일 실행 계약 replay 차이
- 비결정적 실행 replay 차이
- seed 간 score 분포
- fold·month·FiCR 변동
- paired operational-day bootstrap 분포

서로 다른 tolerance를 분리한다.

```text
numeric_score_tolerance
  scorer·serialization·동일 prediction 재채점의 수치 동일성

non_degradation_tolerance
  historical calibration으로 정한 실험상 비열화 허용폭

screen_negative_tolerance
  Stage 1 소표본에서 미세 음수를 즉시 탈락시키지 않는 허용폭

minimum_material_gain
  strict improvement 기준

material_regression_limit
  즉시 탈락 기준
```

판정 용어:

```text
score-equivalent:
  abs(delta) <= numeric_score_tolerance

non-degradation:
  delta >= -non_degradation_tolerance

strict improvement:
  delta >= minimum_material_gain

material regression:
  delta < -material_regression_limit
```

`numeric_score_tolerance`를 실험상 비열화 허용폭으로 재사용하지 않는다.
Calibration은 최소한
`numeric_score_tolerance < non_degradation_tolerance`를 만족하는지 검사하고,
`minimum_material_gain`과 `material_regression_limit`이 각자 strict improvement와
material regression을 구분하는지 historical replay로 확인한다.

### 9.2 Historical gate replay

다음 과거 계보에 현재 gate를 재적용한다.

- 명백히 실패한 base 후보
- C1·TabM·Residual TabR
- phase reconstruction
- G3 Bayesian adapter
- 기존 router 후보

목적은 과거 최고점을 다시 고르는 것이 아니라 실패, 안정 후보, bounded
non-promotion을 올바르게 분리하는지 확인하는 것이다.

### 9.3 Threshold freeze

결과를 signed `gate_calibration` artifact로 봉인한다.

- 모든 threshold 값
- 사용한 historical run 목록과 hash
- calibration 산식
- scorer·metric·cohort version
- 생성 코드와 환경 hash

Tier 1 결과를 본 뒤 바꿀 수 없다.

## 10. Stage Funnel과 Batch Seal

구현 책임은 다음처럼 분리한다.

- Cycle 0 Foundation: contract/dataclass, registry, scorer, gate 계산 순수 함수,
  policy seal 검증, refit parity 검증, submission parity 검증
- Tier 1 Axis Plans: 실제 prediction 생성, axis policy seal, axis별 audit/refit
  adapter
- Cycle 1 Closeout: F2/F3 batch orchestration, P4 조합, Stage 4 decision 실행,
  승인 policy full-refit 호출, role별 submission 생성, leaderboard/cycle close

Stage 4 decision, full-refit orchestration, submission build를 수행하는 governance
CLI는 각각 `build_portfolio_stage4_decision.py`,
`full_refit_portfolio_cycle.py`, `build_portfolio_submissions.py` 하나만 둔다.
Foundation은 별도 `decide_portfolio_cycle.py`를 제공하지 않는다.

### 10.1 Stage 0 — Integrity

- chronology
- scorer
- row key
- capacity
- official mask
- artifact hash
- OOF alignment
- gate calibration

### 10.2 Stage 1 — Cheap rejection screen

Score-based screen은 target별 F1 내부에서만 수행한다.

```text
F1의 첫 30 complete operational days = F1_SCREEN
F1의 나머지 complete operational days = F1_DISCOVERY
```

두 구간은 겹치지 않는다. F1 complete day가 60일 미만이라 discovery 30일을
보존할 수 없으면 score-based screen을 열지 않고 integrity-only screen만
수행한다. F2·F3·Canonical·Recent label은 Stage 1 reject에 사용할 수 없다.
Canonical·Recent는 정책 동결 후 dual-protocol stability guard로만 평가한다.
F1 screen의 positive 결과도 승격 증거로 사용하지 않는다.

즉시 Reject:

- integrity 오류
- F1_SCREEN delta가 `-material_regression_limit` 미만
- 충분한 F1_SCREEN day block이 있고 paired bootstrap 개선 가능성이 calibration
  기준보다 낮음

Tolerance 안의 미세 음수는 F1_DISCOVERY로 넘긴다. Stage 1은 rejection-only며
F1_DISCOVERY 결과로 survivor를 선택한다.

### 10.3 Stage 2 — Discovery and policy freeze

F1에서 component, target scope, cap, weight 후보, router 상한, selection rule을
봉인한다.

### 10.4 Stage 3 — Nested confirmation

단독 base·specialist:

```text
F1 discovery에서 설정 동결
→ F2 confirmation
→ F1+F2로 사전 정의된 갱신
→ F3 final confirmation
```

Combination:

```text
F1에서 component·weight·router complexity 선택
→ F1 meta-train으로 F2 prediction
→ F1+F2 사전 규칙으로 최종 policy 동결
→ F1+F2 meta-train으로 F3 prediction
→ F3 final confirmation
```

F3 결과 후 component, weight, cap, target scope, router 단계, seed, protocol
가중치를 바꿀 수 없다.

### 10.5 Evaluation batch seal

개별 artifact가 아니라 stage 전체를 봉인한다.

```text
evaluation_batch_id
stage_id
expected_prediction_slots
produced_artifact_ids
terminal_slot_statuses
unavailable_policy_ids
not_eligible_policy_ids
batch_sealed_at
metrics_released_at
```

`ExpectedPredictionSlot`은 artifact ID를 사전 생성하지 않고 다음 contract key로
생성 의무를 표현한다.

```text
candidate_policy_id
protocol_id
fold_id
target_scope
seed_or_aggregate
```

한 batch의 모든 contract-frozen 후보가 `PREDICTIONS_SEALED`,
`TECHNICAL_FAILED`, `CANCELLED`, `UNAVAILABLE`, 또는 `NOT_ELIGIBLE`로
종결되기 전에는 해당 batch의 어떤 metric도 공개하지 않는다.

F3 batch에는 최소 다음 policy를 포함한다.

- individual G1 survivor
- individual G3 survivor
- individual phase survivor
- P4 combined policy
- cycle parent control

Best-single은 별도 prediction policy나 slot이 아니다.
`f2_best_single_reference_policy_id`와
`f3_best_single_reference_policy_id`가 위 individual policy 중 하나의 기존
artifact를 참조한다.

`expected_prediction_slots`에는 contract상 생성해야 하는 slot만 넣고, 생성
뒤 실제 artifact ID 또는 terminal status를 연결한다. Artifact ID는 사전
예약하지 않는다. F1 survivor가 없어 F2/F3 진입 자격이 처음부터 없는 policy는
`not_eligible_policy_ids`에 기록한다. `UNAVAILABLE`은 진입 자격은 있었지만
artifact나 실행 조건을 확보하지 못한 경우에만 사용한다. Unavailable 또는
not-eligible policy는 사유와 상태를 확정한 뒤에만 batch를 닫는다.

F2 이후 순서:

```text
F2 evaluation batch seal
→ F2 metrics release
→ F1+F2 갱신 규칙 기계 실행
→ F3 contract freeze
→ signed label-access manifest 발급
→ F2 label을 F3 training에 허용
```

`label_access_manifest_hash`를 Cycle Registry와 Execution Run Registry에
저장한다.

### 10.6 Stage 4 — Machine decision and portfolio construction

F3와 dual-protocol audit가 끝난 policy에 모든 gate matrix를 기계적으로
적용한다.

- `CYCLE_APPROVED`, `BOUNDED_UPSIDE`, `ORTHOGONAL_DIVERSITY` 판정
- promotion 결과와 Submission A·B·C 역할 봉인
- `decision_record.json`과 decision hash 생성
- next-parent selection rule 실행 결과 봉인

이 단계 뒤에는 재학습·재선택·재튜닝하지 않는다. OOF promotion은 Stage 4에서
완료된다.

### 10.7 Stage 5 — Locked full refit

Stage 4에서 승인·봉인된 policy만 전체 이력으로 refit하고 독립 replay, test
prediction, lineage, hash 감사를 수행한다.

### 10.8 Stage 6 — Limited leaderboard probe

- Submission A: `Cycle-approved`
- Submission B: `Bounded upside`
- Submission C: `Orthogonal diversity`

같은 lineage의 미세 cap·weight 차이는 제출하지 않는다.
Leaderboard 결과로 Stage 4 promotion, 제출 역할, next-parent selection을
변경할 수 없다.

### 10.9 Stage 7 — Cycle close

- Stage 4에서 봉인된 promotion 결과 적용
- next cycle parent 등록
- Submission champion registry 갱신
- 다음 가설 backlog와 leaderboard evidence 기록
- cycle root manifest 봉인

## 11. Promotion과 제출 자격

### 11.1 Cycle-approved base

최종 수치는 `gate_calibration`에서 읽는다. 최소 계약:

- F2·F3 non-degradation
- nested mean material gain
- Canonical·Recent 방향성 guard
- dual selection material gain
- worst-target·cohort guard
- replay·integrity 통과

Base prediction에는 일괄 5% volume hard gate를 적용하지 않는다. target·month별
volume 변화와 residual 개선을 함께 평가하고 base 전용 상한은 calibration에서
봉인한다.

### 11.2 Cycle-approved specialist

- 수정 target의 F2·F3 non-degradation
- target nested mean strict improvement
- portfolio nested·dual gate
- 비대상 target identity
- correction cap·fallback·uncertainty 계약
- worst-target·cohort guard

후보별 별도 gate는 `gate_id`, metric level, comparison parent, aggregation 식,
threshold를 registry에 기록한다.

### 11.3 Cycle-approved combination

F2 baseline은 F1 결과만으로 고른 best-single policy다. F3 baseline은 F1+F2
규칙으로 고르고 F3를 보기 전에 봉인한 best-single policy다.

```text
f2_combination_gain
  = P4_F2_delta
    - delta(f2_best_single_reference_policy_id, F2)

f3_combination_gain
  = P4_F3_delta
    - delta(f3_best_single_reference_policy_id, F3)

nested_combination_gain
  = 0.5 × f2_combination_gain
  + 0.5 × f3_combination_gain
```

두 best-single ID는 각각 기존 individual policy를 참조하며 새 prediction
artifact를 만들지 않는다.

- F2·F3 non-degradation
- nested combination material gain
- stage별 frozen best-single reference 대비 nested gain
- dual direction
- worst-target·cohort guard
- 완전한 cross-fitting

F3에서 실제로 가장 높았던 single component는 사후 진단일 뿐 baseline 선택에
사용하지 않는다.

### 11.4 Bounded upside

- integrity·identity·chronology·direction·cohort guard 통과
- 실패한 gate는 scalar performance gate 최대 1개
- 실패 폭은 frozen bounded-upside margin 이내
- 같은 가설·lineage에서 최대 1개
- F3 결과 후 설정 변경 없음

### 11.5 Orthogonal diversity

- prediction·residual correlation 보고
- 10%·20%·30% graft를 F1 또는 F1+F2 규칙으로 선택
- F2·F3 paired blend non-degradation
- nested blend material gain
- stage별 frozen best-single reference 대비 gain
- target 또는 FiCR migration에서 독립 이득
- worst-cohort guard

Residual correlation만으로 채택하지 않는다.

## 12. Volume과 Cohort

Target별 전체 prediction row에서 다음을 계산한다.

```text
target_volume_delta
  = Σ(candidate_final - parent_final)
    / Σ(parent_final)
```

Official-row volume은 보조 지표다.

- bounded specialist: 5% 이내 자동 승격 가능, 5~10% Hold, 10% 초과 Reject
- combination: 5% 이내 원칙, 초과 시 component·weight 감사 후 Hold
- base: 공통 5% hard gate 없음

Hard cohort eligibility:

- official row 120개 이상
- operational day 15일 이상
- distinct bootstrap day block 15개 이상

미달 cohort는 사전 정의된 인접 cohort와 병합하거나 진단으로만 보고한다.

## 13. FiCR Migration

Old class와 new class의 3×3 transition을 저장한다.

| Old \ New | 4 | 3 | 0 |
|---|---:|---:|---:|
| 4 | 4→4 | 4→3 | 4→0 |
| 3 | 3→4 | 3→3 | 3→0 |
| 0 | 0→4 | 0→3 | 0→0 |

각 transition에 row 수, actual 합, capacity 합을 저장한다.

```text
reconstructed_ficr_delta
  = Σ actual_i × (new_unit_price_i - old_unit_price_i)
    / Σ actual_i × 4
```

```text
abs(reconstructed_ficr_delta - direct_scorer_ficr_delta)
  <= numeric_score_tolerance
```

추가로 6%·8% 진입·이탈 row 수와 비율, actual-weighted mass,
capacity-weighted mass, net migration을 보고한다.

## 14. Tier 1 모델 계약

### 14.1 GEFS timing phase reconstruction

첫 lineage는 target별 독립 classifier다.
Lineage ID는 `EXP117_INSPIRED_GEFS_PHASE_RECONSTRUCTION`으로 고정한다.
GEFS source를 확인하지 못하면 이 hypothesis는 `UNAVAILABLE`이며 단일 GFS를
같은 semantic ID로 대체하지 않는다. GFS phase를 시도하려면
`GFS_PHASE_RECONSTRUCTION` shadow hypothesis를 별도 hypothesis ID, feature
schema hash, source manifest, gate ID, F1 selection으로 다음 cycle backlog에
등록한다.

입력:

- frozen cycle parent의 target별 24시간 CF profile
- GEFS 10m 풍속 24시간 profile
- day-of-year sin/cos

Feature:

- level·dispersion
- total variation
- 최대 상승·하락 ramp와 시각
- Fourier amplitude·phase
- parent·GEFS lag correlation
- 계절 위치

이 데이터는 시간당 1행이다.

```text
shift ∈ {-2, -1, 0, +1, +2시간}
      = {-2, -1, 0, +1, +2 rows}
```

운영일은 `01:00`부터 다음 날 `00:00`까지 정확히 24개 timestamp다. Parent와
GEFS profile이 모두 완전해야 한다. 누락·중복·비유한 값이 있으면 identity다.
Cycle 0에서
`forecast_kst_dtm → operational_day_id → operational_hour_index 0..23 →
submission row key` parity를 official key와 먼저 검증한다. Exact parity일
때만 `KST_0100_TO_NEXT_0000_V1`을 봉인하며, 불일치하면 Phase contract를
동결하지 않고 official key에 맞는 새 schema version을 설계한다.

Shift 부호는 모든 label, probability column, diagnostics에 동일하게 적용한다.

```text
positive shift = profile delay
negative shift = profile advance
```

Action label:

- 최소 official row/day를 calibration에서 동결한다.
- shift score가 `action_label_tie_tolerance` 안에서 동률이면 identity를 고른다.
- standardization과 classifier fit은 strictly-prior day만 사용한다.

Lag correlation:

- parent와 GEFS를 day-level z-normalization한다.
- lag는 `{-2,-1,0,+1,+2시간}`으로 동결한다.
- flat profile은 correlation 0과 flat flag를 사용한다.

Classifier:

```text
multinomial logistic regression
C = 0.25
phase_weight = 0.5
```

첫 lineage에서 설정을 바꾸지 않는다.

Target scope는 7개 subset을 탐색하지 않는다. F1에서 각 target 단독 policy를
평가하고 사전 동결한 target gate를 통과한 target들의 union만
`P3_candidate` scope로 봉인한다.

Fallback:

- prior source day 60일 미만
- action class 2개 미만
- profile 불완전
- 첫 fold prior history 없음

모두 exact identity이며 fold를 평가에서 제외하지 않는다.

### 14.2 Exp140-inspired semantic-aligned G3 Bayesian adapter

이 후보는 Exp140 exact reproduction이 아닌 `NEW_EXPERIMENTAL_LINEAGE`다.

Source input:

- calendar·lead
- 공통 NWP control surface
- group-local physics
- LDAPS/GFS alignment·disagreement
- group static
- missing indicator

Grid 번호나 group prefix가 아니라 semantic role로 정렬한다.

첫 compact schema는 다음으로 고정한다.

```text
feature_schema_version = G3_COMPACT_STATIC_65_V3

33 calendar/weather/cross-source values
+ group_id_is_g1 1
+ group_id_is_g2 1
+ normalized latitude 1
+ normalized longitude 1
+ normalized capacity 1
+ 27 weather/cross-source missing indicators
= 65 inputs
```

G3는 `group_id_is_g1=0`, `group_id_is_g2=0`으로 표현한다.
`group_id_is_g3` column은 만들지 않는다. 이 version은 이전 66-input schema나
33-value+33-mask compact schema의 hash를 재사용하지 않는다.

Group static은 `inference_context/authorized`에서만 읽는다. Source head는
`Linear → Sigmoid`로 `[0,1]` CF를 출력한다. G1/G2 group-balanced loss는
`w_i = N / (2 × N_group(i))`와
`Σ(w_i × SmoothL1_i) / Σw_i`로 고정한다.

Source encoder:

```text
aligned values + missing mask
→ 256 GELU, Dropout 0.1
→ 128 GELU, Dropout 0.1
→ 64d embedding
→ G1/G2 CF head
```

- G1/G2만 학습
- SmoothL1, AdamW
- preprocessing은 fold의 strictly-prior source row만 사용
- Stage 1 seed 42
- Full confirmation seeds 17·42·73 prediction 평균
- best seed 선택 금지

Ablation:

```text
B0 = cycle-parent exact identity
B1 = Bayesian Ridge(parent + local component state)
B2 = B1 + source-head prediction
B3 = B2 + frozen 64d embedding
B4 = B3 + posterior reliability shrinkage
```

F1에서 B1~B4를 비교하고 사전 tie-break로 survivor 최대 1개를 고른다.
F2/F3는 survivor만 확인한다.

Residual:

```text
G3 actual CF - frozen_cycle_parent G3 CF
```

Correction:

```text
reliability
  = noise_variance
    / (noise_variance + epistemic_variance)

bounded_delta
  = reliability
    × 0.04
    × tanh(mu / 0.04)
```

G1/G2는 exact identity다. Support 부족과 technical failure를 분리한다.

```text
strictly-prior G1/G2 source rows 또는 source days
  < frozen source minimum
→ B0 exact identity
→ fold를 평가에 포함

strictly-prior G3 adapter rows
  < minimum_adapter_rows
→ B0 exact identity
→ fold를 평가에 포함
```

Support minimum은 score에 맞추지 않고 architecture로 정한다.

```text
minimum_source_complete_days_per_group = 60

minimum_source_rows_per_group
  = max(minimum_source_complete_days_per_group × 24,
        20 × source_input_dimension)

minimum_adapter_rows
  = max(500, 5 × Bayesian design dimension)
```

Schema freeze 시 계산한 정수값을 contract에 저장한다. Historical calibration은
threshold별 fallback 비율 sensitivity만 보고하며 score로 minimum을 선택하지
않는다. Source group은 complete-day와 eligible-row 기준을 모두 통과해야 한다.

다음은 support 부족이 아니라 technical failure다.

- feature·missing-mask schema mismatch
- non-finite embedding 또는 source-head prediction
- optimizer failure
- checkpoint integrity failure
- adapter scaling·fit chronology 위반

Technical failure는 `TECHNICAL_FAILED`로 종결하고 identity prediction으로
조용히 대체하지 않는다.

Embedding standardization, source-head scaling, component-state scaling,
Bayesian Ridge fitting은 모두 해당 validation보다 strictly-prior인 G3 adapter
row만 사용한다. Source encoder input preprocessing은 해당 validation보다
strictly-prior인 G1/G2 source row만 사용한다.

신규 lineage의 gate는 기존 Exp140 `+0.0010`을 자동 상속하지 않는다.

Full refit은 Option A로 고정한다. 모든 pre-test eligible G1/G2 source history로
seed별 final encoder를 학습해 고정한 뒤, 같은 encoder로 historical G3 adapter
row와 test G3를 모두 encode한다. G3 label은 encoder fit에 사용하지 않고,
historical G3 parent/component state는 leakage-safe OOF만 사용한다.

### 14.3 G1 static diversity graft

Frozen cycle parent는 `w=0` identity control이다.

초기 alternative:

- bounded TabM G1
- Residual TabR G1
- 재현 가능한 CatBoost·XGBoost·LightGBM G1 component

```text
candidate(w)
  = (1-w) × cycle_parent
  + w × alternative

w ∈ {0.10, 0.20, 0.30}
```

모든 alternative는 동일 row·fold·cutoff, label-blind OOF, 완성 prediction,
prediction hash를 가져야 한다.

Provider는 stage별로 materialize한다.

```text
inventory
  → code/config/source availability만 확인

F1_SCREEN/F1_DISCOVERY
  → contract 등록 provider 전체 prediction 생성
  → provider×weight survivor 하나 동결

F2
  → F1 survivor provider·weight만 생성

F2 batch release
  → F3 contract와 signed label-access manifest 발급

F3
  → 같은 survivor provider·weight만 생성

Dual protocol
  → F3 전에 봉인된 같은 policy만 생성
```

기존 F2/F3 OOF를 import하려면 동일 fold/cutoff, validation-label blindness,
완전한 key coverage, source config/model hash, stage별 training cutoff 증거가
모두 필요하다. 하나라도 없으면 stage별로 재생성한다. G1 individual의
comparison parent는 항상 frozen cycle parent다.
`f2_best_single_reference_policy_id`,
`f3_best_single_reference_policy_id`는 P4 combination gain 평가용 참조일 뿐
별도 prediction policy가 아니다.

다음 diversity 진단을 필수로 한다.

- alternative−frozen cycle parent correction vector
- frozen parent 내부 TabM correction과 Pearson·Spearman correlation
- correction sign overlap
- magnitude overlap
- paired graft gain

사실상 같은 correction이면 diversity source가 아니라 correction-strength
variant로 분류한다.

## 15. Cycle 1 Combination과 Parent 선택

Nested construction 단계에서는 아직 `Cycle-approved`라는 이름을 사용하지
않는다.

```text
P0_control   = frozen cycle parent
P1_candidate = F1에서 선택·봉인된 G1 policy
P2_candidate = F1에서 선택·봉인된 G3 policy
P3_candidate = F1에서 선택·봉인된 phase policy
P4_candidate = F1에서 subset·순서를 봉인한 combination policy
```

F2용 P4는 F1에서 선택·봉인된 axis policy를 사용한다. F3용 P4는 동일한 module
subset과 순서를 유지하면서 F1+F2의 사전 갱신 규칙으로 동결된 axis policy를
사용한다.

P4가 사용하는 module subset은 F1에서 하나만 허용한다. 가능한 G1+G3,
G1+phase, G3+phase, 전체 조합을 F2/F3 결과 뒤 사후 비교하지 않는다. F2/F3
결과 뒤 component 추가·교체, module 순서 변경, 새로운 subset 탐색을 금지한다.
필수 module이 technical failure이면 다른 subset으로 대체하지 않는다.

F3와 dual-protocol gate가 끝난 뒤에만 다음 승인 이름을 부여한다.

```text
P1 = gate를 통과한 G1 Cycle-approved policy
P2 = gate를 통과한 G3 Cycle-approved policy
P3 = gate를 통과한 phase Cycle-approved policy
P4 = gate를 통과한 combined Cycle-approved policy
```

P4 candidate는 별도 combination lineage이며 F2/F3 nested confirmation을
통과해야 한다.

Parent 선택 규칙은 F2 전에 봉인한다.

1. P4가 promotion과 stage별 frozen best-single reference 대비 nested
   combination gate를 통과하면 P4를 선택한다.
2. P4가 실패하면 Cycle-approved individual 중 pre-F3 frozen rule의 최고 policy를
   고른다.
3. 모두 실패하면 기존 parent를 유지한다.

Cycle contract의 `parent_selection_rule_hash`는 다음 정렬 순서를 봉인한다.

1. primary: frozen nested promotion metric
2. secondary: `dual_selection_delta`
3. tertiary: worst-target delta
4. tie-break 1: module 수와 router 단계가 더 단순한 policy
5. tie-break 2: mean absolute effective correction이 작은 policy
6. tie-break 3: 사전 axis priority `G3 → phase → G1`

Phase composition:

```text
q
  = phase_model(
      original_frozen_parent_profile,
      GEFS_profile
    )

amplitude_corrected
  = frozen_cycle_parent
    + Σ frozen correction_a
      for a in selected_subset ∩ {G1, G3}

combined, if phase in selected_subset
  = phase_reconstruct(
      amplitude_corrected,
      frozen_q
    )

combined, if phase not in selected_subset
  = amplitude_corrected
```

`q`는 original frozen parent profile로 만들고 shift 대상은
amplitude-corrected profile이다.
P4는 개별 phase와 다른 prediction·policy·hash를 가진다.

## 16. Tier 2·3 진입 조건

- GBDT disagreement G3 adapter: Tier 1 G3 adapter가 Cycle-approved이거나 최종
  parent에 포함된 경우
- phase confidence shrinkage: phase module이 Cycle-approved이고 entropy와
  기간별 gain 차이가 확인된 경우
- seasonal router: G1 static graft가 Cycle-approved인 경우
- nonlinear G3 adapter: 선형 G3 adapter가 통과했지만 비선형 잔차가 확인된 경우
- monthly router: seasonal router가 global router보다 untouched nested
  confirmation에서 개선된 경우

G1 small residual adapter는 살아남은 upstream state만 사용할 수 있다. Phase가
탈락하면 phase entropy·delta를 입력으로 만들지 않는다. Monotonic GAM 제약은
물리적 방향이 사전 정의된 feature에만 적용한다.

## 17. Artifact와 Label Embargo

### 17.1 저장 영역

```text
predictions/unsealed/
predictions/sealed/
inference_context/authorized/
training_labels/authorized/
evaluation_labels/restricted/
metrics/released/
registries/
```

동일 OS 사용자의 디렉터리 권한만으로 embargo를 주장하지 않는다. Model
Trainer, Prediction Writer/Normalizer, Evaluator를 별도 역할로 실행한다.

- Model Trainer는 signed stage training-label manifest가 허용한 과거
  `actual`만 읽는다. 현재 validation restricted label은 mount하지 않는다.
- Prediction Writer/Normalizer는 model output과 authorized context만 읽고
  prediction artifact에 `actual`, `is_official`을 남기지 않는다.
- Evaluator만 sealed prediction, authorized context, restricted label을
  join한다.
- Selection process는 restricted label root를 읽을 수 없다.

### 17.2 Authorized inference context

Capacity는 validation label이 아니라 inference 시점에 알려진 정적 정보다.

```text
protocol_id
target
fold_id
forecast_kst_dtm
capacity
inference-available static metadata
```

Prediction Writer는 authorized context를 이용해 clipping한다. Capacity source of truth는
`inference_context/authorized`다.

Registry:

```text
inference_context_manifest_hash
capacity_content_hash
capacity_schema_version
```

Evaluation label에 capacity가 중복돼도 authorized context와 hash parity를
검사한다.

### 17.3 Restricted evaluation label

```text
protocol_id
target
fold_id
forecast_kst_dtm
actual
is_official
```

Evaluator는 다음을 join한다.

```text
sealed prediction
+ authorized inference context
+ restricted evaluation label
```

Trainer가 signed stage manifest에 없는 actual을 읽거나 현재 validation
restricted label을 열면 실패한다. Provider raw output에 label column이 함께
있을 수는 있지만 Prediction Writer는 명시된 prediction column만 추출하며
sealed artifact에 `actual`·`is_official`이 남으면 실패한다.

## 18. Prediction Schema

Common core:

```text
protocol_id
target
fold_id
forecast_kst_dtm
preclip_prediction
final_prediction
clipping_delta
```

Base:

```text
model_raw_prediction
preclip_prediction = model_raw_prediction
final_prediction = clip(preclip_prediction, 0, capacity)
```

Additive specialist:

```text
anchor_prediction
raw_correction
bounded_correction
preclip_prediction = anchor_prediction + bounded_correction
effective_correction = preclip_prediction - anchor_prediction
final_prediction = clip(preclip_prediction, 0, capacity)
clipping_delta = final_prediction - preclip_prediction
```

Phase:

```text
anchor_prediction
phase_mix_prediction
phase_weight
preclip_prediction
  = (1 - phase_weight) × anchor_prediction
    + phase_weight × phase_mix_prediction
effective_correction = preclip_prediction - anchor_prediction
final_prediction = clip(preclip_prediction, 0, capacity)
clipping_delta = final_prediction - preclip_prediction
```

Combination core에는 최종 prediction을 저장하고 component artifact ID, frozen
weight, router policy, phase ordering은 policy manifest로 연결한다.

Reliability, entropy, cap hit, router state는 optional diagnostics sidecar에
저장한다.

## 19. Registry 계층

### 19.1 Cycle Registry

```text
cycle_id
cycle_contract_hash
frozen_parent_policy_id
eligible_hypothesis_ids
fold_schema_version
scorer_version
gate_calibration_hash
metric_schema_version
cohort_schema_version
operational_day_schema_version
pre_f3_selection_rule_hash
parent_selection_rule_hash
combination_policy_hash
label_access_manifest_hash
status
```

### 19.2 Hypothesis Registry

```text
hypothesis_id
cycle_id
tier
role
target_scope
lineage_type
parent_hypothesis_id
primary_or_shadow
gate_id
hypothesis_contract_hash
source_run_ids
seed_aggregation_contract
required_artifact_roles_hash
```

### 19.3 Execution Run Registry

```text
run_id
hypothesis_id
model_family
code_commit
config_hash
environment_lock_hash
feature_schema_hash
input_data_manifest_hash
inference_context_manifest_hash
feature_cutoff
seed_contract
replay_mode
label_access_manifest_hash
execution_status
```

### 19.4 Attempt Registry

```text
attempt_id
run_id
started_at
ended_at
device_contract
environment_hash
exit_code
failure_category
log_hash
```

같은 config·seed·feature·library·device contract의 runtime 재시도만 같은
`run_id` 아래 새 attempt가 된다. 계약이 바뀌면 새 run이다.

한 attempt의 복수 output은 별도 Attempt Output Registry로 연결한다.

```text
attempt_id
artifact_id
output_role
```

`output_role`은 `PREDICTION`, `CHECKPOINT`, `DIAGNOSTIC`,
`SEED_AGGREGATE`, `LOG_BUNDLE` 중 하나다.

### 19.5 Prediction Artifact Registry

```text
artifact_id
run_id
protocol_id
fold_id
target_scope
seed_or_aggregate
row_key_hash
canonical_content_hash
file_sha256
parent_prediction_hash
identity_mode
identity_max_abs_delta
identity_row_count
identity_content_parity
sealed_at
```

### 19.6 Evaluation Batch Registry

```text
evaluation_batch_id
cycle_id
stage_id
expected_prediction_slots
produced_artifact_ids
terminal_slot_statuses
unavailable_policy_ids
not_eligible_policy_ids
batch_status
batch_sealed_at
metrics_released_at
```

각 `ExpectedPredictionSlot`은 `candidate_policy_id`, `protocol_id`, `fold_id`,
`target_scope`, `seed_or_aggregate`를 가진다. Contract freeze 시 artifact ID를
요구하지 않으며 batch close 전에 actual artifact ID 또는 terminal status와
결합한다.

### 19.7 Evaluation Registry

```text
evaluation_id
artifact_id
evaluation_batch_id
scorer_version
label_artifact_hash
metric_schema_version
cohort_schema_version
operational_day_schema_version
metrics_hash
audit_report_hash
identity_score_delta
identity_audit_result
identity_evidence_hash
```

### 19.8 Candidate Policy Registry

하나의 후보 policy를 구성하는 모든 artifact를 묶는다.

```text
candidate_policy_id
candidate_policy_hash
cycle_id
hypothesis_id
parent_policy_id
role
target_scope
component_artifact_ids
nested_artifact_ids
dual_protocol_artifact_ids
diagnostic_artifact_ids
seed_aggregation_contract
required_artifact_roles_hash
frozen_policy_hash
comparison_policy_id
status
```

Policy seal은 모든 hypothesis에 seed aggregate를 일괄 요구하지 않고 frozen
`required_artifact_roles[hypothesis_id]`를 읽는다.

```text
G3 adapter
  seed_aggregation_contract = MEAN_17_42_73
  required = F2, F3, Canonical, Recent, SEED_AGGREGATE,
             diagnostics, identity evidence, replay

Phase
  seed_aggregation_contract = NONE
  required = F2, F3, Canonical, Recent,
             diagnostics, identity evidence, replay

G1 graft
  seed_aggregation_contract = PROVIDER_FROZEN_AGGREGATE | NONE
  required = F2, F3, Canonical, Recent,
             provider lineage, diagnostics, identity evidence, replay
  SEED_AGGREGATE는 provider contract가 요구할 때만 필수
```

Required role의 artifact가 누락되거나 F2, F3, Canonical·Recent, diagnostics,
identity evidence가 서로 다른 frozen policy hash를 가지면 policy seal을
실패시킨다.
Policy `status`는 최소 `CONSTRUCTION_CANDIDATE`, `NOT_ELIGIBLE`, `SEALED`,
`EVALUATED`, `DECIDED`를 구분한다. `NOT_ELIGIBLE`은 실행 실패가 아니라 F1
selection 결과 다음 stage 진입 대상이 아니었음을 뜻한다.

### 19.9 Decision Registry

```text
decision_id
cycle_id
candidate_policy_ids
gate_id
gate_calibration_hash
decision_input_hash
gate_result_hash
decision_outcome
decision_reason
decided_at
```

## 20. Execution Status와 Decision Outcome

Execution status:

```text
DRAFT
CONTRACT_FROZEN
RUNNING
PREDICTIONS_SEALED
SCORED
AUDITED
DECIDED
TECHNICAL_FAILED
CANCELLED
UNAVAILABLE
```

Decision outcome:

```text
CYCLE_APPROVED
BOUNDED_UPSIDE
ORTHOGONAL_DIVERSITY
HOLD
REJECT
INTEGRITY_FAILED
REPLAY_FAILED
UNAVAILABLE_FOR_COMPARISON
```

Runtime 실패는 `TECHNICAL_FAILED`와 null decision outcome을 갖는다.

## 21. Hash와 Identity

두 hash를 분리한다.

- `file_sha256`: 실제 파일 bytes
- `canonical_content_hash`: 논리 table 내용

Canonical hash:

1. `(protocol_id,target,fold_id,forecast_kst_dtm)` stable sort
2. timestamp를 `YYYY-MM-DDTHH:MM:SS+09:00`으로 정규화
3. schema-version column order
4. dtype 고정
5. little-endian float64와 `-0.0 → +0.0`
6. prediction core NaN·Inf 금지
7. timestamp UTC nanosecond int64 encoding
8. UTF-8 length-prefixed string encoding
9. canonical schema header와 column bytes 결합
10. SHA-256

Parquet compression이 달라도 content hash는 같아야 한다.

Identity:

- EXACT: canonical content hash parity
- TOLERANCE: max-abs delta, score delta, row 수, audit result를 함께 저장

## 22. Gate와 Decision

각 policy에 기계식 gate matrix를 만든다.

```text
gate_name
metric_value
threshold
tolerance
comparison
pass_fail
evidence_artifact_id
```

`decision_record.json`:

```text
decision_input_hash
gate_result_hash
automatic_outcome
manual_override
override_reason
approver
timestamp
```

기본은 `manual_override=false`다. 수동 개입은 더 보수적인 HOLD·REJECT로
내리는 경우만 허용한다. Integrity·replay 실패를 승인으로 올릴 수 없다.

`DECIDED` 뒤 artifact가 바뀌면 cycle root manifest가 깨지고 새 lineage가
필요하다.

## 23. Locked Full Refit

```text
full_refit_run_id
source_candidate_policy_id
source_decision_id
source_oof_artifact_ids
frozen_policy_hash
full_refit_of_lineage_id
training_data_manifest_hash
test_prediction_artifact_id
test_prediction_hash
```

다음 parity를 자동 확인한다.

- component
- target scope
- cap
- seed aggregation
- preprocessing
- feature schema
- router 단계
- phase ordering
- 학습 절차와 hyperparameter

전체 이력으로 coefficient를 refit할 수 있지만 weight, cap, target scope,
router complexity, feature subset을 재선택할 수 없다.

## 24. Submission Manifest

```text
test_prediction_artifact_id
sample_submission_key_hash
submission_row_key_hash
submission_value_hash
submission_csv_sha256
submission_builder_code_hash
```

자동 검사:

- sample submission 행 수
- target·timestamp·row order parity
- duplicate·missing key 0건
- test artifact와 CSV value parity
- capacity clipping parity

## 25. Leaderboard Evidence

```text
public_total
public_one_minus_nmae
public_ficr
score_source
score_verified_at
evidence_hash
```

공개되지 않은 값은 null로 둔다. 로컬 지표로 채우지 않는다.

방향 판정:

```text
EXPECTED_POSITIVE_ACTUAL_POSITIVE
EXPECTED_POSITIVE_ACTUAL_NONPOSITIVE
EXPECTED_NONPROMOTION_ACTUAL_POSITIVE
INCOMPARABLE
```

실제 결과는 champion registry와 다음 가설 우선순위에만 사용한다.

## 26. 오류 처리

Hard failure:

- chronology·cutoff 위반
- duplicate·missing key
- actual·capacity·mask parity 실패
- non-finite prediction
- validation label 접근
- source feature·missing-mask schema mismatch
- optimizer·checkpoint integrity failure
- scorer migration parity 실패
- non-target identity 실패
- submission lineage 실패

Specialist identity fallback:

- phase profile 불완전
- prior source day 부족
- G3 adapter prior row 부족
- action class 부족
- posterior support 부족

Fold는 제거하지 않는다.

Base·graft가 모든 OOF row를 덮지 못하면 부분 merge나 parent fill을 금지하고
`UNAVAILABLE_FOR_COMPARISON`으로 종료한다.

실패한 seed만 제외하고 평균하지 않는다.

## 27. 감사

### 27.1 Chronology

- operational cutoff 이전 feature만 허용
- source encoder·adapter·meta learner training end 확인
- validation timestamp보다 미래 label 금지
- preprocessing 통계도 strictly-prior

### 27.2 Identity

- non-target max-abs delta
- exact hash 또는 tolerance evidence
- row·key·dtype parity

### 27.3 Correction

- cap 위반 0
- fallback 사유별 row·day
- cap hit rate
- raw→bounded→preclip→final reconciliation
- target·month별 correction volume

### 27.4 Replay

Exact replay는 동일 data, code/config, container/library, device class,
deterministic execution contract를 모두 충족할 때만 요구한다. 그 외에는
family별 frozen tolerance로 prediction, score, correlation, seed contract를
감사한다.

## 28. 테스트

Unit:

- 10% official mask boundary
- 6%·8% FiCR inclusive boundary
- raw·preclip·final 순서
- correction cap
- 시간별 ±1·±2 row shift
- day boundary identity
- volume delta
- 3×3 FiCR migration
- tolerance 용어 분리

Property:

- final prediction `[0,capacity]`
- non-target identity
- correction reconciliation
- F2/F3 meta learner cutoff
- F3 metric을 selection 함수가 읽지 못함

Integration:

- synthetic F1→F2→F3 cycle
- individual과 combination nested prediction
- support 부족 fold identity
- reconstructed run ID 분리
- submission lineage

Embargo·governance:

- Trainer가 signed manifest 밖의 current validation label을 열 수 없음
- Prediction Writer output에 actual·is_official이 남으면 실패
- Selection process가 restricted evaluation label을 열 수 없음
- 개별 artifact가 sealed여도 batch 미완료면 metric release 실패
- F3 batch release 전 selection이 F3 metric을 읽을 수 없음
- PREDICTIONS_SEALED 전 evaluator 호출 실패
- F2 signed label-access manifest 없이는 F3 training label 승격 실패
- expected prediction slot이 artifact 또는 terminal status로 종결되기 전 batch close 실패
- F1 survivor가 없는 policy는 `NOT_ELIGIBLE`이고 `UNAVAILABLE`이 아님
- Stage 4 decision hash가 없으면 full refit·leaderboard probe 실행 실패
- Leaderboard evidence로 Stage 4 decision이나 next-parent selection 변경 실패

Hash·immutability:

- Parquet compression이 달라도 content hash 동일
- file hash 차이는 허용
- full-refit policy parity
- decision 뒤 artifact 변경 시 root manifest 실패
- attempt contract 변경 시 새 run 요구
- sample submission row/value parity

Regression:

- V9.3 immutable benchmark score
- 기존 scorer와 신규 scorer parity
- historical gate replay
- sealed artifact만 dashboard에 표시

## 29. Cycle 산출물

- cycle contract
- gate calibration 참조
- label access manifest
- evaluation batch manifests
- hypothesis configs
- execution·attempt records
- sealed OOF prediction
- authorized inference context
- fold·protocol·target metrics
- diversity·volume·migration diagnostics
- candidate policy manifests
- integrity·replay reports
- gate matrix와 decision
- next-cycle parent manifest
- full-refit lineage
- submission candidate manifest
- Markdown summary

Cycle close 뒤 산출물을 수정하지 않는다. 변경이 필요하면 새 cycle 또는 새
lineage를 만든다.

## 30. 성공 조건

이 설계의 성공은 특정 architecture 하나의 점수로 정의하지 않는다.

1. Tier 1 세 가설이 팀원 artifact 없이 공통 OOF에서 실행된다.
2. F2/F3 label embargo와 batch seal이 기술적으로 강제된다.
3. Cycle-approved, bounded upside, orthogonal diversity가 기계식 gate로
   분리된다.
4. Policy 단위 lineage가 nested·dual·seed·diagnostic artifact를 완전하게 묶는다.
5. Full refit과 submission이 승인된 OOF policy를 exact하게 따른다.
6. V9.3 대비 실제 제출점수를 높이는 후보를 최대 세 개의 서로 다른 가설로
   leaderboard에 전달한다.
7. OOF promotion과 next-parent selection이 leaderboard probe 전에 기계적으로
   봉인된다.
