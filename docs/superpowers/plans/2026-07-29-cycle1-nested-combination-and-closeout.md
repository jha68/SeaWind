# Cycle 1 Nested Combination and Closeout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** F1에서 동결된 G1 graft, G3 adapter, phase candidate를 하나의 사전 정의된 P4 policy로 조합하고, F2·F3 nested confirmation과 dual-protocol audit 뒤 Stage 4 machine decision을 완료한 다음 승인된 policy만 full refit·제출·cycle close까지 연결한다.

**Architecture:** F1 axis evidence로 `P1_candidate`, `P2_candidate`, `P3_candidate`의 진입 여부를 결정하고, guard를 통과한 axis 중 둘 이상을 고정 순서 `G1 amplitude → G3 amplitude → frozen phase q`로 모두 포함한 단 하나의 `P4_candidate`를 봉인한다. F2는 F1 policy, F3는 같은 subset/order를 유지한 F1+F2 update를 사용한다. F2/F3 batch에는 parent, eligible individual, eligible P4만 한 번씩 생성하고 best-single은 기존 individual policy ID를 참조한다. Stage 4가 promotion, submission role, next parent를 봉인한 뒤에만 refit과 leaderboard probe를 허용한다.

**Tech Stack:** Python 3.10+, NumPy, pandas, PyArrow, pytest, `seawind_portfolio`

## Global Constraints

1. Foundation, phase, G3, G1 plan의 F1 contract freeze가 선행돼야 한다.
2. Nested construction 단계에서는 `Cycle-approved`라는 명칭을 사용하지 않는다.
3. `P0_control`은 frozen cycle parent다.
4. `P1_candidate`, `P2_candidate`, `P3_candidate`는 F1에서 동결된 axis policy다.
5. F1 survivor가 없는 axis는 `NOT_ELIGIBLE`이며 failure/unavailable과 구분한다.
6. P4 module subset은 F1에서 한 번만 정한다.
7. P4는 F1 gate를 통과한 eligible axis를 모두 포함한다. Eligible axis가 둘
   미만이면 P4는 `NOT_ELIGIBLE`다.
8. F2/F3 뒤 G1+G3, G1+phase, G3+phase, all-axis subset을 비교하지 않는다.
9. P4 module order는 `G1 amplitude → G3 amplitude → phase`다.
10. Phase q는 original frozen parent profile과 GEFS profile에서 계산한다.
11. Shift 대상 profile은 G1/G3 amplitude correction이 적용된 profile이다.
12. P4 F2는 F1-selected axis policy를 사용한다.
13. P4 F3는 같은 subset/order로 F1+F2 predeclared update를 사용한다.
14. F3 결과 뒤 component, weight, cap, target scope, module order, subset,
    router level, seed를 바꾸지 않는다.
15. `f2_best_single_reference_policy_id`는 F1 result로 선택하고 F2 전에
    봉인한다.
16. `f3_best_single_reference_policy_id`는 F1+F2 rule로 선택하고 F3 전에
    봉인한다.
17. F3에서 실제로 가장 높았던 single policy는 diagnostic only다.
18. `nested_mean_delta = 0.5×F2_delta + 0.5×F3_delta`다. Row pooling을 금지한다.
19. Canonical·Recent는 stability guard이며 독립 confirmation count로 세지 않는다.
20. Stage 4에서 promotion, submission roles, next parent를 모두 machine decision
    artifact로 봉인한다.
21. Stage 5 full refit은 Stage 4 승인 policy만 실행한다.
22. Stage 6 leaderboard result로 Stage 4 decision 또는 next parent를 바꾸지 않는다.
23. Stage 7은 이미 봉인된 promotion을 적용하고 champion registry만 갱신한다.
24. Public score 기반 cap, weight, coefficient, protocol weighting grid를 금지한다.
25. Submission A/B/C는 다른 역할·가설이어야 한다.
26. 같은 lineage의 미세 weight 차이를 여러 submission으로 만들지 않는다.
27. Foundation의 `decisions.py`, `refit.py`, `submissions.py`는 순수
    계산·parity validator로만 재사용한다. Registry write와 orchestration은 이
    계획의 CLI만 담당한다.
28. Stage 4 decision, full refit, submission build의 실행 CLI는 각각
    `build_portfolio_stage4_decision.py`,
    `full_refit_portfolio_cycle.py`, `build_portfolio_submissions.py` 하나다.
    `decide_portfolio_cycle.py`나 동등한 두 번째 decision CLI를 만들지 않는다.

---

## Candidate Naming

```text
Before Stage 4
  P0_control
  P1_candidate = G1
  P2_candidate = G3
  P3_candidate = phase
  P4_candidate = fixed combination
  f2_best_single_reference_policy_id
    = P1_candidate/P2_candidate/P3_candidate 중 하나의 참조
  f3_best_single_reference_policy_id
    = P1_candidate/P2_candidate/P3_candidate 중 하나의 참조

After Stage 4 only
  P1/P2/P3/P4 = policies with CYCLE_APPROVED outcome
```

---

### Task 1: Combination contract와 P4 subset freeze 구현

**Files:**

- Create: `src/seawind_portfolio/combination_contract.py`
- Create: `configs/portfolio_cycle1_combination_v1.json`
- Create: `freeze_portfolio_cycle1_combination.py`
- Test: `tests/test_portfolio_combination_contract.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class CombinationContract:
    subset: tuple[str, ...]
    order: tuple[str, ...]
    phase_probability_source: str
    phase_shift_target: str
    f2_best_single_reference_policy_id: str
    parent_selection_rule_hash: str

def freeze_combination_contract(
    cycle: CycleRecord,
    f1_policies: Sequence[CandidatePolicyRecord],
) -> CombinationContract: ...
```

- [ ] **Step 1: naming/state test 작성**

F1 survivor를 `CYCLE_APPROVED`로 표시하면 실패하고 `CONSTRUCTION_CANDIDATE`만
허용하는지 검사한다.

- [ ] **Step 2: one-subset test 작성**

Eligible axis가 G1/G3/phase 셋이면 subset은 정확히 셋 전체 하나이고, pairwise
subset list를 생성하지 않는지 검사한다.

- [ ] **Step 3: not-eligible test 작성**

Eligible axis가 0~1개면 P4 policy를 `NOT_ELIGIBLE`로 등록하고 expected
prediction slot list에 넣지 않는지 검사한다.

- [ ] **Step 4: best-single F2 freeze test 작성**

F1 primary metric, dual evidence가 아직 없으므로 F1 target/portfolio metric,
worst-target, simplicity, correction size, axis priority를 predeclared rule로
사용해 eligible individual 중 하나의
`f2_best_single_reference_policy_id`를 고정한다. 새 candidate policy나
prediction slot을 만들면 실패한다.

- [ ] **Step 5: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_combination_contract.py -q
```

Expected: import fails.

- [ ] **Step 6: contract loader/freezer 구현**

Subset, order, axis policy hash, phase q source, parent selection sort key,
combination gate ID를 signed contract로 저장한다. F2 batch expected prediction
slots를 contract에서 파생하고 artifact ID는 prediction 생성 뒤 결합한다.

- [ ] **Step 7: F1 combination freeze 실행**

Run:

```bash
uv run --extra portfolio python freeze_portfolio_cycle1_combination.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_cycle1_combination_v1.json
```

Expected: `P4_candidate` 또는 `NOT_ELIGIBLE`,
`f2_best_single_reference_policy_id`, F2 expected slot/policy list가 봉인된다.
Reference 대상 individual을 위한 중복 slot은 만들지 않는다.

- [ ] **Step 8: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_combination_contract.py -q
```

- [ ] **Step 9: 커밋**

```bash
git add src/seawind_portfolio/combination_contract.py \
  configs/portfolio_cycle1_combination_v1.json \
  freeze_portfolio_cycle1_combination.py \
  tests/test_portfolio_combination_contract.py
git commit -m "feat: freeze Cycle 1 combination contract"
```

---

### Task 2: P4 prediction composition 구현

**Files:**

- Create: `src/seawind_portfolio/combination.py`
- Create: `run_portfolio_combination.py`
- Test: `tests/test_portfolio_combination.py`

**Interfaces:**

```python
def compose_amplitude(
    parent: pd.DataFrame,
    g1: pd.DataFrame | None,
    g3: pd.DataFrame | None,
) -> pd.DataFrame: ...

def compose_frozen_phase(
    original_parent: pd.DataFrame,
    amplitude_corrected: pd.DataFrame,
    phase_sidecar: pd.DataFrame,
) -> pd.DataFrame: ...

def build_combination(
    contract: CombinationContract,
    components: Mapping[str, PredictionArtifactRecord],
) -> PredictionArtifactRecord: ...
```

- [ ] **Step 1: additive-axis composition test 작성**

G1 correction은 G1에만, G3 correction은 G3에만 적용되고 G2는 parent exact
identity인지 검사한다.

- [ ] **Step 2: frozen-q ordering test 작성**

```python
def test_phase_q_comes_from_original_parent():
    q = frozen_phase_q(original_parent, gefs)
    amplitude = apply_g1_g3(original_parent, g1, g3)
    combined = phase_reconstruct(amplitude, q)
    assert not calls_phase_model_with(amplitude)
    assert combined.policy.phase_order == "AMPLITUDE_THEN_PHASE_WITH_FROZEN_Q"
```

- [ ] **Step 3: missing component fail test 작성**

Contract subset에 있는 axis가 technical failure면 subset을 축소하거나 다른
component로 대체하지 않고 P4를 `TECHNICAL_FAILED`로 종료하는지 검사한다.

- [ ] **Step 4: lineage test 작성**

P4의 component artifact refs, order, phase q artifact, preclip/final content
hash가 개별 policy와 별도 lineage를 이루는지 검사한다.

- [ ] **Step 5: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_combination.py -q
```

Expected: import fails.

- [ ] **Step 6: composer 구현**

Component prediction에서 `effective_correction`을 parent key에 exact join한다.
Amplitude 합성 뒤 intermediate clip을 하지 않고 phase reconstruction 후
authorized capacity로 final clip한다. Component별 contribution은 diagnostics
sidecar에 저장한다.

- [ ] **Step 7: F2 P4 prediction 실행**

```bash
uv run --extra portfolio python run_portfolio_combination.py \
  --cycle-root reports/portfolio/cycle_001 \
  --stage F2 \
  --policy-id P4_candidate
```

Expected: F2 P4 artifact가 F2 batch에 등록되고 batch 전체가 끝날 때까지 metric은
공개되지 않는다.

- [ ] **Step 8: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_combination.py -q
```

- [ ] **Step 9: 커밋**

```bash
git add src/seawind_portfolio/combination.py \
  run_portfolio_combination.py \
  tests/test_portfolio_combination.py
git commit -m "feat: compose nested Cycle 1 policy"
```

---

### Task 3: F2 batch release와 pre-F3 policy freeze 구현

**Files:**

- Create: `src/seawind_portfolio/nested_selection.py`
- Create: `freeze_portfolio_f3_contract.py`
- Test: `tests/test_portfolio_nested_selection.py`

**Interfaces:**

```python
def update_axis_policy_from_f1_f2(
    frozen_f1: CandidatePolicyRecord,
    f2_evidence: EvaluationRecord,
    rule: FrozenUpdateRule,
) -> CandidatePolicyRecord: ...

def freeze_best_single_f3_reference(
    candidates: Sequence[CandidatePolicyRecord],
    evidence: F1F2Evidence,
) -> str: ...

def freeze_f3_contract(...) -> F3Contract: ...
```

- [ ] **Step 1: release order test 작성**

F2 batch seal→metric release→F1+F2 update→F3 freeze→label-access manifest 순서가
아니면 실패해야 한다.

- [ ] **Step 2: subset invariance test 작성**

F1+F2 update가 P4 subset/order를 변경하거나 new component를 추가하지 못하게
한다.

- [ ] **Step 3: F3 best-single reference no-oracle test 작성**

`f3_best_single_reference_policy_id`는 F1+F2 evidence만 사용해 eligible
individual ID 중 하나를 가리킨다. 새 policy/artifact/slot을 만들거나 F3 metric
또는 F3 label artifact를 열지 못해야 한다.

- [ ] **Step 4: label access test 작성**

Signed F3 contract hash와 cycle hash를 가진 manifest만 F2 labels를 F3 training에
허용해야 한다.

- [ ] **Step 5: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_nested_selection.py -q
```

Expected: import fails.

- [ ] **Step 6: pre-F3 freezer 구현**

Axis별 predeclared update는 새 history로 같은 학습 절차를 refit하는 것만
허용한다. Weight/cap/target scope/subset/order는 바꾸지 않는다.

- [ ] **Step 7: F3 contract freeze 실행**

```bash
uv run --extra portfolio python freeze_portfolio_f3_contract.py \
  --cycle-root reports/portfolio/cycle_001 \
  --f2-batch-id cycle001_F2 \
  --combination-policy-id P4_candidate
```

Expected: `f3_best_single_reference_policy_id`, F3 expected prediction
slot/not-eligible policy list, signed label-access manifest, pre-F3 selection rule
hash 생성. Reference 대상 individual을 위한 중복 slot은 없다.

- [ ] **Step 8: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_nested_selection.py -q
```

- [ ] **Step 9: 커밋**

```bash
git add src/seawind_portfolio/nested_selection.py \
  freeze_portfolio_f3_contract.py \
  tests/test_portfolio_nested_selection.py
git commit -m "feat: freeze pre-F3 portfolio selection"
```

---

### Task 4: Complete F3 batch와 dual-protocol evaluation 구현

**Files:**

- Create: `run_portfolio_f3_batch.py`
- Test: `tests/test_portfolio_f3_batch.py`
- Test: `tests/test_portfolio_dual_stability.py`

- [ ] **Step 1: required F3 policy test 작성**

F3 batch의 실제 prediction slot은 `P0_control`, eligible `P1_candidate`,
`P2_candidate`, `P3_candidate`, `P4_candidate` if eligible만 각각 정확히
한 번 들어간다. Best-single reference가 기존 eligible individual policy ID를
가리키고 별도 slot/artifact를 만들지 않으며 not-eligible axis는 별도 list에만
있는지 검사한다.

- [ ] **Step 2: no-partial-release test 작성**

P1 metric이 준비돼도 P2/P3/P4/P0 중 expected prediction slot 하나가 종결되지
않으면 어떤 F3 metric도 release되지 않아야 한다.

- [ ] **Step 3: unavailable closure test 작성**

Unavailable/technical-failed policy는 reason과 terminal status를 확정한 뒤에만
batch close를 허용한다.

- [ ] **Step 4: dual stability test 작성**

```python
def test_dual_is_not_counted_as_independent_holdout(evidence):
    assert evidence.independent_confirmation_count == 2  # F2, F3 only
    assert evidence.dual_selection_delta == pytest.approx(
        0.5 * evidence.canonical_delta + 0.5 * evidence.recent_delta
    )
```

- [ ] **Step 5: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_f3_batch.py \
  tests/test_portfolio_dual_stability.py -q
```

Expected: imports fail.

- [ ] **Step 6: F3 orchestration 구현**

Individual runner와 combination runner를 contract로 호출하되 metric은 evaluator
batch release 한 번으로만 공개한다.

- [ ] **Step 7: F3 batch 실행**

```bash
uv run --extra portfolio python run_portfolio_f3_batch.py \
  --cycle-root reports/portfolio/cycle_001 \
  --f3-contract reports/portfolio/cycle_001/contracts/f3_contract.json
```

- [ ] **Step 8: Canonical·Recent evaluation 실행**

F3 전에 봉인된 policy manifests만 사용한다. Metric은 protocol aggregate와
target/month/cohort diagnostics로 저장한다.

- [ ] **Step 9: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_f3_batch.py \
  tests/test_portfolio_dual_stability.py -q
```

- [ ] **Step 10: 커밋**

```bash
git add run_portfolio_f3_batch.py \
  tests/test_portfolio_f3_batch.py \
  tests/test_portfolio_dual_stability.py
git commit -m "feat: release complete F3 portfolio batch"
```

---

### Task 5: Stage 4 machine decision과 submission portfolio seal 구현

**Files:**

- Reuse: `src/seawind_portfolio/decisions.py`
- Create: `build_portfolio_stage4_decision.py`
- Test: `tests/test_portfolio_stage4_decision.py`

**Interfaces:**

```python
def calculate_nested_evidence(
    f2: EvaluationRecord,
    f3: EvaluationRecord,
) -> NestedEvidence: ...

def calculate_nested_combination_gain(
    p4_f2: EvaluationRecord,
    p4_f3: EvaluationRecord,
    f2_reference: EvaluationRecord,
    f3_reference: EvaluationRecord,
) -> NestedCombinationEvidence: ...

def decide_candidate_policy(
    policy: CandidatePolicyRecord,
    gates: GateCalibration,
) -> PolicyDecision: ...

def assign_submission_roles(
    decisions: Sequence[PolicyDecision],
) -> SubmissionPortfolio: ...

def choose_next_parent(
    decisions: Sequence[PolicyDecision],
    rule: ParentSelectionRule,
) -> str: ...
```

- [ ] **Step 1: nested mean test 작성**

F2/F3 score delta 평균을 사용하고 pooled row score를 사용하지 않는지 검사한다.

- [ ] **Step 2: combination baseline test 작성**

P4 gate가 다음 stage별 frozen reference 수식을 사용하고 observed F3
best-single이나 F3 reference 하나를 양 stage에 재사용하지 않는지 검사한다.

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

- [ ] **Step 3: bounded-upside test 작성**

Integrity/direction/cohort gate는 모두 통과, scalar performance gate 하나만
margin 안에서 실패한 policy만 Bounded Upside가 되는지 검사한다.

- [ ] **Step 4: role assignment test 작성**

```text
Submission A — Cycle-approved
Submission B — Bounded upside
Submission C — Orthogonal diversity
```

각 role은 최대 하나이고 같은 hypothesis/lineage의 micro-weight variant가
두 role을 차지하지 못하게 한다.

- [ ] **Step 5: parent rule test 작성**

1. P4 promotion+combination gate pass면 P4
2. 아니면 approved individual 중 frozen sorting rule 최고
3. 없으면 P0

Tie-break는 nested metric, dual delta, worst-target, simplicity, mean absolute
correction, `G3→phase→G1` 순서다.

- [ ] **Step 6: leaderboard independence test 작성**

Leaderboard evidence를 decision input에 넣을 수 없고 Stage 4 decision 뒤
evidence 추가가 decision hash를 바꾸지 않는지 검사한다.

- [ ] **Step 7: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_stage4_decision.py -q
```

Expected: import fails.

- [ ] **Step 8: machine decision orchestration 구현**

Foundation의 side-effect-free gate/outcome/parent-ranking 함수를 호출해 각
policy에 gate matrix와 evidence artifact ID를 만들고
`manual_override=false`로 decision record를 생성한다. Conservative override만
허용하고 integrity/replay failure를 승인할 수 없게 한다. 이 CLI만 Decision
Registry와 submission-role manifest를 쓴다.

- [ ] **Step 9: Stage 4 실행**

```bash
uv run --extra portfolio python build_portfolio_stage4_decision.py \
  --cycle-root reports/portfolio/cycle_001 \
  --gate-calibration reports/portfolio/calibration_v1/gate_calibration.json
```

Expected: candidate decisions, Submission A/B/C role manifest, next-parent result,
decision/root hash 생성. 이 시점에 OOF promotion 판정이 끝난다.

- [ ] **Step 10: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_stage4_decision.py -q
```

- [ ] **Step 11: 커밋**

```bash
git add build_portfolio_stage4_decision.py \
  tests/test_portfolio_stage4_decision.py
git commit -m "feat: seal Stage 4 portfolio decision"
```

---

### Task 6: Locked full refit와 submission builder 구현

**Files:**

- Reuse: `src/seawind_portfolio/refit.py`
- Reuse: `src/seawind_portfolio/submissions.py`
- Create: `full_refit_portfolio_cycle.py`
- Create: `build_portfolio_submissions.py`
- Test: `tests/test_portfolio_full_refit_cycle.py`
- Test: `tests/test_portfolio_submission_builder.py`

- [ ] **Step 1: Stage 4 authorization test 작성**

Decision hash, source candidate policy ID, submission role 중 하나라도 없으면 refit
또는 submission을 거부하는지 검사한다.

- [ ] **Step 2: policy parity test 작성**

Component, target scope, cap, weight, seed aggregation, preprocessing, feature
schema, phase order가 Stage 3 policy와 exact parity인지 검사한다.

- [ ] **Step 3: coefficient refit boundary test 작성**

전체 history로 model coefficient는 refit할 수 있지만 weight/cap/scope/subset/
feature subset/router level을 다시 선택할 수 없게 한다.

- [ ] **Step 4: submission parity test 작성**

Sample submission row count/order/key, test artifact values, capacity clipping,
CSV values가 exact하게 일치해야 한다.

- [ ] **Step 5: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_full_refit_cycle.py \
  tests/test_portfolio_submission_builder.py -q
```

Expected: imports fail.

- [ ] **Step 6: full refit orchestrator 구현**

Submission role에 배정된 policy만 해당 axis plan의 refit adapter를 호출한다.
Foundation의 refit parity validator를 통과한 adapter output만 등록하고 P4는
component test artifacts를 frozen order로 합성한다. 이 CLI는 새로운 model
selection이나 axis refit 구현을 복제하지 않는다.

- [ ] **Step 7: full refit 실행**

```bash
uv run --extra portfolio python full_refit_portfolio_cycle.py \
  --cycle-root reports/portfolio/cycle_001 \
  --decision reports/portfolio/cycle_001/registries/decisions/cycle001_stage4.json \
  --data-root /config/workspace/SeaWind/open
```

- [ ] **Step 8: submissions 생성**

```bash
uv run --extra portfolio python build_portfolio_submissions.py \
  --cycle-root reports/portfolio/cycle_001 \
  --sample-submission /config/workspace/SeaWind/open/sample_submission.csv
```

Expected: 최대 세 CSV와 각 submission manifest. Role이 비어 있으면 그 CSV는
만들지 않는다. Builder는 Foundation의 submission parity validator를 호출하며
CSV와 manifest를 실제로 쓰는 유일한 governance CLI다.

- [ ] **Step 9: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_full_refit_cycle.py \
  tests/test_portfolio_submission_builder.py -q
```

- [ ] **Step 10: 커밋**

```bash
git add full_refit_portfolio_cycle.py build_portfolio_submissions.py \
  tests/test_portfolio_full_refit_cycle.py \
  tests/test_portfolio_submission_builder.py
git commit -m "feat: refit approved portfolio policies"
```

---

### Task 7: Leaderboard evidence registry와 Cycle close 구현

**Files:**

- Create: `src/seawind_portfolio/leaderboard.py`
- Create: `record_portfolio_leaderboard.py`
- Create: `close_portfolio_cycle.py`
- Test: `tests/test_portfolio_leaderboard.py`
- Test: `tests/test_portfolio_cycle_close.py`

**Interfaces:**

```python
def record_public_score(
    submission: SubmissionManifest,
    evidence: PublicScoreEvidence,
) -> LeaderboardRecord: ...

def close_cycle(
    cycle: CycleRecord,
    stage4: DecisionRecord,
    leaderboard: Sequence[LeaderboardRecord],
) -> CycleCloseRecord: ...
```

- [ ] **Step 1: nullable public field test 작성**

Public Total만 공개되면 1-nMAE/FiCR는 null이고 local value로 채우지 않는지
검사한다.

- [ ] **Step 2: direction classification test 작성**

Expected/actual sign을 네 class로 기계 분류하고 numeric fit 평가는 별도 field로
두는지 검사한다.

- [ ] **Step 3: no-retroactive-promotion test 작성**

Public score가 좋아도 Stage 4 REJECT/HOLD policy를 next parent로 올릴 수 없고,
나빠도 Stage 4 next parent result가 바뀌지 않는지 검사한다.

- [ ] **Step 4: close-only-applies test 작성**

Stage 7은 Stage 4의 next-parent result를 적용하고 새 promotion decision을
계산하지 않는지 검사한다.

- [ ] **Step 5: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_leaderboard.py \
  tests/test_portfolio_cycle_close.py -q
```

Expected: imports fail.

- [ ] **Step 6: leaderboard registry 구현**

`score_source`, `score_verified_at`, `evidence_hash`를 필수로 하고 공개되지 않은
metric은 null로 둔다. Public evidence는 champion와 next-cycle backlog priority
외에 사용하지 않는다.

- [ ] **Step 7: cycle close 구현**

Next parent policy 등록, champion registry update, Tier 2 eligible backlog,
cycle root manifest hash를 생성한다. Eligible Tier 2가 네 개여도 next cycle에는
predeclared priority 상위 세 개만 연다.

Backlog eligibility는 다음을 기계적으로 기록한다.

- G1 small residual adapter: 기본 eligible, G1 primary/G2 conditional shadow;
  살아남은 upstream module state만 입력으로 사용
- GBDT disagreement G3 adapter: Tier 1 G3 adapter가 Cycle-approved이거나 next
  parent에 포함된 경우만
- Phase confidence shrinkage: phase가 Cycle-approved이고 entropy와 기간별 gain
  차이가 확인된 경우만
- G1 seasonal router: static G1 graft가 Cycle-approved인 경우만
- Nonlinear G3는 선형 adapter가 통과하고 비선형 residual 진단이 있을 때만
- Monthly router는 seasonal router가 untouched nested confirmation에서 global
  router보다 개선된 이후 cycle에서만

Phase가 탈락하면 phase entropy/delta를 missing proxy feature로 만들지 않는다.
Monotonic constraint는 방향이 사전 정의된 feature에만 허용한다.

- [ ] **Step 8: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_leaderboard.py \
  tests/test_portfolio_cycle_close.py -q
```

- [ ] **Step 9: 커밋**

```bash
git add src/seawind_portfolio/leaderboard.py \
  record_portfolio_leaderboard.py close_portfolio_cycle.py \
  tests/test_portfolio_leaderboard.py \
  tests/test_portfolio_cycle_close.py
git commit -m "feat: close portfolio cycle after sealed decision"
```

---

### Task 8: 전체 Cycle 1 integration과 결과 보고서

**Files:**

- Create: `tests/test_portfolio_cycle1_integration.py`
- Create: `render_portfolio_cycle_report.py`
- Create: `docs/portfolio_cycle1_report_template_ko.md`

- [ ] **Step 1: end-to-end success scenario 작성**

P1/P2/P3 eligible, P4 passes combination gate, Stage 4 selects P4, A/B/C roles,
full refit, submission parity, leaderboard evidence, cycle close까지 synthetic
artifact로 검증한다.

- [ ] **Step 2: degraded scenarios 작성**

1. P3 not eligible
2. P2 technical failure
3. P4 fails but P2 passes
4. All individual fail
5. Bounded-upside only
6. Leaderboard contradicts OOF

각 경우 batch, decision, next parent, role assignment이 설계대로인지 검사한다.

- [ ] **Step 3: full test suite 실행**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_combination_contract.py \
  tests/test_portfolio_combination.py \
  tests/test_portfolio_nested_selection.py \
  tests/test_portfolio_f3_batch.py \
  tests/test_portfolio_dual_stability.py \
  tests/test_portfolio_stage4_decision.py \
  tests/test_portfolio_full_refit_cycle.py \
  tests/test_portfolio_submission_builder.py \
  tests/test_portfolio_leaderboard.py \
  tests/test_portfolio_cycle_close.py \
  tests/test_portfolio_cycle1_integration.py -q
```

- [ ] **Step 4: 전체 portfolio 회귀 실행**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_*.py -q
uv run --extra portfolio python -m compileall src/seawind_portfolio
git diff --check
```

- [ ] **Step 5: report renderer 구현**

보고서 순서:

1. Immutable benchmark와 reconstructed parent lineage
2. F1 discovery 결과
3. F2/F3 nested evidence
4. Canonical/Recent stability
5. Target/month/cohort/volume
6. FiCR 3×3 transition
7. Diversity/identity/replay
8. Gate matrix
9. Stage 4 outcomes와 Submission A/B/C
10. Next parent와 Tier 2 backlog
11. Leaderboard evidence는 별도 appendix

- [ ] **Step 6: 커밋**

```bash
git add tests/test_portfolio_cycle1_integration.py \
  render_portfolio_cycle_report.py \
  docs/portfolio_cycle1_report_template_ko.md
git commit -m "test: verify Cycle 1 portfolio closeout"
```

---

## Cycle 1 Final Exit Gate

1. 모든 eligible policy의 nested·dual·diagnostic artifact가 Candidate Policy
   manifest에 묶였다.
2. F3 batch 전체가 한 번에 release됐다.
3. P4는 한 subset, 한 order만 사용했다.
4. F2/F3 best-single reference policy ID가 각 stage 전에 봉인됐고 중복
   prediction slot을 만들지 않았다.
5. Stage 4 decision이 leaderboard 전에 생성됐다.
6. Full refit과 submission은 Stage 4 policy parity를 통과했다.
7. Stage 7은 promotion을 재판정하지 않고 next parent를 적용만 했다.
8. Public result는 champion/backlog evidence로만 기록됐다.
9. Team artifact가 없어도 전체 Cycle 1이 실행 가능하다.
