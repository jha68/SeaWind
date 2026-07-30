# Tier 1 GEFS Phase Reconstruction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 팀원 prediction이나 model artifact 없이 frozen cycle parent와 검증된 현재 GEFS 입력만 사용해 target별 timing phase specialist를 만들고, F1 discovery에서 policy를 동결한 뒤 F2·F3 nested confirmation과 Canonical·Recent stability audit용 sealed prediction을 생성한다.

**Architecture:** 시간별 parent CF와 target-local GEFS 10m wind-speed profile을 `01:00…다음 날 00:00`의 24행 운영일로 묶고 43개 day feature를 만든다. Strictly-prior day에서 shift action label과 multinomial logistic regression을 학습하고, 다섯 shifted parent profile의 확률가중 평균을 원본과 50:50으로 섞는다. Label 부족, class 부족, profile 불완전은 exact identity이며 evaluation fold를 제거하지 않는다.

**Tech Stack:** Python 3.10+, NumPy, pandas, scikit-learn LogisticRegression, PyArrow, pytest, `seawind_portfolio`

## Global Constraints

1. Cycle 0 foundation과 gate calibration이 완료돼야 한다.
2. Team Exp117 OOF, classifier, feature bundle, submission을 읽지 않는다.
3. 이 lineage는 `EXP117_INSPIRED_GEFS_PHASE_RECONSTRUCTION`,
   `NEW_EXPERIMENTAL_LINEAGE`다.
4. 첫 lineage는 target별 독립 classifier다.
5. Action은 `(-2, -1, 0, +1, +2)` hour/row로 고정한다.
6. Classifier는 multinomial logistic regression, L2, `C=0.25`, `lbfgs`다.
7. Phase weight는 `0.5`다. F1 결과를 보고 바꾸지 않는다.
8. Non-zero shift가 identity보다 `action_minimum_gain` 이상 좋아야 action label로 인정한다. 값은 sealed gate calibration에서 읽고, historical 기본값 `0.0025`를 신규 결과에 맞춰 바꾸지 않는다.
9. Shift score가 `action_label_tie_tolerance` 안에서 동률이면 identity를 고른다.
10. Action label의 day score는 최소 official row/day 조건을 만족할 때만 계산한다. 최소값은 calibration artifact에서 읽는다.
11. Standardization과 classifier fit은 validation day보다 strictly-prior인 day만 사용한다.
12. Prior source day 60일 미만, action class 2개 미만, incomplete profile이면 exact identity다.
13. 운영일은 Cycle 0 official-key parity를 통과해 봉인된
    `KST_0100_TO_NEXT_0000_V1`을 사용한다. Phase plan 자체가 경계를 가정해
    재정의하지 않는다.
14. Parent와 GEFS profile 모두 24행이고 finite여야 한다.
15. Shift는 하루 경계를 넘지 않는다. Shift로 비는 edge row는 해당 row의 원래 anchor 값을 사용한다.
16. F1에서 target policy를 선택하고 F2/F3에는 선택된 target scope만 전달한다.
17. F2/F3 result를 보고 target을 추가·제거하지 않는다.
18. F3 metric은 F3 evaluation batch release 전까지 이 runner에 노출되지 않는다.
19. Canonical·Recent는 F3 이전에 봉인된 동일 policy만 평가하며 독립 holdout으로 해석하지 않는다.
20. Combination용 `phase_weight q` sidecar는 original cycle-parent profile과 GEFS profile에서 생성한 값으로 고정한다.
21. Prediction artifact에는 label을 저장하지 않는다.
22. Final prediction은 authorized capacity로 clip한다.
23. Stage 1 score screen은 target별 F1의 첫 30 complete operational days만
    사용한다. 나머지 F1 day는 discovery로 보존하고 F2·F3·Canonical·Recent
    label을 screen reject에 사용하지 않는다.
24. Positive shift는 profile delay, negative shift는 profile advance다. Action
    label, q column, diagnostics가 같은 부호 계약을 사용한다.
25. GEFS source가 없으면 이 hypothesis는 `UNAVAILABLE`다. Raw/deterministic
    GFS를 같은 lineage나 semantic ID로 대체하지 않는다.
26. GFS phase가 필요하면 `GFS_PHASE_RECONSTRUCTION` 별도 shadow hypothesis로
    다음 cycle backlog에 등록하고 별도 hypothesis ID, feature schema hash,
    source manifest, gate ID, F1 selection을 사용한다.
27. Evaluator가 생성한 strictly-prior action label은 signed stage
    training-label manifest로만 Phase Model Trainer에 전달한다. 현재 validation
    actual과 `is_official`은 Phase Prediction Writer에 전달하지 않는다.
28. Phase classifier는 deterministic single-policy 계약이며 Candidate Policy의
    `seed_aggregation_contract=NONE`이다. Seed aggregate artifact를 요구하지
    않는다.

---

## Runtime Artifacts

```text
reports/portfolio/cycle_001/phase/
  contracts/
  features/
  models/
  predictions/unsealed/
  diagnostics/
  policy_manifests/
```

Generated artifacts are registered in the common Cycle, Run, Attempt, Prediction,
Evaluation Batch, Evaluation, Candidate Policy registries.

---

### Task 1: Phase contract와 운영일 schema 동결

**Files:**

- Create: `src/seawind_portfolio/phase_contract.py`
- Create: `configs/portfolio_t1_phase_v1.json`
- Test: `tests/test_portfolio_phase_contract.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class PhaseConfig:
    shifts: tuple[int, ...]
    phase_weight: float
    logistic_c: float
    solver: str
    prior_source_days: int
    gefs_columns: Mapping[str, str]
    edge_policy: str

def load_phase_config(path: Path, gate_calibration: Path) -> PhaseConfig: ...
```

- [ ] **Step 1: team artifact denylist test 작성**

```python
def test_phase_contract_has_no_team_artifact_dependency(config):
    serialized = json.dumps(config.raw, ensure_ascii=False).lower()
    forbidden_inputs = (
        "exp117_oof", "exp117_model", "team_prediction",
        "compact_day_bundle", "external_submission",
    )
    assert all(token not in serialized for token in forbidden_inputs)
```

Lineage 이름의 `EXP117_INSPIRED` 표시는 허용하지만 Exp117 artifact path/hash를
필수 input으로 선언하는 것은 금지한다.

- [ ] **Step 2: frozen hyperparameter test 작성**

```python
def test_phase_v1_is_frozen(config):
    assert config.shifts == (-2, -1, 0, 1, 2)
    assert config.phase_weight == 0.5
    assert config.logistic_c == 0.25
    assert config.solver == "lbfgs"
    assert config.prior_source_days == 60
    assert config.edge_policy == "ANCHOR_IDENTITY_FILL"


def test_shift_sign_contract(config):
    assert config.positive_shift_semantics == "PROFILE_DELAY"
    assert config.negative_shift_semantics == "PROFILE_ADVANCE"
```

- [ ] **Step 3: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_phase_contract.py -q
```

Expected: import fails.

- [ ] **Step 4: config 작성**

Target별 GEFS mean 10m wind speed semantic ID를 고정한다.

```json
{
  "kpx_group_1": "gefs_geavg_wind_speed_10_g1",
  "kpx_group_2": "gefs_geavg_wind_speed_10_g2",
  "kpx_group_3": "gefs_geavg_wind_speed_10_g3"
}
```

세 target의 GEFS column과 issue/cutoff provenance를 source manifest로
검증한다. 하나라도 없거나 cutoff를 증명할 수 없으면
`EXP117_INSPIRED_GEFS_PHASE_RECONSTRUCTION`을 `UNAVAILABLE`로 종결한다.
Raw GFS `10u`,`10v` fallback은 이 config와 loader에서 명시적으로 금지한다.

- [ ] **Step 5: strict config loader 구현**

Gate calibration hash, fold schema, parent policy hash가 일치하지 않거나 Cycle
0의 `operational_day_contract_audit.json`이 exact parity PASS가 아니면 contract
freeze를 거부한다. Operational-day schema는 audit가 봉인한 exact version만
읽는다.

- [ ] **Step 6: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_phase_contract.py -q
```

Expected: all tests pass.

- [ ] **Step 7: 커밋**

```bash
git add src/seawind_portfolio/phase_contract.py \
  configs/portfolio_t1_phase_v1.json \
  tests/test_portfolio_phase_contract.py
git commit -m "feat: freeze phase specialist contract"
```

---

### Task 2: 24시간 profile과 43개 day feature 구현

**Files:**

- Create: `src/seawind_portfolio/phase_features.py`
- Create: `prepare_portfolio_phase_features.py`
- Test: `tests/test_portfolio_phase_features.py`

**Interfaces:**

```python
def operational_date(timestamp: pd.Series) -> pd.Series: ...
def build_complete_profiles(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]: ...
def summarize_parent_profile(values: np.ndarray) -> np.ndarray: ...
def summarize_gefs_profile(values: np.ndarray) -> np.ndarray: ...
def build_phase_day_features(profiles: pd.DataFrame) -> pd.DataFrame: ...
```

- [ ] **Step 1: KST operational day test 작성**

```python
def test_operational_day_is_01_to_next_00():
    rows = hourly_rows("2024-01-01 01:00", periods=24, tz="Asia/Seoul")
    profile = build_complete_profiles(rows)
    assert profile.timestamps[0].hour == 1
    assert profile.timestamps[-1].hour == 0
    assert profile.operational_date == date(2024, 1, 1)
```

이 테스트는 local profile assembly 회귀다. 운영일 정의 자체의 official
submission-key parity는 Cycle 0
`tests/test_portfolio_operational_days.py`와
`operational_day_contract_audit.json`을 source of truth로 사용한다.

- [ ] **Step 2: incomplete/duplicate profile test 작성**

한 timestamp 누락, 중복, parent NaN, GEFS Inf 각각 identity reason을
`INCOMPLETE_PROFILE`, `DUPLICATE_TIMESTAMP`, `NONFINITE_PARENT`,
`NONFINITE_GEFS`로 기록하는지 검사한다.

- [ ] **Step 3: feature dimension·normalization test 작성**

Parent 19개, GEFS 17개, lag correlation 5개, day-of-year 2개 총 43개인지
검사한다. Lag correlation은 각 profile을 day-level z-normalize한 뒤 lag
`-2…+2`만 사용하고 flat profile은 correlation 0을 반환해야 한다. Flat 여부는
diagnostics sidecar에 기록한다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_phase_features.py -q
```

Expected: import fails.

- [ ] **Step 5: profile assembler 구현**

Parent kWh를 authorized capacity로 나눠 CF로 바꾸고 GEFS wind speed와 exact key
join한다. 24행이 아닌 day는 feature를 만들지 않지만 identity prediction용 row
key는 보존한다.

- [ ] **Step 6: day summary 구현**

Parent 19:

```text
mean,std,min,max,median,q25,q75,range,total_variation,
max_up_ramp,max_down_ramp,argmax_up/23,argmax_down/23,
fft1_amp,fft1_phase,fft2_amp,fft2_phase,fft3_amp,fft3_phase
```

GEFS 17:

```text
mean,std,min,max,median,q25,q75,range,total_variation,
max_up_ramp,max_down_ramp,argmax_up/23,argmax_down/23,
fft1_amp,fft1_phase,fft2_amp,fft2_phase
```

Parent–GEFS lag correlation 5개를 classifier input에 포함한다. Flat-profile
flag와 원본 profile 표준편차는 diagnostics sidecar에만 저장한다.

- [ ] **Step 7: preparation CLI 구현**

Run:

```bash
uv run --extra portfolio python prepare_portfolio_phase_features.py \
  --cycle-root reports/portfolio/cycle_001 \
  --data-root /config/workspace/SeaWind/open \
  --config configs/portfolio_t1_phase_v1.json
```

Expected: label 없는 day features, completeness diagnostics, feature schema hash,
GEFS source/cutoff manifest 생성.

- [ ] **Step 8: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_phase_features.py -q
```

Expected: all tests pass.

- [ ] **Step 9: 커밋**

```bash
git add src/seawind_portfolio/phase_features.py \
  prepare_portfolio_phase_features.py \
  tests/test_portfolio_phase_features.py
git commit -m "feat: build GEFS phase day features"
```

---

### Task 3: Shift action label과 leakage-safe classifier 구현

**Files:**

- Create: `src/seawind_portfolio/phase_model.py`
- Create: `train_portfolio_phase.py`
- Test: `tests/test_portfolio_phase_model.py`

**Interfaces:**

```python
def shift_profile(anchor: np.ndarray, shift: int) -> np.ndarray: ...
def choose_action_label(day: EvaluationDay, config: PhaseConfig) -> int: ...
def fit_phase_classifier(history: pd.DataFrame, config: PhaseConfig) -> PhaseFit: ...
def predict_shift_probabilities(model: PhaseFit, features: pd.DataFrame) -> np.ndarray: ...
```

- [ ] **Step 1: shift boundary test 작성**

```python
def test_shift_never_crosses_operational_day():
    anchor = np.arange(24, dtype=float)
    shifted = shift_profile(anchor, 2)
    assert np.array_equal(shifted[:2], anchor[:2])
    assert np.array_equal(shifted[2:], anchor[:-2])


def test_positive_shift_delays_profile():
    anchor = np.arange(24, dtype=float)
    delayed = shift_profile(anchor, 2)
    advanced = shift_profile(anchor, -2)
    assert np.array_equal(delayed[2:], anchor[:-2])
    assert np.array_equal(advanced[:-2], anchor[2:])
```

- [ ] **Step 2: action label tolerance test 작성**

Identity와 best nonzero action 차이가 minimum gain 미만이거나 tie tolerance
안이면 `0`을 고르는지 검사한다. 최소 official row/day 미달도 label
`NOT_ELIGIBLE_DAY`로 분리한다.

- [ ] **Step 3: strictly-prior standardization test 작성**

현재 validation day feature를 standardization mean/std 또는 classifier fit에
사용하면 실패해야 한다.

- [ ] **Step 4: fallback test 작성**

Prior day 59개, class 1개, empty F1 prior history 각각 exact identity model을
반환하고 fold를 제거하지 않는지 검사한다.

- [ ] **Step 5: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_phase_model.py -q
```

Expected: import fails.

- [ ] **Step 6: action label 생성 구현**

Evaluator role에서만 actual/is_official을 사용해 다섯 shifted profile을 공식
day score로 계산한다. 생성된 label artifact는 training-label authorized
영역으로 이동하며 `label_access_manifest_hash`와 training cutoff를 가진다.

- [ ] **Step 7: classifier 구현**

Feature standardization은 strictly-prior eligible day만 사용한다.
`LogisticRegression(C=0.25, penalty="l2", solver="lbfgs")`를 fit하고 model
classes를 fixed action order에 맞춰 5-column probability로 확장한다.
관측되지 않은 class probability는 0이다.

- [ ] **Step 8: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_phase_model.py -q
```

Expected: all tests pass.

- [ ] **Step 9: 커밋**

```bash
git add src/seawind_portfolio/phase_model.py train_portfolio_phase.py \
  tests/test_portfolio_phase_model.py
git commit -m "feat: train leakage-safe phase classifier"
```

---

### Task 4: Phase reconstruction prediction과 F1 discovery 구현

**Files:**

- Create: `src/seawind_portfolio/phase_prediction.py`
- Create: `run_portfolio_phase.py`
- Test: `tests/test_portfolio_phase_prediction.py`

**Interfaces:**

```python
def phase_mix(anchor: np.ndarray, q: np.ndarray, shifts: Sequence[int]) -> np.ndarray: ...
def reconstruct_phase(anchor: np.ndarray, q: np.ndarray, weight: float) -> np.ndarray: ...
def run_phase_partition(request: PhaseRunRequest) -> PredictionArtifactRecord: ...
```

- [ ] **Step 1: weighted mixture test 작성**

```python
def test_phase_prediction_formula():
    q = np.array([0.0, 0.0, 0.5, 0.5, 0.0])
    mix = phase_mix(ANCHOR, q, (-2, -1, 0, 1, 2))
    expected = 0.5 * ANCHOR + 0.5 * shift_profile(ANCHOR, 1)
    assert np.allclose(mix, expected)
    assert np.allclose(
        reconstruct_phase(ANCHOR, q, 0.5),
        0.5 * ANCHOR + 0.5 * expected,
    )
```

- [ ] **Step 2: identity and clipping test 작성**

Fallback day는 anchor와 canonical content hash가 exact하게 같고, valid day는
`preclip → final` clipping formula를 지키는지 검사한다.

- [ ] **Step 3: Stage 1 rejection-only test 작성**

F1_SCREEN의 material regression 또는 충분한 day block에서 bootstrap
improvement probability 부족만 score-based reject하고 tolerance 안의 미세
음수는 F1_DISCOVERY로 넘기는지 검사한다. F2/F3/Canonical/Recent evaluation
record가 screen selector input에 들어가면 실패해야 한다. F1에 complete day가
60개 미만이면 score reject가 비활성화되고 integrity-only인지 검사한다.

- [ ] **Step 4: F1 target selection test 작성**

F1에서 G1/G2/G3 단독 policy를 각각 평가하고 사전 동결된 per-target gate로
적용 여부를 판정한다. Gate를 통과한 target들의 union만
`P3_candidate.target_scope`로 고정한다. 가능한 7개 target subset을 만들거나
사후 비교하는 API는 두지 않는다. 통과 target이 없으면 `NOT_ELIGIBLE`이다.

- [ ] **Step 5: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_phase_prediction.py -q
```

Expected: import fails.

- [ ] **Step 6: prediction builder 구현**

Output core와 phase fields:

```text
anchor_prediction
phase_mix_prediction
phase_weight
preclip_prediction
effective_correction
final_prediction
clipping_delta
```

Sidecar:

```text
q_advance_2h, q_advance_1h, q_identity, q_delay_1h, q_delay_2h
entropy
fallback_reason
source_day_count
action_class_count
shift_sign_contract = POSITIVE_DELAY_NEGATIVE_ADVANCE
```

- [ ] **Step 7: Stage 1 screen 실행**

Run:

```bash
uv run --extra portfolio python run_portfolio_phase.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_phase_v1.json \
  --stage F1_SCREEN \
  --mode rejection-only
```

Expected: target별 F1의 첫 30 complete day만 평가하고 rejection/hold 결과만
저장한다. 나머지 F1 discovery, F2, F3, Canonical, Recent metric은 읽지 않는다.
Screen metric은 discovery·promotion evidence에 들어가지 않는다.

- [ ] **Step 8: F1 run 구현**

Run:

```bash
uv run --extra portfolio python run_portfolio_phase.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_phase_v1.json \
  --stage F1_DISCOVERY \
  --mode discovery
```

Expected: G1/G2/G3 discovery artifacts가 F1 batch에 등록되고 batch seal 후에만
metric이 release된다. Selection 결과는 `P3_candidate`의 target scope와
frozen policy hash로 저장한다.

- [ ] **Step 9: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_phase_prediction.py -q
```

Expected: all tests pass.

- [ ] **Step 10: 커밋**

```bash
git add src/seawind_portfolio/phase_prediction.py run_portfolio_phase.py \
  tests/test_portfolio_phase_prediction.py
git commit -m "feat: generate bounded phase predictions"
```

---

### Task 5: F2·F3 nested prediction과 dual-protocol policy 묶기

**Files:**

- Create: `src/seawind_portfolio/phase_policy.py`
- Test: `tests/test_portfolio_phase_policy.py`

- [ ] **Step 1: F2/F3 chronology test 작성**

F2 model은 F2 이전 day/action label만, F3 model은 signed F2 label-access
manifest가 허용한 F1+F2 day만 사용하는지 검사한다.

- [ ] **Step 2: batch barrier test 작성**

Phase artifact가 먼저 끝나도 F2/F3 batch의 다른 expected prediction slot이
artifact 또는 terminal status로 종결되기 전에 phase metric을 읽을 수 없어야
한다.

- [ ] **Step 3: dual-policy equality test 작성**

Canonical·Recent artifact가 nested policy와 target scope, config, feature schema,
phase weight, action rule hash를 공유하지 않으면 candidate policy seal이
실패해야 한다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_phase_policy.py -q
```

Expected: import fails.

- [ ] **Step 5: F2 prediction 생성**

Run:

```bash
uv run --extra portfolio python run_portfolio_phase.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_phase_v1.json \
  --stage F2 \
  --policy-id P3_candidate
```

F2 batch 전체 release 뒤 사전 갱신 rule을 기계 실행하고 F3 contract를 봉인한다.

- [ ] **Step 6: F3 prediction 생성**

Run:

```bash
uv run --extra portfolio python run_portfolio_phase.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_phase_v1.json \
  --stage F3 \
  --policy-id P3_candidate \
  --label-access-manifest reports/portfolio/cycle_001/training_labels/authorized/f3_label_access_manifest.json
```

- [ ] **Step 7: Canonical·Recent stability prediction 생성**

Nested policy를 변경하지 않고 두 protocol의 모든 fold prediction을 생성한다.
Protocol aggregate metric은 F3 batch release 뒤 evaluator가 계산한다.

- [ ] **Step 8: Candidate Policy manifest seal 구현**

Nested artifacts, dual-protocol artifacts, entropy/fallback diagnostics,
identity evidence를 `P3_candidate` 하나에 묶는다.

- [ ] **Step 9: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_phase_policy.py -q
```

Expected: all tests pass.

- [ ] **Step 10: 커밋**

```bash
git add src/seawind_portfolio/phase_policy.py \
  tests/test_portfolio_phase_policy.py
git commit -m "feat: seal nested phase policy"
```

---

### Task 6: Phase audit와 conditional full refit

**Files:**

- Create: `audit_portfolio_phase.py`
- Create: `refit_portfolio_phase.py`
- Test: `tests/test_audit_portfolio_phase.py`
- Test: `tests/test_refit_portfolio_phase.py`

- [ ] **Step 1: audit test 작성**

Chronology, feature count, action distribution, entropy, fallback, target identity,
preclip/final reconciliation, volume, FiCR migration parity를 독립 재계산한다.

- [ ] **Step 2: frozen-q composition test 작성**

Combination이 사용할 `q`는 original parent profile에서 계산되고,
amplitude-corrected profile에는 q를 재계산하지 않는지 검사한다.

- [ ] **Step 3: refit authorization test 작성**

Stage 4 decision outcome이 `CYCLE_APPROVED`, `BOUNDED_UPSIDE`, 또는
`ORTHOGONAL_DIVERSITY`이고 submission role이 부여된 policy만 full refit할 수
있어야 한다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_audit_portfolio_phase.py \
  tests/test_refit_portfolio_phase.py -q
```

Expected: imports fail.

- [ ] **Step 5: independent audit 구현**

Auditor는 training module의 score, shift, reconciliation 함수를 import하지
않고 sealed prediction과 manifest만 읽어 재계산한다.

- [ ] **Step 6: conditional refit 구현**

전체 historical day로 같은 43-feature classifier를 refit하되 action set, C,
phase weight, target scope, edge policy를 바꾸지 않는다. Test prediction은
authorized test capacity로 clip하고 common test artifact registry에 저장한다.

- [ ] **Step 7: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_audit_portfolio_phase.py \
  tests/test_refit_portfolio_phase.py -q
```

Expected: all tests pass.

- [ ] **Step 8: 전체 phase 검증**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_phase_contract.py \
  tests/test_portfolio_phase_features.py \
  tests/test_portfolio_phase_model.py \
  tests/test_portfolio_phase_prediction.py \
  tests/test_portfolio_phase_policy.py \
  tests/test_audit_portfolio_phase.py \
  tests/test_refit_portfolio_phase.py -q
git diff --check
```

- [ ] **Step 9: 커밋**

```bash
git add audit_portfolio_phase.py refit_portfolio_phase.py \
  tests/test_audit_portfolio_phase.py tests/test_refit_portfolio_phase.py
git commit -m "test: audit phase specialist lineage"
```

---

## Phase Exit Contract

1. F1 survivor가 없으면 `P3_candidate`는 `NOT_ELIGIBLE`이며 F2/F3 expected
   artifact에 넣지 않는다.
2. F2/F3 support 부족은 identity prediction이며 fold는 평가에 남긴다.
3. Technical schema/optimizer/file failure는 identity로 대체하지 않고
   `TECHNICAL_FAILED`다.
4. F3와 dual audit 전에는 `Cycle-approved` 명칭을 사용하지 않는다.
5. Stage 4 machine gate 통과 뒤에만 P3 Cycle-approved policy가 된다.
6. Team artifact가 없어도 feature preparation부터 candidate policy seal까지
   완주할 수 있어야 한다.
