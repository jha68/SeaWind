# Tier 1 G1 Diversity Graft Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 현재 저장소에서 재생성하거나 검증할 수 있는 TabM, Residual TabR, CatBoost, XGBoost, LightGBM G1 prediction을 공통 artifact 계약으로 정규화하고, cycle parent와 10%·20%·30% static graft를 F1에서 탐색한 뒤 survivor 하나만 F2·F3와 dual-protocol에서 확인한다.

**Architecture:** 각 alternative provider는 동일 fold·row·cutoff의 complete label-blind OOF와 test prediction을 생성하거나 `UNAVAILABLE`로 끝난다. F1 evaluator는 standalone score, prediction/residual correlation, correction overlap, paired graft gain을 계산하고 alternative×weight policy 하나를 동결한다. F2/F3 runner는 동결 policy를 그대로 적용하며 G2/G3는 exact identity다. Router는 이 계획에서 구현하지 않는다.

**Tech Stack:** Python 3.10+, NumPy, pandas, SciPy statistics via pandas/scikit-learn, PyArrow, pytest, existing GBDT/TabM/TabR runners, `seawind_portfolio`

## Global Constraints

1. Team TCN, Coordinate Transformer, Residual TabR artifact를 요구하지 않는다.
2. Local prediction이 없으면 현재 code/config/data contract로 재생성한다.
3. Re-generated output은 과거 run ID를 재사용하지 않고
   `RECONSTRUCTED_PREDICTION_PROVIDER` lineage를 갖는다.
4. 정확한 config를 복원할 수 없는 provider는
   `RECONSTRUCTED_APPROXIMATION` 또는 `UNAVAILABLE`로 등록한다.
5. Alternative는 동일 `protocol_id,target,fold_id,forecast_kst_dtm` key, 동일
   cutoff, validation-label-blind OOF, full row coverage를 가져야 한다.
6. Partial merge와 missing row의 parent fill을 금지한다.
7. Frozen cycle parent는 alternative가 아니라 `w=0` identity control이다.
8. Weight grid는 `0.10,0.20,0.30`으로 고정한다.
9. Graft formula는 `(1-w)×parent + w×alternative`이며 authorized capacity로
   final clip한다.
10. F1에서 alternative×weight survivor 최대 하나를 선택한다.
11. F2/F3 결과로 alternative나 weight를 바꾸지 않는다.
12. G2/G3는 exact identity다.
13. Bounded TabM이 parent 내부 TabM correction과 사실상 같으면 orthogonal
    diversity가 아니라 `CORRECTION_STRENGTH_VARIANT`로 분류한다.
14. 낮은 residual correlation만으로 survivor를 고르지 않는다.
15. Standalone, pairwise convex best, 10/20/30% gain, target/month/cohort gain,
    FiCR transition을 함께 보고한다.
16. Residual correlation은 restricted label을 가진 Evaluator만 계산한다.
17. F3 metrics는 full F3 batch release 전까지 selection code에 노출되지 않는다.
18. Router는 static graft가 Cycle-approved인 뒤 Tier 2에서만 연다.
19. External team prediction이 나중에 생기면 기존 lineage를 바꾸지 않고
    `EXTERNAL_PREDICTION_GRAFT` 신규 hypothesis로 추가한다.
20. Stage 1 score screen은 target별 F1의 첫 30 complete operational days만
    사용하고 나머지 F1 day를 discovery로 보존한다. F2·F3·Canonical·Recent
    label은 screen reject에 사용하지 않는다.
21. Provider inventory는 code/config/source availability만 확인하며 F2/F3
    prediction을 미리 생성하지 않는다.
22. F1_SCREEN/F1_DISCOVERY는 등록 provider 전체를 만들지만 F2/F3와 dual
    protocol은 F1 discovery에서 동결된 provider×weight survivor 하나만 만든다.
23. G1 individual confirmation의 comparison baseline은 모든 stage에서 frozen
    cycle parent다. `f2_best_single_reference_policy_id`와
    `f3_best_single_reference_policy_id`는 P4 combination 전용 참조다.
24. Candidate Policy의 `seed_aggregation_contract`는 provider manifest에 이미
    봉인된 aggregate를 사용할 때 `PROVIDER_FROZEN_AGGREGATE`, 별도 seed
    aggregate가 없으면 `NONE`이다. Foundation의 고정 3-seed 계약을 상속하지
    않는다.

---

## Initial Provider Priority

```text
1. bounded TabM G1
2. Residual TabR G1
3. CatBoost G1 component
4. XGBoost G1 component
5. LightGBM G1 component
```

한 provider가 unavailable이어도 다음 provider를 계속 준비한다. F1 contract에
등록되지 않은 provider를 F1 결과 뒤 추가하지 않는다.

---

### Task 1: Prediction provider contract와 inventory 구현

**Files:**

- Create: `src/seawind_portfolio/providers.py`
- Create: `src/seawind_portfolio/graft_contract.py`
- Create: `configs/portfolio_t1_g1_graft_v1.json`
- Create: `inventory_portfolio_g1_providers.py`
- Test: `tests/test_portfolio_graft_contract.py`
- Test: `tests/test_portfolio_providers.py`

**Interfaces:**

```python
class ProviderStatus(str, Enum):
    AVAILABLE_EXACT = "AVAILABLE_EXACT"
    RECONSTRUCTABLE = "RECONSTRUCTABLE"
    RECONSTRUCTED_APPROXIMATION = "RECONSTRUCTED_APPROXIMATION"
    UNAVAILABLE = "UNAVAILABLE"

class PredictionProvider(Protocol):
    def inspect(self, request: ProviderRequest) -> ProviderEvidence: ...
    def produce_oof(self, request: ProviderRequest) -> PredictionArtifactRecord: ...
    def produce_test(self, request: ProviderRequest) -> PredictionArtifactRecord: ...
```

- [ ] **Step 1: provider completeness test 작성**

Duplicate/missing/extra key, current validation label use, mismatched fold schema,
non-finite prediction 중 하나라도 있으면 provider를 comparison에 사용할 수
없는지 검사한다.

- [ ] **Step 2: reconstructed lineage test 작성**

기존 OOF가 없어 재실행하면 new run ID, code/config/environment/feature schema
hash가 기록되고 original run이라고 표시되지 않는지 검사한다.

- [ ] **Step 3: unavailable—not technical failed—test 작성**

필요한 local model code나 exact config가 애초에 없으면 `UNAVAILABLE`,
실행 중 optimizer/OOM/file corruption이면 `TECHNICAL_FAILED`로 구분하는지
검사한다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_graft_contract.py \
  tests/test_portfolio_providers.py -q
```

Expected: imports fail.

- [ ] **Step 5: provider adapters 구현**

다음 existing entry point를 wrapper로 호출한다.

```text
TabM: train_tabm_v2.py, ensemble_tabm_seeds.py, evaluate_tabm_v11_bounded.py
GBDT: train_gbdt_candidates_v4.py 또는 signed existing component artifact
TabR: local code/config가 발견될 때만 adapter 등록
```

Provider wrapper는 training labels를 model training process에만 주고 output
normalizer에는 label 없는 prediction을 전달한다.

- [ ] **Step 6: inventory CLI 구현**

Run:

```bash
uv run --extra portfolio python inventory_portfolio_g1_providers.py \
  --cycle-root reports/portfolio/cycle_001 \
  --data-root /config/workspace/SeaWind/open \
  --local-artifact-root /config/workspace/SeaWind \
  --config configs/portfolio_t1_g1_graft_v1.json
```

Expected: provider별 status, required reconstruction command, source hashes,
OOF/test availability를 `provider_inventory.json`에 기록한다.

- [ ] **Step 7: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_graft_contract.py \
  tests/test_portfolio_providers.py -q
```

Expected: all tests pass.

- [ ] **Step 8: 커밋**

```bash
git add src/seawind_portfolio/providers.py \
  src/seawind_portfolio/graft_contract.py \
  configs/portfolio_t1_g1_graft_v1.json \
  inventory_portfolio_g1_providers.py \
  tests/test_portfolio_graft_contract.py \
  tests/test_portfolio_providers.py
git commit -m "feat: inventory G1 prediction providers"
```

---

### Task 2: F1 screen/discovery provider normalization과 sealing 구현

**Files:**

- Create: `materialize_portfolio_g1_providers.py`
- Create: `src/seawind_portfolio/provider_normalization.py`
- Test: `tests/test_portfolio_provider_normalization.py`

**Interfaces:**

```python
def normalize_provider_oof(
    raw: pd.DataFrame,
    provider: ProviderEvidence,
    expected_keys: pd.DataFrame,
    context: pd.DataFrame,
) -> pd.DataFrame: ...

def materialize_provider(request: ProviderMaterializationRequest) -> PredictionArtifactRecord: ...
```

- [ ] **Step 1: raw schema variants test 작성**

Existing CSV/Parquet의 `prediction`, target-wide columns, per-target artifact를
common long prediction schema로 바꾸되 row/value parity를 보존하는지 검사한다.

- [ ] **Step 2: label stripping test 작성**

Raw OOF가 actual을 포함해도 normalized prediction artifact에 `actual`,
`is_official`, `capacity`가 남지 않아야 한다. Capacity는 authorized context에서
join한다.

- [ ] **Step 3: full-coverage fail-closed test 작성**

```python
def test_missing_provider_row_is_not_parent_filled():
    with pytest.raises(UnavailableForComparison):
        normalize_provider_oof(
            raw=provider_fixture(drop_last=True),
            expected_keys=expected_keys(),
            context=authorized_context(),
        )
```

- [ ] **Step 4: stage-scoped materialization test 작성**

Inventory request는 prediction을 만들 수 없고, F1_SCREEN/F1_DISCOVERY request는 등록
provider 전체를 허용하지만 F2/F3/dual request는 frozen survivor policy ID가
없거나 다른 provider·weight를 요구하면 실패해야 한다.

기존 F2/F3 artifact import는 다음 증거가 모두 있어야 한다.

```text
same fold schema and cutoff
validation-label-blind training
complete key coverage
source config hash and model hash
stage-specific training cutoff
```

하나라도 없으면 import하지 않고 해당 stage에서 재생성한다.

- [ ] **Step 5: failure 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_provider_normalization.py -q
```

Expected: import fails.

- [ ] **Step 6: normalization 구현**

Provider raw output을 `[0, capacity]`로 clip하고 base prediction schema의
`model_raw_prediction`, `preclip_prediction`, `final_prediction`,
`clipping_delta`를 만든다. Raw clipping violations는 integrity diagnostics에
남긴다.

- [ ] **Step 7: F1 screen/discovery provider materialization 실행**

Run:

```bash
uv run --extra portfolio python materialize_portfolio_g1_providers.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_g1_graft_v1.json \
  --inventory reports/portfolio/cycle_001/g1_graft/provider_inventory.json \
  --stage F1
```

Expected: contract에 등록된 provider 전체의 F1_DISCOVERY artifact만 생성하거나
명시적인 status로 종결한다. F1_SCREEN은 별도 invocation으로 같은 stage-scoped
경로를 사용한다. F2/F3와 dual protocol artifact는 생성하지 않는다.

- [ ] **Step 8: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_provider_normalization.py -q
```

Expected: all tests pass.

- [ ] **Step 9: 커밋**

```bash
git add materialize_portfolio_g1_providers.py \
  src/seawind_portfolio/provider_normalization.py \
  tests/test_portfolio_provider_normalization.py
git commit -m "feat: normalize G1 provider predictions"
```

---

### Task 3: Diversity diagnostics와 parent-internal overlap audit 구현

**Files:**

- Create: `src/seawind_portfolio/diversity.py`
- Create: `audit_portfolio_g1_diversity.py`
- Test: `tests/test_portfolio_diversity.py`

**Interfaces:**

```python
def prediction_correlation(parent: pd.DataFrame, alternative: pd.DataFrame) -> Correlation: ...
def residual_correlation(joined_labels: pd.DataFrame) -> Correlation: ...
def correction_overlap(
    alternative_delta: pd.Series,
    parent_internal_delta: pd.Series,
) -> CorrectionOverlap: ...
def classify_diversity(overlap: CorrectionOverlap) -> DiversityClass: ...
```

- [ ] **Step 1: three-part diversity test 작성**

Prediction correlation, official-row residual correlation, paired graft gain을
각각 별도 field로 저장하고 하나가 다른 것을 대체하지 않는지 검사한다.

- [ ] **Step 2: TabM overlap test 작성**

Alternative−parent correction과 parent 내부 TabM correction의 Pearson,
Spearman, sign overlap, magnitude overlap을 계산한다. Frozen overlap threshold
이상이면 `CORRECTION_STRENGTH_VARIANT`, 아니면
`ORTHOGONAL_DIVERSITY_SOURCE`로 분류한다.

- [ ] **Step 3: label access test 작성**

Prediction Writer-side prediction correlation은 계산할 수 있지만 residual
correlation은 Evaluator role이 아니면 실패해야 한다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_diversity.py -q
```

Expected: import fails.

- [ ] **Step 5: diagnostics 구현**

Target, fold, month, official mask, FiCR boundary cohort별로 diagnostics를 만든다.
Small cohort는 hard-gate eligible flag를 함께 기록한다.

- [ ] **Step 6: audit CLI 구현**

F1 batch가 release된 뒤 실행하고 결과는 candidate policy diagnostics artifact로
등록한다.

- [ ] **Step 7: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_diversity.py -q
```

Expected: all tests pass.

- [ ] **Step 8: 커밋**

```bash
git add src/seawind_portfolio/diversity.py \
  audit_portfolio_g1_diversity.py \
  tests/test_portfolio_diversity.py
git commit -m "feat: audit G1 prediction diversity"
```

---

### Task 4: Static graft prediction과 F1 survivor selection 구현

**Files:**

- Create: `src/seawind_portfolio/grafting.py`
- Create: `run_portfolio_g1_graft.py`
- Test: `tests/test_portfolio_grafting.py`
- Test: `tests/test_portfolio_g1_discovery.py`

**Interfaces:**

```python
def graft_prediction(
    parent: pd.DataFrame,
    alternative: pd.DataFrame,
    weight: float,
    context: pd.DataFrame,
) -> pd.DataFrame: ...

def select_g1_survivor(evidence: Sequence[GraftEvidence]) -> CandidatePolicyRecord: ...
```

- [ ] **Step 1: formula and identity test 작성**

`w=0`은 parent exact hash이고 w=0.1/0.2/0.3은 formula, clipping,
effective-correction reconciliation을 지켜야 한다.

- [ ] **Step 2: G2/G3 identity test 작성**

Graft artifact의 G2/G3 content hash가 parent와 exact한지 검사한다.

- [ ] **Step 3: F1 selection test 작성**

Predeclared order:

1. F1 paired portfolio Total gain
2. F1 G1 Total gain
3. FiCR gain
4. hard-cohort guard
5. smaller weight
6. provider priority

Material difference 미만이면 smaller weight/provider priority를 사용한다.

- [ ] **Step 4: no-oracle-weight test 작성**

F2/F3 metric을 `select_g1_survivor()`에 전달하면 type/API level에서 실패하고,
F1 survivor 외 weight를 F2 request에 사용할 수 없어야 한다.

- [ ] **Step 5: rejection-only screen test 작성**

Integrity, missing full coverage, F1_SCREEN material regression인
provider×weight만 reject하고 near-zero candidate는 F1_DISCOVERY로 보내는지
검사한다. F2/F3/Canonical/Recent evaluation을 selector에 전달하면 실패한다.
F1 complete day가 60일 미만이면 score reject를 끄고 integrity-only로
전환한다.

- [ ] **Step 6: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_grafting.py \
  tests/test_portfolio_g1_discovery.py -q
```

Expected: imports fail.

- [ ] **Step 7: graft builder 구현**

Output은 additive specialist schema를 사용한다.

```text
anchor_prediction
raw_correction = alternative - parent
bounded_correction = weight × raw_correction
preclip_prediction = anchor + bounded_correction
effective_correction
final_prediction
clipping_delta
```

- [ ] **Step 8: Stage 1 screen 실행**

```bash
uv run --extra portfolio python run_portfolio_g1_graft.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_g1_graft_v1.json \
  --stage F1_SCREEN \
  --weights 0.10,0.20,0.30
```

Expected: target별 F1 첫 30 complete day의 rejection/hold만 기록하고 나머지
F1 discovery, F2, F3, Canonical, Recent metric은 읽지 않는다.

- [ ] **Step 9: F1 discovery 실행**

Run:

```bash
uv run --extra portfolio python run_portfolio_g1_graft.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_g1_graft_v1.json \
  --stage F1_DISCOVERY \
  --weights 0.10,0.20,0.30
```

Expected: available provider×weight artifact를 F1 batch에 등록하고 batch release
뒤 survivor 최대 하나를 `P1_candidate`로 freeze한다. Survivor가 없으면
`NOT_ELIGIBLE`다.

- [ ] **Step 10: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_grafting.py \
  tests/test_portfolio_g1_discovery.py -q
```

Expected: all tests pass.

- [ ] **Step 11: 커밋**

```bash
git add src/seawind_portfolio/grafting.py \
  run_portfolio_g1_graft.py \
  tests/test_portfolio_grafting.py \
  tests/test_portfolio_g1_discovery.py
git commit -m "feat: discover static G1 graft"
```

---

### Task 5: F2·F3 confirmation과 Candidate Policy seal

**Files:**

- Create: `src/seawind_portfolio/graft_policy.py`
- Test: `tests/test_portfolio_g1_confirmation.py`
- Test: `tests/test_portfolio_graft_policy.py`

- [ ] **Step 1: nested baseline test 작성**

F2와 F3의 G1 individual comparison baseline은 항상 frozen cycle parent여야
한다. Best-single reference 또는 F3 best observed provider를 G1 individual
baseline으로 전달하면 실패한다.

- [ ] **Step 2: batch seal test 작성**

G1 graft F3 artifact가 먼저 끝나도 phase/G3/P4/parent의 실제 expected slot이
종결되기 전 metric release가 실패해야 한다. Best-single reference는 별도
slot으로 세지 않는다.

- [ ] **Step 3: dual policy hash test 작성**

Canonical·Recent가 같은 provider, weight, target scope, clipping order,
provider source hash를 사용해야 policy seal이 가능하다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_g1_confirmation.py \
  tests/test_portfolio_graft_policy.py -q
```

Expected: tests fail until confirmation path exists.

- [ ] **Step 5: F2 prediction 실행**

F1 survivor provider와 weight만 stage별로 materialize한 뒤 graft를 만든다.

```bash
uv run --extra portfolio python run_portfolio_g1_graft.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_g1_graft_v1.json \
  --stage F2 \
  --policy-id P1_candidate
```

- [ ] **Step 6: F3 prediction 실행**

F2 batch release → F3 contract freeze → signed F2 label-access manifest 발급
뒤 같은 survivor provider와 weight만 stage별로 materialize해 실행한다.

```bash
uv run --extra portfolio python run_portfolio_g1_graft.py \
  --cycle-root reports/portfolio/cycle_001 \
  --config configs/portfolio_t1_g1_graft_v1.json \
  --stage F3 \
  --policy-id P1_candidate \
  --label-access-manifest reports/portfolio/cycle_001/training_labels/authorized/f3_label_access_manifest.json
```

- [ ] **Step 7: Canonical·Recent prediction과 diagnostics 실행**

Provider/weight를 바꾸지 않고 selected policy의 dual protocol prediction,
correlation, monthly/cohort/migration table을 만든다. 선택되지 않은
10/20/30% weight 진단을 추가로 만들면 각각
`DIAGNOSTIC_WEIGHT_SWEEP` 별도 lineage와 artifact를 사용한다. 이 artifact는
selected `P1_candidate`의 `dual_protocol_artifact_ids`에 섞지 않고 selection,
promotion, submission input으로 사용할 수 없다.

- [ ] **Step 8: policy seal 구현**

Nested, dual, provider source, overlap classification, identity, replay artifact를
`P1_candidate` 하나에 묶는다. Provider hypothesis contract가 요구할 때만
provider aggregate artifact를 required role로 포함한다.

- [ ] **Step 9: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_g1_confirmation.py \
  tests/test_portfolio_graft_policy.py -q
```

Expected: all tests pass.

- [ ] **Step 10: 커밋**

```bash
git add src/seawind_portfolio/graft_policy.py \
  tests/test_portfolio_g1_confirmation.py \
  tests/test_portfolio_graft_policy.py \
  run_portfolio_g1_graft.py
git commit -m "feat: confirm nested G1 graft policy"
```

---

### Task 6: Independent audit와 conditional test graft

**Files:**

- Create: `audit_portfolio_g1_graft.py`
- Create: `refit_portfolio_g1_graft.py`
- Test: `tests/test_audit_portfolio_g1_graft.py`
- Test: `tests/test_refit_portfolio_g1_graft.py`

- [ ] **Step 1: audit test 작성**

Provider source hash, exact key/cutoff, weight formula, G2/G3 identity, clipping,
volume, correction overlap, residual correlation scope, migration parity를
독립 재계산한다.

- [ ] **Step 2: test provider parity test 작성**

OOF provider와 test provider가 같은 model/config/seed/feature policy lineage를
공유하지 않으면 test graft를 거부한다.

- [ ] **Step 3: Stage 4 authorization test 작성**

Decision hash와 submission role이 없으면 test graft를 만들 수 없고, leaderboard
evidence로 weight를 바꿀 수 없는지 검사한다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_audit_portfolio_g1_graft.py \
  tests/test_refit_portfolio_g1_graft.py -q
```

Expected: imports fail.

- [ ] **Step 5: audit 구현**

Auditor는 provider runner의 graft/reconciliation 함수와 evaluator scorer를
import하지 않고 sealed artifacts에서 계산한다.

- [ ] **Step 6: conditional test graft 구현**

Approved provider의 locked full-refit/test prediction과 frozen weight를 사용한다.
G2/G3 test values는 parent artifact와 exact parity를 유지한다.

- [ ] **Step 7: 전체 G1 검증**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_graft_contract.py \
  tests/test_portfolio_providers.py \
  tests/test_portfolio_provider_normalization.py \
  tests/test_portfolio_diversity.py \
  tests/test_portfolio_grafting.py \
  tests/test_portfolio_g1_discovery.py \
  tests/test_portfolio_g1_confirmation.py \
  tests/test_portfolio_graft_policy.py \
  tests/test_audit_portfolio_g1_graft.py \
  tests/test_refit_portfolio_g1_graft.py -q
git diff --check
```

- [ ] **Step 8: 커밋**

```bash
git add audit_portfolio_g1_graft.py refit_portfolio_g1_graft.py \
  tests/test_audit_portfolio_g1_graft.py \
  tests/test_refit_portfolio_g1_graft.py
git commit -m "test: audit G1 diversity graft lineage"
```

---

## G1 Exit Contract

1. F1 survivor가 없으면 `P1_candidate=NOT_ELIGIBLE`다.
2. Complete OOF가 없는 provider는 parent fill 없이
   `UNAVAILABLE_FOR_COMPARISON`이다.
3. G2/G3 identity failure는 integrity failure다.
4. F3와 dual audit 전에는 `Cycle-approved` 명칭을 사용하지 않는다.
5. Stage 4 gate 통과 뒤에만 P1 Cycle-approved policy가 된다.
6. Static graft가 통과하지 않으면 seasonal/monthly router를 열지 않는다.
7. Team artifact가 없어도 local TabM/GBDT provider만으로 F1 discovery와 nested
   confirmation을 수행할 수 있어야 한다.
