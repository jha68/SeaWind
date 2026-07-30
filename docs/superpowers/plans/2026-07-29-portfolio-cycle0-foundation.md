# Portfolio Cycle 0 Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 승인된 설계 4의 scorer, artifact lineage, label embargo, stage batch seal, policy registry, gate calibration, reconstructed parent 계약을 구현해 세 Tier 1 실험을 같은 조건에서 안전하게 실행할 수 있는 Cycle 0 기반을 만든다.

**Architecture:** 기존 GBDT·TabM 학습 코드는 prediction provider로 유지하고, 새 `seawind_portfolio` 패키지가 label 없는 prediction, authorized capacity context, restricted labels, canonical hash, 정규화 registry, batch-level metric release와 gate 계산용 순수 함수를 제공한다. Foundation은 Stage 4 decision, full-refit, submission을 실행하지 않고 policy seal·refit parity·submission parity만 검증한다. 실제 orchestration은 Cycle 1 Closeout의 단일 CLI가 담당한다. 현재 브랜치에 exact V9.3 OOF가 없으므로 leaderboard의 V9.3 제출은 immutable external benchmark로만 등록하고, 연구 parent는 현재 동결 코드·데이터로 다시 만든 별도 `RECONSTRUCTED` lineage로 등록한다.

**Tech Stack:** Python 3.10+, NumPy, pandas, PyArrow, scikit-learn 1.5 이상 1.7 미만, PyTorch 2.7.1, pytest, Ruff, JSON/Parquet

## Global Constraints

1. 작업 저장소는 `/config/workspace/SeaWind-v92-tabm-dashboard`다.
2. 승인 설계는 `docs/superpowers/specs/2026-07-29-diverse-model-specialist-portfolio-design.md`다.
3. 팀원 Exp117·Exp140 prediction, model, embedding, compact bundle, submission은 필수 입력이 아니다.
4. `gbdt_v93_g3_xgb_c5_relaxed_probe_on_v92_tabm`의 실제 Total `0.6322882665`는 immutable leaderboard benchmark다. Exact OOF가 없으면 OOF parent로 가장하지 않는다.
5. 새 연구 parent는 `RECONSTRUCTED_EXACT_POLICY` 또는 `RECONSTRUCTED_APPROXIMATION` 중 하나로 등록하고 기존 run ID를 재사용하지 않는다.
6. Model Trainer는 signed stage training-label manifest가 허용한 과거
   `actual`만 읽을 수 있고 현재 validation restricted label은 읽을 수 없다.
7. Prediction Writer/Normalizer는 model output과 authorized context만 사용하며
   prediction artifact에 `actual`, `is_official`을 남길 수 없다.
8. Prediction Writer가 clipping에 사용하는 capacity source of truth는 `inference_context/authorized/`다.
9. Evaluator는 prediction batch 전체가 닫히기 전에 개별 metric을 공개하지 않는다.
10. F2 label은 signed label-access manifest가 발급된 뒤에만 F3 training 입력으로 승격된다.
11. F3 metric은 F3 batch가 release될 때까지 selection 코드에 보이지 않는다.
12. 모든 registry record는 immutable per-record JSON으로 저장한다. 여러 단위가 섞인 평면 CSV 하나를 만들지 않는다.
13. File SHA-256과 canonical content hash를 분리한다.
14. Numeric equality tolerance와 experimental non-degradation tolerance를 분리한다.
15. Threshold는 historical calibration 뒤 Tier 1 결과를 보기 전에 한 번 봉인한다.
16. Stage 4 machine decision과 next-parent result는 leaderboard probe 전에 봉인한다.
17. Full refit은 승인된 candidate policy의 component, scope, cap, seed aggregation, preprocessing, phase ordering을 바꿀 수 없다.
18. Runtime artifact는 Git에 넣지 않는다. Config, schema, code, tests, empty directory marker만 commit한다.
19. 각 task는 테스트를 먼저 작성하고 실패를 확인한 뒤 최소 구현을 추가한다.
20. Stage 1 score screen은 target별 F1의 첫 30 complete operational days만
    사용하고 나머지 F1 day와 disjoint하게 유지한다. F2·F3·Canonical·Recent
    label은 Stage 1 reject에 사용할 수 없다.
21. Exact replay 여부는 model family가 아니라 동일 data/code/config/environment/
    device와 deterministic execution contract가 모두 성립하는지로 결정한다.
22. Exact V9.3 OOF가 없으면 candidate-vs-V9.3 OOF delta는
    `UNAVAILABLE_EXACT_ANCHOR`로 기록한다. Reconstructed parent delta를 V9.3
    delta라고 이름 바꾸지 않는다.
23. Restricted label의 논리 root는
    `evaluation_labels/restricted/`, authorized capacity의 논리 root는
    `inference_context/authorized/`로 고정한다.

---

## Program Order

이 계획을 먼저 완료한다. 이후 다음 계획을 병렬로 구현할 수 있지만 F2 batch 생성
전에는 세 축의 F1 contract와 P4 subset을 모두 봉인해야 한다.

1. `2026-07-29-tier1-gefs-phase-reconstruction.md`
2. `2026-07-29-tier1-g3-semantic-bayesian-adapter.md`
3. `2026-07-29-tier1-g1-diversity-graft.md`
4. `2026-07-29-cycle1-nested-combination-and-closeout.md`

## Runtime Layout

```text
reports/portfolio/
  cycle_001/
    cycle_root_manifest.json
    registries/
      cycles/
      hypotheses/
      runs/
      attempts/
      attempt_outputs/
      prediction_artifacts/
      evaluation_batches/
      evaluations/
      candidate_policies/
      decisions/
    predictions/
      unsealed/
      sealed/
    inference_context/
      authorized/
    training_labels/
      authorized/
    evaluation_labels/
      restricted/
    metrics/
      released/
    diagnostics/
    full_refit/
    submissions/
```

---

### Task 1: 패키지와 strict contract 타입 구축

**Files:**

- Modify: `pyproject.toml`
- Create: `src/seawind_portfolio/__init__.py`
- Create: `src/seawind_portfolio/contracts.py`
- Create: `src/seawind_portfolio/jsonio.py`
- Test: `tests/test_portfolio_contracts.py`

**Interfaces:**

```python
class ExecutionStatus(str, Enum): ...
class DecisionOutcome(str, Enum): ...
class PolicyStatus(str, Enum): ...
class BatchStatus(str, Enum): ...

@dataclass(frozen=True)
class CycleRecord: ...

def load_strict_dataclass(path: Path, cls: type[T]) -> T: ...
def canonical_json_bytes(value: object) -> bytes: ...
def atomic_write_json(path: Path, value: Mapping[str, object]) -> None: ...
```

- [ ] **Step 1: strict enum과 record 테스트 작성**

```python
def test_execution_and_decision_are_separate():
    record = DecisionRecord(
        decision_id="d1",
        cycle_id="c1",
        candidate_policy_ids=("p1",),
        decision_outcome=DecisionOutcome.BOUNDED_UPSIDE,
    )
    assert record.decision_outcome is DecisionOutcome.BOUNDED_UPSIDE


def test_unknown_contract_key_fails(tmp_path):
    path = write_json(tmp_path / "cycle.json", valid_cycle(extra="leak"))
    with pytest.raises(ValueError, match="extra"):
        load_strict_dataclass(path, CycleRecord)
```

- [ ] **Step 2: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_contracts.py -q
```

Expected: `ModuleNotFoundError: No module named 'seawind_portfolio'`.

- [ ] **Step 3: dependency group 추가**

`pyproject.toml`에 다음 optional dependency를 추가한다.

```toml
portfolio = [
    "openpyxl==3.1.5",
    "scikit-learn>=1.5,<1.7",
    "torch==2.7.1",
]
```

- [ ] **Step 4: enum과 record 구현**

`contracts.py`에 승인 설계의 Cycle, Hypothesis, Execution Run, Attempt,
Attempt Output, Expected Prediction Slot, Prediction Artifact, Evaluation Batch,
Evaluation, Candidate Policy, Decision record를 frozen dataclass로 구현한다.
다음 구분을 강제한다.

```python
ExecutionStatus = {
    "DRAFT", "CONTRACT_FROZEN", "RUNNING", "PREDICTIONS_SEALED",
    "SCORED", "AUDITED", "DECIDED", "TECHNICAL_FAILED",
    "CANCELLED", "UNAVAILABLE",
}
DecisionOutcome = {
    "CYCLE_APPROVED", "BOUNDED_UPSIDE", "ORTHOGONAL_DIVERSITY",
    "HOLD", "REJECT", "INTEGRITY_FAILED", "REPLAY_FAILED",
    "UNAVAILABLE_FOR_COMPARISON",
}
PolicyStatus = {
    "CONSTRUCTION_CANDIDATE", "NOT_ELIGIBLE", "SEALED",
    "EVALUATED", "DECIDED",
}
```

`NOT_ELIGIBLE`은 policy status이며 runtime failure로 사용하지 않는다.
`AttemptRecord`는 단일 output field를 갖지 않는다. 한 attempt의 여러 출력은
다음 별도 record로 연결한다.

```python
@dataclass(frozen=True)
class AttemptOutputRecord:
    attempt_id: str
    artifact_id: str
    output_role: Literal[
        "PREDICTION", "CHECKPOINT", "DIAGNOSTIC",
        "SEED_AGGREGATE", "LOG_BUNDLE",
    ]
```

`ExpectedPredictionSlot`은 artifact ID를 사전 예약하지 않고
`candidate_policy_id`, `protocol_id`, `fold_id`, `target_scope`,
`seed_or_aggregate`로 생성 의무를 표현한다.

`HypothesisRecord`는 `seed_aggregation_contract`와
`required_artifact_roles_hash`를 필수로 갖는다. G3, Phase, G1이 서로 다른
required role contract를 가져도 strict loader가 일괄 seed requirement를
추론하지 않게 한다.

- [ ] **Step 5: strict JSON I/O 구현**

`load_strict_dataclass()`는 누락·추가 key, enum 오류, 빈 ID, duplicate ID list를
거부한다. `atomic_write_json()`은 같은 filesystem의 temporary file을
`os.replace()`로 교체하며 이미 존재하는 immutable record의 overwrite를
거부한다.

- [ ] **Step 6: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_contracts.py -q
```

Expected: all tests pass.

- [ ] **Step 7: 커밋**

```bash
git add pyproject.toml src/seawind_portfolio tests/test_portfolio_contracts.py
git commit -m "feat: add portfolio contract types"
```

---

### Task 2: Canonical hash와 prediction reconciliation 구현

**Files:**

- Create: `src/seawind_portfolio/hashing.py`
- Create: `src/seawind_portfolio/predictions.py`
- Create: `configs/portfolio_prediction_schema_v1.json`
- Test: `tests/test_portfolio_hashing.py`
- Test: `tests/test_portfolio_predictions.py`

**Interfaces:**

```python
PREDICTION_KEY = (
    "protocol_id", "target", "fold_id", "forecast_kst_dtm"
)

def file_sha256(path: Path) -> str: ...
def canonical_content_hash(frame: pd.DataFrame, schema: TableSchema) -> str: ...
def validate_prediction_core(frame: pd.DataFrame) -> None: ...
def clip_with_context(preclip: pd.Series, capacity: pd.Series) -> pd.DataFrame: ...
def reconcile_additive_specialist(frame: pd.DataFrame) -> None: ...
def reconcile_phase_specialist(frame: pd.DataFrame) -> None: ...
```

- [ ] **Step 1: compression-independent hash 테스트 작성**

```python
def test_parquet_compression_changes_file_not_content_hash(tmp_path, prediction_frame):
    snappy = tmp_path / "a.parquet"
    gzip = tmp_path / "b.parquet"
    prediction_frame.to_parquet(snappy, compression="snappy")
    prediction_frame.to_parquet(gzip, compression="gzip")
    assert file_sha256(snappy) != file_sha256(gzip)
    assert canonical_content_hash(read(snappy), PREDICTION_SCHEMA) == \
        canonical_content_hash(read(gzip), PREDICTION_SCHEMA)
```

- [ ] **Step 2: timestamp·negative-zero·key 테스트 작성**

```python
def test_canonical_key_includes_protocol():
    frame = prediction_fixture(protocols=("canonical", "recent"))
    assert not frame.duplicated(PREDICTION_KEY).any()


def test_negative_zero_and_positive_zero_hash_equal():
    left = prediction_fixture(preclip=-0.0)
    right = prediction_fixture(preclip=0.0)
    assert canonical_content_hash(left, PREDICTION_SCHEMA) == \
        canonical_content_hash(right, PREDICTION_SCHEMA)
```

- [ ] **Step 3: prediction formula 테스트 작성**

```python
def test_additive_reconciliation():
    row = additive_row(anchor=90.0, raw=30.0, bounded=10.0, capacity=95.0)
    out = build_additive_prediction(row)
    assert out.preclip_prediction == 100.0
    assert out.final_prediction == 95.0
    assert out.effective_correction == 10.0
    assert out.clipping_delta == -5.0


def test_phase_reconciliation():
    row = phase_row(anchor=40.0, phase_mix=60.0, phase_weight=0.5, capacity=45.0)
    out = build_phase_prediction(row)
    assert out.preclip_prediction == 50.0
    assert out.final_prediction == 45.0
    assert out.clipping_delta == -5.0
```

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_hashing.py \
  tests/test_portfolio_predictions.py -q
```

Expected: imports fail.

- [ ] **Step 5: canonical serialization 구현**

고정 schema header, stable key sort, KST timestamp의 UTC nanosecond int64,
length-prefixed UTF-8 string, little-endian float64, `-0.0 → +0.0` 규칙을
구현한다. Core prediction에 NaN·Inf가 있으면 hash 전에 실패한다.

- [ ] **Step 6: prediction schema 구현**

공통 core:

```text
protocol_id,target,fold_id,forecast_kst_dtm,
preclip_prediction,final_prediction,clipping_delta
```

Base는 `model_raw_prediction`, additive는 `anchor_prediction`,
`raw_correction`, `bounded_correction`, `effective_correction`, phase는
`anchor_prediction`, `phase_mix_prediction`, `phase_weight`,
`effective_correction`을 추가한다. Diagnostics는 sidecar로 분리한다.

- [ ] **Step 7: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_hashing.py \
  tests/test_portfolio_predictions.py -q
```

Expected: all tests pass.

- [ ] **Step 8: 커밋**

```bash
git add src/seawind_portfolio configs/portfolio_prediction_schema_v1.json \
  tests/test_portfolio_hashing.py tests/test_portfolio_predictions.py
git commit -m "feat: canonicalize portfolio predictions"
```

---

### Task 3: Authorized context와 공식 scorer 구현

**Files:**

- Create: `src/seawind_portfolio/context.py`
- Create: `src/seawind_portfolio/operational_days.py`
- Create: `src/seawind_portfolio/scoring.py`
- Create: `src/seawind_portfolio/migration.py`
- Create: `configs/portfolio_metric_schema_v1.json`
- Create: `configs/portfolio_capacity_schema_v1.json`
- Create: `configs/portfolio_operational_day_schema_v1.json`
- Test: `tests/test_portfolio_context.py`
- Test: `tests/test_portfolio_operational_days.py`
- Test: `tests/test_portfolio_scoring.py`
- Test: `tests/test_portfolio_migration.py`

**Interfaces:**

```python
def join_authorized_context(prediction: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame: ...
def join_restricted_labels(frame: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame: ...
def map_operational_day(keys: pd.DataFrame, schema: OperationalDaySchema) -> pd.DataFrame: ...
def audit_operational_day_submission_parity(
    mapped: pd.DataFrame,
    official_keys: pd.DataFrame,
) -> OperationalDayAudit: ...
def score_official(frame: pd.DataFrame) -> OfficialMetrics: ...
def score_by_target(frame: pd.DataFrame) -> dict[str, OfficialMetrics]: ...
def ficr_transition_matrix(parent: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame: ...
def target_volume_delta(candidate: pd.DataFrame, parent: pd.DataFrame) -> pd.DataFrame: ...
```

- [ ] **Step 1: capacity source-of-truth 테스트 작성**

```python
def test_runner_clips_with_authorized_capacity():
    pred = preclip_fixture(value=120.0)
    context = context_fixture(capacity=100.0)
    out = join_authorized_context(pred, context)
    assert out.final_prediction.iloc[0] == 100.0


def test_duplicate_capacity_in_label_must_match_authorized_context():
    with pytest.raises(ValueError, match="capacity parity"):
        join_for_evaluation(
            prediction_fixture(),
            context_fixture(capacity=100.0),
            label_fixture(capacity=101.0),
        )
```

- [ ] **Step 2: 공식 경계와 portfolio 집계 테스트 작성**

10% mask, 정확히 6%, 정확히 8%, 여러 target을 합친 row-level NMAE와
actual-weighted FiCR를 고정한다. 기존 `metrics_gbdt_v5.py`와
`validation_gbdt_v2.py`의 결과 parity도 포함한다.

- [ ] **Step 3: 운영일 key parity 테스트 작성**

`forecast_kst_dtm → operational_day_id → operational_hour_index 0..23 →
submission row key`를 왕복해 official key와 exact parity인지 검사한다.
`01:00`은 index 0, 다음 날 `00:00`은 index 23이어야 한다. 중복·누락·순서
불일치가 0건일 때만
`operational_day_schema_version=KST_0100_TO_NEXT_0000_V1`을 봉인한다.
Parity가 깨지면 Phase contract freeze를 막고 저장소 official key에 맞는 새
schema version을 먼저 설계한다.

- [ ] **Step 4: 3×3 transition parity 테스트 작성**

```python
def test_migration_reconstructs_direct_ficr_delta():
    transition = ficr_transition_matrix(parent_fixture(), candidate_fixture())
    assert transition_pairs(transition) == {
        "4->4", "4->3", "4->0",
        "3->4", "3->3", "3->0",
        "0->4", "0->3", "0->0",
    }
    assert abs(
        reconstructed_ficr_delta(transition)
        - direct_ficr_delta(parent_fixture(), candidate_fixture())
    ) <= 1e-12
```

- [ ] **Step 5: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_context.py \
  tests/test_portfolio_operational_days.py \
  tests/test_portfolio_scoring.py \
  tests/test_portfolio_migration.py -q
```

Expected: imports fail.

- [ ] **Step 6: context join 구현**

Prediction, context, restricted label은 exact key set으로 one-to-one join한다.
Duplicate, missing, extra, capacity non-positive, capacity hash mismatch를
hard failure로 처리한다.

- [ ] **Step 7: 운영일 schema audit 구현**

Official train/evaluation key와 sample submission key를 모두 검사하고
`operational_day_contract_audit.json`에 source key hash, mapped key hash,
duplicate/missing count, parity result와 schema version을 기록한다.

- [ ] **Step 8: scorer와 migration 구현**

공식 Total 식을 새 module에서 독립 구현하되 기존 scorer와 regression parity를
검사한다. Migration은 각 transition의 row count, actual sum, capacity sum과
6%·8% 진입·이탈을 함께 저장한다.

- [ ] **Step 9: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_context.py \
  tests/test_portfolio_operational_days.py \
  tests/test_portfolio_scoring.py \
  tests/test_portfolio_migration.py -q
```

Expected: all tests pass.

- [ ] **Step 10: 커밋**

```bash
git add src/seawind_portfolio configs/portfolio_*_schema_v1.json \
  tests/test_portfolio_context.py tests/test_portfolio_operational_days.py \
  tests/test_portfolio_scoring.py \
  tests/test_portfolio_migration.py
git commit -m "feat: implement authorized portfolio scoring"
```

---

### Task 4: 정규화 Registry와 attempt 상태 전이 구현

**Files:**

- Create: `src/seawind_portfolio/registry.py`
- Create: `src/seawind_portfolio/state.py`
- Test: `tests/test_portfolio_registry.py`
- Test: `tests/test_portfolio_state.py`

**Interfaces:**

```python
class RegistryStore:
    def create(self, record: RegistryRecord) -> Path: ...
    def get(self, record_type: str, record_id: str) -> RegistryRecord: ...
    def transition_run(self, run_id: str, target: ExecutionStatus) -> ExecutionRunRecord: ...
    def root_hash(self, cycle_id: str) -> str: ...

def retry_attempt(run: ExecutionRunRecord, attempt: AttemptRecord) -> AttemptRecord: ...
```

- [ ] **Step 1: normalized record 테스트 작성**

한 hypothesis가 F1/F2/F3, Canonical/Recent, 세 seed의 artifact를 갖더라도
Execution Run과 Prediction Artifact record가 별도로 생성되는지 검사한다.
한 attempt가 prediction, checkpoint, diagnostic을 만들면 세
`AttemptOutputRecord`가 같은 `attempt_id`에 연결되는지 검사한다.

- [ ] **Step 2: attempt 재시도 테스트 작성**

동일 config·seed·environment·device contract면 같은 run 아래 새 attempt,
하나라도 바뀌면 새 run이 필요함을 검사한다.

- [ ] **Step 3: immutability 테스트 작성**

`DECIDED` 뒤 metric, gate, decision record를 수정하면 root manifest hash
validation이 실패하는지 검사한다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_registry.py tests/test_portfolio_state.py -q
```

Expected: imports fail.

- [ ] **Step 5: registry store 구현**

각 record를 `registries/<record_type>/<record_id>.json`에 저장한다. Record
content hash를 ID와 함께 cycle root manifest에 넣고 update 대신 successor
record를 만든다.

Prediction Artifact에는 label-free identity evidence인 `identity_mode`,
`identity_max_abs_delta`, `identity_row_count`, `identity_content_parity`만
저장한다. Restricted actual이 필요한 `identity_score_delta`,
`identity_audit_result`, `identity_evidence_hash`는 Evaluation/Audit record에
저장해 prediction seal immutability와 label embargo를 분리한다.

- [ ] **Step 6: 상태 전이 구현**

허용된 전이만 table로 고정한다. `TECHNICAL_FAILED`에서 동일 run attempt를
재시도할 수 있지만 artifact가 생성된 뒤 config 변경은 금지한다.

- [ ] **Step 7: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_registry.py tests/test_portfolio_state.py -q
```

Expected: all tests pass.

- [ ] **Step 8: 커밋**

```bash
git add src/seawind_portfolio/registry.py src/seawind_portfolio/state.py \
  tests/test_portfolio_registry.py tests/test_portfolio_state.py
git commit -m "feat: normalize portfolio registries"
```

---

### Task 5: Label embargo와 evaluation batch barrier 구현

**Files:**

- Create: `src/seawind_portfolio/access.py`
- Create: `src/seawind_portfolio/batches.py`
- Create: `portfolio_prediction_writer.py`
- Create: `portfolio_evaluator.py`
- Test: `tests/test_portfolio_embargo.py`
- Test: `tests/test_portfolio_batches.py`

**Interfaces:**

```python
class TrainerAccess:
    def authorize_training_labels(self, manifest: LabelAccessManifest) -> None: ...

class PredictionWriterAccess:
    def authorize_prediction_roots(self, roots: RuntimeRoots) -> None: ...

class EvaluationBatch:
    def register_expected(self, slots: Sequence[ExpectedPredictionSlot]) -> None: ...
    def bind_artifact(self, slot: ExpectedPredictionSlot, artifact_id: str) -> None: ...
    def mark_not_eligible(self, policy_id: str, reason: str) -> None: ...
    def seal(self) -> None: ...
    def release_metrics(self) -> None: ...

def issue_label_access_manifest(
    f2_batch: EvaluationBatchRecord,
    f3_contract_hash: str,
) -> LabelAccessManifest: ...
```

- [ ] **Step 1: Trainer·Writer label access test 작성**

```python
def test_trainer_cannot_open_current_validation_labels(runtime):
    with pytest.raises(PermissionError, match="restricted"):
        runtime.trainer.open(runtime.restricted_labels / "f3.parquet")


def test_trainer_can_open_only_manifest_authorized_history(runtime):
    manifest = runtime.signed_training_manifest(stage="F3", grants=("F1", "F2"))
    assert runtime.trainer.open_training_actual("F2", manifest).exists()


def test_prediction_writer_strips_provider_label_columns(runtime):
    out = runtime.writer.normalize(raw_prediction_with_actual())
    assert "actual" not in out.columns
    assert "is_official" not in out.columns


def test_prediction_artifact_with_label_columns_is_rejected(runtime):
    with pytest.raises(ValueError, match="actual|is_official"):
        runtime.writer.seal(prediction_artifact_with_actual())
```

- [ ] **Step 2: batch seal test 작성**

개별 artifact가 sealed여도 expected prediction slot이 하나 남으면 release가 실패하고,
`NOT_ELIGIBLE`은 `UNAVAILABLE`과 별도로 batch close에 반영되는지 검사한다.
Contract freeze 당시 artifact ID는 필요하지 않고, 각 slot이 생성 뒤 실제
artifact ID 또는 terminal status에 연결되는지 검사한다.

- [ ] **Step 3: F2→F3 label promotion test 작성**

F2 batch seal, F2 metric release, F3 contract freeze 순서를 모두 충족한 signed
manifest가 없으면 F2 label을 F3 training으로 복사하거나 mount하지 못하게 한다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_embargo.py tests/test_portfolio_batches.py -q
```

Expected: imports fail.

- [ ] **Step 5: process별 access policy 구현**

Model Trainer는 signed stage training-label manifest가 허용한 과거 label과
authorized inference context만 mount한다. Manifest에 없는 period의 actual이나
현재 validation restricted path 접근은 즉시 실패한다.

Prediction Writer/Normalizer는 model output과 authorized context만 받아
clipping·schema normalization을 수행한다. 입력 provider 파일에 label이
섞여 있으면 prediction column만 명시적으로 추출하며 output에 `actual`,
`is_official`이 남으면 실패한다. Evaluator는 sealed prediction, authorized
context, restricted label을 join하고 batch manifest를 확인한다. Selection
process에는 restricted label root를 mount하지 않는다.

- [ ] **Step 6: batch state machine 구현**

Batch는 모든 expected prediction slot이 실제 artifact의
`PREDICTIONS_SEALED` 또는
`TECHNICAL_FAILED`, `CANCELLED`, `UNAVAILABLE` 중 하나로 종결되고,
contract상 비진입 policy가 `not_eligible_policy_ids`에 기록된 경우에만
`BATCH_SEALED`가 된다. 그 전에는 metric 파일을 만들지 않는다.

- [ ] **Step 7: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_embargo.py tests/test_portfolio_batches.py -q
```

Expected: all tests pass.

- [ ] **Step 8: 커밋**

```bash
git add src/seawind_portfolio/access.py src/seawind_portfolio/batches.py \
  portfolio_prediction_writer.py portfolio_evaluator.py \
  tests/test_portfolio_embargo.py tests/test_portfolio_batches.py
git commit -m "feat: enforce portfolio label embargo"
```

---

### Task 6: Historical calibration과 frozen gate matrix 구현

**Files:**

- Create: `src/seawind_portfolio/calibration.py`
- Create: `src/seawind_portfolio/gates.py`
- Create: `calibrate_portfolio_gates.py`
- Create: `configs/portfolio_gate_calibration_v1.json`
- Create: `configs/portfolio_cohort_schema_v1.json`
- Test: `tests/test_portfolio_calibration.py`
- Test: `tests/test_portfolio_gates.py`

**Interfaces:**

```python
def calibrate_numeric_tolerance(replay_pairs: Sequence[ReplayPair]) -> float: ...
def calibrate_experimental_thresholds(history: HistoricalEvidence) -> GateCalibration: ...
def build_gate_matrix(policy: CandidatePolicyRecord, evidence: EvidenceBundle) -> GateMatrix: ...
def classify_outcome(matrix: GateMatrix) -> DecisionOutcome: ...
```

- [ ] **Step 1: tolerance separation 테스트 작성**

```python
def test_numeric_and_non_degradation_tolerance_are_distinct(calibration):
    assert calibration.numeric_score_tolerance < \
        calibration.non_degradation_tolerance
    assert not calibration.uses_numeric_tolerance_for_promotion
```

- [ ] **Step 2: bounded-upside test 작성**

Integrity, identity, chronology, direction, cohort gate를 모두 통과하고 scalar
performance gate 하나만 margin 안에서 실패할 때만 `BOUNDED_UPSIDE`가 되는지
검사한다.

- [ ] **Step 3: cohort eligibility test 작성**

Official row 120, operational day 15, bootstrap day block 15 미만 cohort가 hard
gate에서 제외되고 사전 정의된 merge rule만 적용되는지 검사한다.

- [ ] **Step 4: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_calibration.py tests/test_portfolio_gates.py -q
```

Expected: imports fail.

- [ ] **Step 5: calibration config 구현**

Historical evidence source를 다음 logical role로 고정한다.

```text
failed_base
c1_target_limited
tabm_g1_bounded
residual_tabr_g1
historical_phase
historical_g3_adapter
historical_router
null_replay
seed_replay
```

누락 role은 `UNAVAILABLE`로 기록하되 null/replay와 최소 한 개 failure, 한 개
stable candidate가 없으면 calibration을 seal하지 않는다.

- [ ] **Step 6: calibration CLI 구현**

Run:

```bash
uv run --extra portfolio python calibrate_portfolio_gates.py \
  --config configs/portfolio_gate_calibration_v1.json \
  --history-root reports \
  --output-root reports/portfolio/calibration_v1
```

Expected: `gate_calibration.json`, `historical_replay_matrix.parquet`,
`calibration_audit.json` 생성. Threshold는 결과 artifact hash와 함께 봉인된다.

- [ ] **Step 7: gate matrix 구현**

`F2_NON_DEGRADATION`, `F3_NON_DEGRADATION`, `NESTED_MATERIAL_GAIN`,
`DUAL_DIRECTION`, `DUAL_MATERIAL_GAIN`, `WORST_TARGET_GUARD`,
`WORST_COHORT_GUARD`, `VOLUME_GUARD`, `IDENTITY_AUDIT`,
`REPLAY_AUDIT`를 evidence artifact ID와 함께 저장한다.

Role별 profile을 분리한다.

- Base: 공통 5% hard gate 없이 target/month volume과 residual improvement를
  함께 평가하고 calibrated base limit만 적용
- Bounded specialist: target F2/F3 non-degradation, target nested improvement,
  non-target identity, 전체-row target volume 5% 이내 auto, 5~10% HOLD,
  10% 초과 REJECT
- Combination: F2/F3 non-degradation,
  `0.5×(P4_F2−F2_reference_F2)+0.5×(P4_F3−F3_reference_F3)` gain, 전체-row
  target volume 5% 이내 원칙, 초과 시 HOLD와 contribution audit
- Orthogonal diversity: residual difference에 더해 paired graft gain과
  hard-cohort guard 필수

- [ ] **Step 8: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_calibration.py tests/test_portfolio_gates.py -q
```

Expected: all tests pass.

- [ ] **Step 9: 커밋**

```bash
git add src/seawind_portfolio/calibration.py src/seawind_portfolio/gates.py \
  calibrate_portfolio_gates.py configs/portfolio_gate_calibration_v1.json \
  configs/portfolio_cohort_schema_v1.json \
  tests/test_portfolio_calibration.py tests/test_portfolio_gates.py
git commit -m "feat: calibrate portfolio promotion gates"
```

---

### Task 7: Cycle 0 parent materialization과 reconstructed lineage 구현

**Files:**

- Create: `src/seawind_portfolio/parents.py`
- Create: `src/seawind_portfolio/protocols.py`
- Create: `initialize_portfolio_cycle.py`
- Create: `configs/portfolio_cycle1_blueprint.json`
- Create: `configs/portfolio_protocol_schema_v1.json`
- Test: `tests/test_portfolio_parents.py`
- Test: `tests/test_portfolio_protocols.py`
- Test: `tests/test_initialize_portfolio_cycle.py`

**Interfaces:**

```python
class ParentLineageType(str, Enum):
    EXACT_IMPORTED = "EXACT_IMPORTED"
    RECONSTRUCTED_EXACT_POLICY = "RECONSTRUCTED_EXACT_POLICY"
    RECONSTRUCTED_APPROXIMATION = "RECONSTRUCTED_APPROXIMATION"

def materialize_parent(request: ParentRequest) -> CandidatePolicyRecord: ...
def initialize_cycle(blueprint: Path, gate_calibration: Path) -> CycleRecord: ...
```

- [ ] **Step 1: protocol schema test 작성**

Nested는 `validation_gbdt_v3.py`의 F1/F2/F3 exact parity를 요구한다.
Artifact-independent dual protocol은 다음 half-open KST windows로 봉인한다.

```text
Canonical, gap 0
  C1 2023-07-01 00:00 → 2023-09-29 00:00
  C2 2023-10-01 00:00 → 2023-12-30 00:00
  C3 2024-01-01 00:00 → 2024-03-31 00:00
  C4 2024-04-01 00:00 → 2024-06-30 00:00
  C5 2024-07-01 00:00 → 2024-09-29 00:00

Recent, 24-hour train/validation gap
  R1 2024-05-06 00:00 → 2024-07-05 00:00
  R2 2024-07-05 00:00 → 2024-09-03 00:00
  R3 2024-09-03 00:00 → 2024-11-02 00:00
  R4 2024-11-02 00:00 → 2025-01-01 00:00
```

각 target의 train start는 기존 label availability start이고 train end는
Canonical valid start, Recent valid start minus 24 hours다. 이 protocol을 팀원
canonical/recent의 exact reproduction이라고 부르지 않는다.

- [ ] **Step 2: exact import failure test 작성**

Manifest, OOF, test prediction, code/config hash 중 하나라도 없으면
`EXACT_IMPORTED`를 허용하지 않는지 검사한다.

- [ ] **Step 3: reconstructed ID test 작성**

과거 run ID를 재사용하지 않고 code commit, environment lock, feature schema,
fold/scorer version이 새 run에 들어가는지 검사한다.

- [ ] **Step 4: full coverage test 작성**

Parent prediction이 F1/F2/F3의 모든 target key를 덮지 못하면 parent fill을 하지
않고 `UNAVAILABLE_FOR_COMPARISON`으로 종료하는지 검사한다.

- [ ] **Step 5: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_parents.py \
  tests/test_portfolio_protocols.py \
  tests/test_initialize_portfolio_cycle.py -q
```

Expected: imports fail.

- [ ] **Step 6: protocol과 parent import/reconstruction 계약 구현**

우선순위:

1. Signed exact V9.3 OOF/test package가 있으면 hash 검증 후 import한다.
2. 없으면 현재 동결 코드로 V3 base, G1 TabM bounded policy, G3 XGBoost C5
   overlay를 다시 실행해 새 parent를 만든다.
3. 과거 exact config를 모두 복원할 수 없으면
   `RECONSTRUCTED_APPROXIMATION`으로 등록한다.

Reconstructed parent는 실제 V9.3 제출과 같은 lineage라고 주장하지 않으며,
promotion comparison parent로만 사용한다.

- [ ] **Step 7: blueprint 구현**

`configs/portfolio_cycle1_blueprint.json`은 다음을 봉인한다.

```text
immutable_benchmark_id
immutable_public_total
parent_materialization_priority
eligible_hypothesis_ids = [T1_PHASE, T1_G3_ADAPTER, T1_G1_GRAFT]
max_independent_hypotheses = 3
fold_schema_version
metric/cohort/capacity schema versions
pre_f3_selection_rule
parent_selection_rule
axis_priority = [G3, PHASE, G1]
stage1_screen = {
  score_source: F1_ONLY,
  screen: target별 F1의 첫 30 complete operational days,
  discovery: target별 F1의 나머지 complete operational days,
  minimum_discovery_days: 30,
  insufficient_f1_policy: INTEGRITY_ONLY
}
```

Screen/discovery timestamp 범위는 label 값을 읽기 전에 row calendar에서
생성하고 cycle contract에 명시적으로 저장한다. F1 complete day가 60일
미만이면 score-based reject를 비활성화하고 integrity/key/non-finite/capacity/
volume 검사만 수행한다. Screen 결과는 F1 discovery metric이나 promotion
metric에 합산하지 않는다. Canonical·Recent는 policy freeze 이후 stability
guard에서만 연다.

- [ ] **Step 8: Cycle 0 실행**

Run:

```bash
uv run --extra portfolio python initialize_portfolio_cycle.py \
  --blueprint configs/portfolio_cycle1_blueprint.json \
  --data-root /config/workspace/SeaWind/open \
  --local-artifact-root /config/workspace/SeaWind \
  --gate-calibration reports/portfolio/calibration_v1/gate_calibration.json \
  --output-root reports/portfolio/cycle_001
```

Expected: frozen cycle contract, parent candidate policy, authorized context,
restricted labels, F1/F2/F3 batch skeleton 생성. Team artifact 경로를 요구하지
않는다.

- [ ] **Step 9: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_parents.py \
  tests/test_portfolio_protocols.py \
  tests/test_initialize_portfolio_cycle.py -q
```

Expected: all tests pass.

- [ ] **Step 10: 커밋**

```bash
git add src/seawind_portfolio/parents.py src/seawind_portfolio/protocols.py \
  initialize_portfolio_cycle.py configs/portfolio_cycle1_blueprint.json \
  configs/portfolio_protocol_schema_v1.json \
  tests/test_portfolio_parents.py tests/test_portfolio_protocols.py \
  tests/test_initialize_portfolio_cycle.py
git commit -m "feat: initialize reconstructed portfolio parent"
```

---

### Task 8: Candidate Policy seal과 순수 governance guard 구현

**Files:**

- Create: `src/seawind_portfolio/policies.py`
- Create: `src/seawind_portfolio/decisions.py`
- Create: `src/seawind_portfolio/refit.py`
- Create: `src/seawind_portfolio/replay.py`
- Create: `src/seawind_portfolio/submissions.py`
- Test: `tests/test_portfolio_policies.py`
- Test: `tests/test_portfolio_decisions.py`
- Test: `tests/test_portfolio_refit.py`
- Test: `tests/test_portfolio_replay.py`
- Test: `tests/test_portfolio_submissions.py`

**Interfaces:**

```python
def seal_candidate_policy(parts: PolicyParts) -> CandidatePolicyRecord: ...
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
def assert_full_refit_parity(policy: CandidatePolicyRecord, refit: FullRefitManifest) -> None: ...
def assert_submission_parity(
    test_artifact: Path,
    submission: Path,
    sample_submission: Path,
) -> None: ...
```

- [ ] **Step 1: policy completeness test 작성**

Policy seal은 hypothesis contract의
`required_artifact_roles[hypothesis_id]`를 읽는다.

- G3 `MEAN_17_42_73`: seed aggregate 필수
- Phase `NONE`: seed aggregate 불필요
- G1 `PROVIDER_FROZEN_AGGREGATE | NONE`: provider contract가 요구할 때만 필수

각 contract가 요구하는 F2, F3, Canonical, Recent, diagnostics, identity,
replay artifact가 같은 frozen policy hash를 공유하지 않거나 required role이
누락되면 seal을 실패시킨다. 모든 hypothesis에 aggregate seed를 일괄 요구하는
테스트는 두지 않는다.

- [ ] **Step 2: pre-leaderboard decision test 작성**

Pure authorization guard는 Stage 4 decision hash가 없으면
full refit·submission·leaderboard evidence를 거부한다. Foundation은
`DecisionRecord`를 계산하거나 쓰지 않고 Closeout에서 전달한 signed
decision을 검증한다. Leaderboard evidence가 decision input에 들어가면
검증을 실패시킨다.

- [ ] **Step 3: parent tie-break test 작성**

Nested promotion metric, dual selection delta, worst target delta, 단순성,
mean absolute correction, `G3 → phase → G1` 순서를 그대로 적용하는지
검사한다.

- [ ] **Step 4: full-refit parity test 작성**

Component, target scope, cap, seed aggregation, preprocessing, feature schema,
router level, phase ordering 중 하나라도 바뀌면 실패하는지 검사한다.

- [ ] **Step 5: execution-contract replay test 작성**

Data, code/config, environment lock, device class, deterministic flag가 모두 같을
때만 prediction/score exact hash를 요구하고, 하나라도 다르거나 algorithm이
non-deterministic이면 family별 frozen max-abs/score/correlation tolerance를
적용하는지 검사한다.

- [ ] **Step 6: submission row-order test 작성**

Sample submission과 row count, timestamp, target, order, value, clipping parity가
일치해야 manifest가 생성되는지 검사한다.

- [ ] **Step 7: 실패 확인**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_policies.py \
  tests/test_portfolio_decisions.py \
  tests/test_portfolio_refit.py \
  tests/test_portfolio_replay.py \
  tests/test_portfolio_submissions.py -q
```

Expected: imports fail.

- [ ] **Step 8: policy와 pure governance 함수 구현**

Nested evidence, gate input/outcome, role assignment, parent tie-break는 side
effect 없는 순수 함수로 구현한다. Registry write, Stage 4 decision record
생성, CLI orchestration은 구현하지 않는다. `manual_override=false`
validation과 더 보수적인 HOLD·REJECT만 허용하는 검사는 제공한다.

- [ ] **Step 9: replay·refit·submission guard 구현**

Full refit manifest는 `source_candidate_policy_id`, `source_decision_id`,
`frozen_policy_hash`를 필수로 한다. Submission manifest는
`test_prediction_artifact_id`, sample/submission key hash, value hash, CSV
SHA, builder code hash를 기록한다.

Replay manifest는 exact/tolerance mode 선택 근거, execution contract fields,
family tolerance ID와 audit result를 기록한다.

- [ ] **Step 10: 테스트 통과**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_policies.py \
  tests/test_portfolio_decisions.py \
  tests/test_portfolio_refit.py \
  tests/test_portfolio_replay.py \
  tests/test_portfolio_submissions.py -q
```

Expected: all tests pass.

- [ ] **Step 11: 커밋**

```bash
git add src/seawind_portfolio \
  tests/test_portfolio_policies.py tests/test_portfolio_decisions.py \
  tests/test_portfolio_refit.py tests/test_portfolio_replay.py \
  tests/test_portfolio_submissions.py
git commit -m "feat: add portfolio governance guards"
```

---

### Task 9: Synthetic end-to-end cycle과 기반 회귀 검증

**Files:**

- Create: `tests/test_portfolio_cycle_integration.py`
- Create: `docs/portfolio_cycle_operator_guide.md`
- Modify: `.gitignore`

- [ ] **Step 1: synthetic F1→F2→F3 integration test 작성**

두 individual policy, 하나의 `NOT_ELIGIBLE` policy, P4 combination, parent
control을 사용해 slot registration/binding, batch seal, F2 label access,
F3 release, pure gate calculation, policy seal·full-refit parity guard까지
통과시킨다. Stage 4 decision CLI는 Cycle 1 Closeout 통합 테스트에서만 실행한다.

- [ ] **Step 2: tamper scenarios 추가**

다음 변조가 각각 실패해야 한다.

1. F3 metric 조기 접근
2. authorized capacity 교체
3. prediction file만 교체
4. F2 artifact와 F3 artifact의 policy hash 불일치
5. DECIDED 뒤 gate artifact 수정
6. submission row reorder

- [ ] **Step 3: runtime artifact ignore 추가**

`.gitignore`에 다음을 추가한다.

```gitignore
reports/portfolio/
```

- [ ] **Step 4: 신규 테스트 실행**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_contracts.py \
  tests/test_portfolio_hashing.py \
  tests/test_portfolio_predictions.py \
  tests/test_portfolio_context.py \
  tests/test_portfolio_scoring.py \
  tests/test_portfolio_migration.py \
  tests/test_portfolio_registry.py \
  tests/test_portfolio_state.py \
  tests/test_portfolio_embargo.py \
  tests/test_portfolio_batches.py \
  tests/test_portfolio_calibration.py \
  tests/test_portfolio_gates.py \
  tests/test_portfolio_parents.py \
  tests/test_portfolio_protocols.py \
  tests/test_initialize_portfolio_cycle.py \
  tests/test_portfolio_policies.py \
  tests/test_portfolio_decisions.py \
  tests/test_portfolio_refit.py \
  tests/test_portfolio_replay.py \
  tests/test_portfolio_submissions.py \
  tests/test_portfolio_cycle_integration.py -q
```

Expected: all tests pass.

- [ ] **Step 5: 기존 scorer·fold 회귀 테스트 실행**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_metrics_gbdt_v5.py \
  tests/test_gbdt_v9.py \
  tests/test_train_gbdt_v9.py \
  tests/test_evaluate_gbdt_v9.py -q
```

Expected: all tests pass.

- [ ] **Step 6: operator guide 작성**

Role별 실행 명령, mount 가능한 path, batch close 순서, failure recovery,
Stage 4 이전/이후 금지 행동을 문서화한다.

- [ ] **Step 7: 최종 검증**

Run:

```bash
uv run --extra portfolio python -m compileall src/seawind_portfolio
git diff --check
git status --short
```

Expected: compile success, whitespace error 없음, 의도한 source/config/test/doc만
변경.

- [ ] **Step 8: 커밋**

```bash
git add .gitignore docs/portfolio_cycle_operator_guide.md \
  tests/test_portfolio_cycle_integration.py
git commit -m "test: verify portfolio cycle foundation"
```

---

## Foundation Exit Gate

다음을 모두 만족해야 Tier 1 F1 prediction을 생성한다.

1. Gate calibration artifact가 sealed 상태다.
2. Cycle contract와 parent policy hash가 고정됐다.
3. Authorized context와 restricted labels의 row key가 일치한다.
4. Trainer가 signed manifest 밖의 restricted label을 읽지 못하고 Prediction
   Writer가 label column을 출력하지 않는다.
5. F1/F2/F3 evaluation batch skeleton과 expected prediction slot 규칙이 등록됐다.
6. Parent가 `EXACT_IMPORTED`, `RECONSTRUCTED_EXACT_POLICY`,
   `RECONSTRUCTED_APPROXIMATION` 중 정확한 lineage type으로 등록됐다.
7. Synthetic cycle, scorer parity, migration parity, decision immutability test가
   통과했다.
8. Official key와 운영일 mapping parity가 확인됐다. 01:00 경계가 맞으면
   `KST_0100_TO_NEXT_0000_V1`을 봉인하고, 맞지 않으면 official key에 맞는 새
   operational-day schema와 Phase contract를 먼저 승인한 뒤에만 Phase F1을
   연다.
