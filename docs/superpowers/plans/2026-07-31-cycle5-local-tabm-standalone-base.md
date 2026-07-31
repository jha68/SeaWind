# Cycle 5 Local TabM Standalone Base Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 팀원 prediction·checkpoint 없이 현재 저장소 코드와 로컬 원본 데이터만으로 G1 TabM standalone base를 학습하고, Cycle 4 승인 policy를 exact parent로 삼아 F1→F2→F3→dual stability→Stage 4 순서로 평가한다.

**Architecture:** Cycle 4의 sealed F1/F2/F3 prediction과 locked full-refit test prediction을 하나의 signed exact parent package로 묶는다. TabM은 label-free feature context와 stage별 authorized training label만 소비하며, validation prediction은 label 없이 batch 전체를 seal한 뒤 evaluator가 restricted label을 결합한다. Cycle 5는 standalone base 한 축만 실행하고 blend weight 탐색은 하지 않는다.

**Tech Stack:** Python 3.12, pandas, NumPy, PyArrow, PyTorch 2.7.1, tabm 0.0.3, BARAM A100 GPU runner, pytest, 기존 `seawind_portfolio` registry/scorer/batch/gate 모듈.

## Global Constraints

- Hypothesis ID는 `T3_A_LOCAL_TABM_STANDALONE_BASE`, lineage ID는 `LOCAL_TABM_SPATIAL_G1_STANDALONE_V1`이다.
- `/config/gpu/results/hajunseo_*`의 OOF, checkpoint, prediction, model을 읽지 않는다.
- 원본 데이터는 `/config/workspace/SeaWind/open`에서 읽되 prediction artifact는 현재 worktree 아래에만 쓴다.
- Cycle 5 parent는 `P1_candidate_8dedee8bc34a`의 exact sealed OOF와 locked full-refit test prediction이다.
- V9.3 public submission은 immutable benchmark이며 Cycle 5 parent prediction으로 사용하지 않는다.
- Target scope는 G1만이며 G2/G3 prediction은 Cycle 4 parent와 exact identity다.
- Model family는 standalone base다. bounded correction, residual target, parent feature, blend weight를 사용하지 않는다.
- Feature family는 raw `spatial_full` 1,323개에서 F1 outer-train 전체가 non-finite인 사전 동결 3개 열을 제외한 1,320개 value feature와 F1 prehistory에서 확인된 40개 missing-indicator allowlist다.
- Architecture는 `TabM(k=16, n_blocks=2, d_block=256, dropout=0.1)` 하나만 허용한다.
- Loss weighting은 generation alpha `2.25`, optimizer는 AdamW(`lr=0.001`, `weight_decay=0.0001`)다.
- Full-training runtime contract는 BARAM GPU runner의 physical GPU 1, logical `cuda`, deterministic algorithms true, TF32 false, BF16 mixed precision true다.
- BARAM GPU lock 또는 availability 검사가 실패하면 full training을 CPU로 자동 fallback하지 않는다. 로컬 CPU는 unit test와 작은 fixture replay에만 사용한다.
- Seed contract는 `DETERMINISTIC_SEED_42`다. best-seed 선택과 seed grid를 금지한다.
- Epoch selection은 outer-train의 마지막 60일을 사용한 single-window official score다. `max_epochs=80`, `min_epochs=10`, `patience=12`, batch 512, gradient clip 1.0이다.
- Stage 1 score screen은 G1 F1의 첫 30개 complete operational day만 사용하고, discovery는 나머지 F1만 사용한다.
- F2/F3 prediction artifact에는 `actual`, `is_official`, `residual`, `abs_error`, `error_rate`를 넣지 않는다.
- Capacity는 `inference_context/authorized`, actual/is_official은 `evaluation_labels/restricted`가 source of truth다.
- F2/F3 metric은 evaluation batch 전체가 terminal 상태가 되기 전에 공개하지 않는다.
- F2 release 뒤에만 F1+F2 label access manifest를 발급하고 F3 contract를 봉인한다.
- Nested mean은 `0.5 * F2_delta + 0.5 * F3_delta`이며 pooled-row 점수로 대체하지 않는다.
- Canonical/Recent는 정책 동결 후 stability guard이며 독립 confirmation 수를 늘리는 근거로 사용하지 않는다.
- F3 결과를 보고 architecture, feature, epoch rule, seed, target scope를 변경하지 않는다.
- 10%·20%·30% graft는 selection-ineligible diagnostic artifact다. Cycle 5에서 blend candidate를 승격시키지 않는다.
- Stage 4 machine decision과 decision hash는 leaderboard 정보 없이 생성한다.
- Public score는 champion registry와 다음 cycle backlog 우선순위에만 사용한다.

---

## File Structure

- `src/seawind_portfolio/cycle_parent_package.py`: 이전 cycle의 sealed OOF/test를 exact parent package로 조립하고 provenance/hash parity를 검증한다.
- `src/seawind_portfolio/tabm_base_contract.py`: Cycle 5 TabM frozen config, forbidden source, stage/seed/device 계약을 검증한다.
- `src/seawind_portfolio/tabm_base_features.py`: timestamp-only raw input으로 label-free feature context를 만들고 authorized label을 stage cutoff에 맞춰 결합한다.
- `src/seawind_portfolio/tabm_base_training.py`: BARAM CUDA deterministic TabM 학습, strictly-prior epoch selection, label-free prediction과 checkpoint manifest를 생성한다.
- `src/seawind_portfolio/tabm_base_evaluation.py`: G1 standalone prediction을 full parent policy에 graft하고 base/diversity diagnostics를 계산한다.
- `build_cycle_parent_package.py`: exact Cycle 4 parent package CLI.
- `build_portfolio_tabm_feature_context.py`: label-free train/test feature context CLI.
- `run_portfolio_tabm_base_stage.py`: F1/F2/F3 또는 full-refit training CLI.
- `seal_portfolio_tabm_base_stage.py`: stage batch slot과 label-free prediction을 seal하는 CLI.
- `evaluate_portfolio_tabm_base_stage.py`: sealed batch와 restricted label을 평가하는 CLI.
- `build_portfolio_cycle5_decision.py`: dual audit와 frozen gate matrix를 이용한 Stage 4 decision CLI.
- `configs/portfolio_t3_local_tabm_standalone_v1.json`: hypothesis frozen contract.
- `configs/portfolio_cycle5_blueprint.json`: inherited-cycle parent, gate, stage, selection contract.
- `tests/test_portfolio_cycle_parent_package.py`: exact parent package coverage/hash/provenance tests.
- `tests/test_portfolio_tabm_base_contract.py`: frozen TabM config와 forbidden source tests.
- `tests/test_portfolio_tabm_base_features.py`: label embargo, key coverage, chronology tests.
- `tests/test_portfolio_tabm_base_training.py`: CPU determinism, epoch selection, label-free schema tests.
- `tests/test_portfolio_tabm_base_evaluation.py`: exact identity, standalone graft, diagnostic-only blend tests.
- `tests/test_portfolio_cycle5_integration.py`: F1/F2/F3 batch barrier와 Stage 4 decision end-to-end tests.

---

### Task 1: Build an exact Cycle 4 parent package

**Files:**
- Create: `src/seawind_portfolio/cycle_parent_package.py`
- Create: `build_cycle_parent_package.py`
- Create: `tests/test_portfolio_cycle_parent_package.py`

**Interfaces:**
- Consumes: `tuple[Path, ...]` nested sealed OOF files, locked test prediction, approved policy JSON, Stage 4 decision JSON, full-refit manifest/audit JSON.
- Produces: `build_exact_parent_package(request: CycleParentPackageRequest) -> CycleParentPackageResult`.

- [ ] **Step 1: Write the failing exact-coverage and provenance tests**

```python
def test_cycle_parent_package_concatenates_f1_f2_f3_without_fill(tmp_path):
    result = build_exact_parent_package(parent_request(tmp_path))
    oof = pd.read_parquet(result.oof_path)
    assert set(oof["fold_id"]) == {"G12-F1", "G12-F2", "G12-F3", "G3-F1", "G3-F2", "G3-F3"}
    assert not oof.duplicated(["target", "fold_id", "forecast_kst_dtm"]).any()
    assert result.manifest["source_candidate_policy_id"] == "P1_candidate_8dedee8bc34a"
    assert result.manifest["signed"] is True


def test_cycle_parent_package_rejects_nonapproved_or_tampered_source(tmp_path):
    request = parent_request(tmp_path)
    request = replace(request, expected_policy_id="different")
    with pytest.raises(ValueError, match="approved policy"):
        build_exact_parent_package(request)
```

- [ ] **Step 2: Run tests and verify RED**

Run: `uv run --extra portfolio pytest -q tests/test_portfolio_cycle_parent_package.py`

Expected: FAIL because `seawind_portfolio.cycle_parent_package` does not exist.

- [ ] **Step 3: Implement package assembly and canonical hashes**

The implementation must:

1. require `decision_outcome == CYCLE_APPROVED`;
2. require `next_parent_policy_id == source_candidate_policy_id`;
3. require `full_refit_manifest.source_candidate_policy_id` parity;
4. concatenate only the three declared nested artifacts;
5. rename `final_prediction` to `prediction` while preserving label-free keys;
6. compare exact keys with `expected_nested_keys`;
7. normalize test `final_prediction` to `prediction`;
8. write `oof_predictions.parquet`, `test_predictions.parquet`, `code_config_lock.json`, `manifest.json`;
9. record file SHA-256 and canonical content hash separately.

- [ ] **Step 4: Run focused tests and create Cycle 5 package**

Run:

```bash
uv run --extra portfolio pytest -q tests/test_portfolio_cycle_parent_package.py
uv run --extra portfolio python build_cycle_parent_package.py \
  --cycle4-root reports/portfolio/cycle_004 \
  --output-root reports/portfolio/cycle_005/parent_package \
  --data-root /config/workspace/SeaWind/open
```

Expected: tests PASS and manifest reports exact full nested coverage.

- [ ] **Step 5: Commit**

```bash
git add src/seawind_portfolio/cycle_parent_package.py build_cycle_parent_package.py tests/test_portfolio_cycle_parent_package.py
git commit -m "feat: package exact cycle 4 parent"
```

### Task 2: Freeze and initialize the Cycle 5 contract

**Files:**
- Create: `src/seawind_portfolio/tabm_base_contract.py`
- Create: `configs/portfolio_t3_local_tabm_standalone_v1.json`
- Create: `configs/portfolio_cycle5_blueprint.json`
- Create: `tests/test_portfolio_tabm_base_contract.py`
- Modify: `tests/test_initialize_portfolio_inherited_cycle.py`

**Interfaces:**
- Consumes: `Path` JSON contract.
- Produces: `load_tabm_base_config(path: Path) -> TabMBaseConfig`, `validate_tabm_source_paths(paths: Iterable[Path]) -> None`.

- [ ] **Step 1: Write frozen-contract tests**

```python
def test_cycle5_tabm_contract_is_single_baram_gpu_standalone_policy():
    config = load_tabm_base_config(CONFIG)
    assert config.hypothesis_id == "T3_A_LOCAL_TABM_STANDALONE_BASE"
    assert config.target_scope == ("kpx_group_1",)
    assert config.feature_family == "spatial_full"
    assert config.missing_indicator_count == 40
    assert (config.k, config.n_blocks, config.d_block) == (16, 2, 256)
    assert config.seeds == (42,)
    assert config.execution_backend == "BARAM_GPU_RUNNER"
    assert config.device == "cuda"
    assert config.gpu_id == 1
    assert config.parent_as_feature is False
    assert config.residual_target is False
    assert config.blend_weight is None


def test_cycle5_contract_rejects_team_artifact_and_parameter_grid(tmp_path):
    payload = json.loads(CONFIG.read_text())
    payload["training"]["source_paths"] = ["/config/gpu/results/hajunseo_tabm/model.pt"]
    payload["model"]["d_block"] = [128, 256]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_tabm_base_config(path)
```

- [ ] **Step 2: Run tests and verify RED**

Run: `uv run --extra portfolio --extra tabm pytest -q tests/test_portfolio_tabm_base_contract.py`

Expected: FAIL because contract loader does not exist.

- [ ] **Step 3: Implement exact-key config validation and write the frozen JSON**

The JSON must contain the exact values from Global Constraints, the 40-name missing-indicator allowlist discovered solely from pre-F1 rows, `required_artifact_roles`, `training_label_access_policy`, `diagnostic_graft_weights=[0.1,0.2,0.3]`, and `diagnostic_grafts_selection_eligible=false`.

- [ ] **Step 4: Initialize inherited Cycle 5**

Run:

```bash
uv run --extra portfolio pytest -q \
  tests/test_portfolio_tabm_base_contract.py \
  tests/test_initialize_portfolio_inherited_cycle.py
uv run --extra portfolio python initialize_portfolio_inherited_cycle.py \
  --blueprint configs/portfolio_cycle5_blueprint.json \
  --gate-calibration reports/portfolio/calibration_v1/gate_calibration.json \
  --previous-cycle-close reports/portfolio/cycle_004/cycle_close_record.json \
  --output-root reports/portfolio/cycle_005 \
  --data-root /config/workspace/SeaWind/open \
  --local-artifact-root .
```

Expected: Cycle 5 registry is `CONTRACT_FROZEN`, parent lineage is `EXACT_IMPORTED`, and F1/F2/F3 batches contain parent plus the appropriate candidate prediction slot.

- [ ] **Step 5: Commit**

```bash
git add src/seawind_portfolio/tabm_base_contract.py configs/portfolio_t3_local_tabm_standalone_v1.json configs/portfolio_cycle5_blueprint.json tests/test_portfolio_tabm_base_contract.py tests/test_initialize_portfolio_inherited_cycle.py
git commit -m "feat: freeze cycle 5 local TabM contract"
```

### Task 3: Build a label-free feature context and stage label access

**Files:**
- Create: `src/seawind_portfolio/tabm_base_features.py`
- Create: `build_portfolio_tabm_feature_context.py`
- Create: `tests/test_portfolio_tabm_base_features.py`

**Interfaces:**
- Produces: `build_label_free_feature_context(data_root: Path, config: TabMBaseConfig) -> TabMFeatureContext`.
- Produces: `join_authorized_training_labels(context: pd.DataFrame, labels: pd.DataFrame, stage: str, cutoff: pd.Timestamp) -> TabMTrainingFrame`.

- [ ] **Step 1: Write label-embargo and chronology tests**

```python
def test_feature_builder_reads_timestamp_only_and_never_emits_targets(monkeypatch):
    seen_usecols = []
    monkeypatch.setattr(module, "read_train_keys", recording_reader(seen_usecols))
    context = build_label_free_feature_context(DATA, CONFIG)
    assert seen_usecols == [("kst_dtm",)]
    assert not {"actual", "is_official", *TARGET_COLS}.intersection(context.train.columns)


def test_stage_join_rejects_label_at_or_after_cutoff():
    with pytest.raises(ValueError, match="strictly prior"):
        join_authorized_training_labels(context(), labels_with_future_row(), "F2", F2_START)
```

- [ ] **Step 2: Run tests and verify RED**

Run: `uv run --extra portfolio --extra tabm pytest -q tests/test_portfolio_tabm_base_features.py`

Expected: FAIL because feature context module does not exist.

- [ ] **Step 3: Implement context construction**

Read `train_labels.csv` with `usecols=["kst_dtm"]` only. Reuse the existing weather/spatial feature functions with a key-only train frame; do not import target values. Persist:

- train keys and 1,320 value features;
- test keys and the identical ordered schema;
- schema hash, input manifest hash, NWP availability policy hash;
- F1-prehistory 40-feature missing indicator allowlist;
- no target, label, official-mask, residual, or score column.

- [ ] **Step 4: Add signed stage label manifests**

F1 training labels are strictly before `2023-01-01 00:00 KST`. F2 labels may include F1 only after F1 batch release. F3 labels may include F1+F2 only after F2 batch release. Each manifest records allowed target, cutoff, row-key hash, label content hash, source batch release hash, and forbidden fold.

- [ ] **Step 5: Run focused tests and materialize the context**

Run:

```bash
uv run --extra portfolio --extra tabm pytest -q tests/test_portfolio_tabm_base_features.py
uv run --extra portfolio --extra tabm python build_portfolio_tabm_feature_context.py \
  --config configs/portfolio_t3_local_tabm_standalone_v1.json \
  --data-root /config/workspace/SeaWind/open \
  --cycle-root reports/portfolio/cycle_005 \
  --stage F1
```

Expected: schema hash is frozen, train/test contexts are finite after fitted preprocessing, and raw context contains no labels.

- [ ] **Step 6: Commit**

```bash
git add src/seawind_portfolio/tabm_base_features.py build_portfolio_tabm_feature_context.py tests/test_portfolio_tabm_base_features.py
git commit -m "feat: build embargoed TabM feature context"
```

### Task 4: Implement deterministic BARAM CUDA TabM stage training

**Files:**
- Create: `src/seawind_portfolio/tabm_base_training.py`
- Create: `run_portfolio_tabm_base_stage.py`
- Create: `tests/test_portfolio_tabm_base_training.py`

**Interfaces:**
- Produces: `train_tabm_stage(request: TabMStageRequest) -> TabMStageResult`.
- Prediction schema: `protocol_id,target,fold_id,forecast_kst_dtm,model_raw_prediction,preclip_prediction,final_prediction,clipping_delta,fallback_reason`.

- [ ] **Step 1: Write CPU, determinism, and label-free schema tests**

```python
def test_stage_prediction_is_label_free_and_capacity_clipped():
    result = train_tiny_stage(seed=42, device="cpu")
    assert not {"actual", "is_official", "residual", "abs_error"}.intersection(result.prediction)
    assert result.prediction["final_prediction"].between(0.0, result.capacity).all()
    assert np.allclose(result.prediction["preclip_prediction"], result.prediction["model_raw_prediction"])


def test_same_execution_contract_replays_exactly():
    first = train_tiny_stage(seed=42, device="cpu")
    second = train_tiny_stage(seed=42, device="cpu")
    pd.testing.assert_frame_equal(first.prediction, second.prediction)
```

- [ ] **Step 2: Run tests and verify RED**

Run: `uv run --extra portfolio --extra tabm pytest -q tests/test_portfolio_tabm_base_training.py`

Expected: FAIL because stage trainer does not exist. Tiny unit fixtures use CPU; production config remains BARAM CUDA-only.

- [ ] **Step 3: Implement CPU TabM and epoch selection**

Use the request device but require production config to resolve to logical `cuda` under the BARAM runner's `CUDA_VISIBLE_DEVICES=1`. Freeze deterministic algorithms, TF32 false, BF16 true, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and a seeded `torch.Generator`. Full-batch ordering is generated only from seed 42. Apply single-window early stopping and refit on all authorized outer-train rows for the selected effective epoch count. Save physical GPU ID, logical device, CUDA/cuDNN/library lock, library raw epoch, effective epoch count, preprocessor, checkpoint, training history, feature schema hash, environment lock, and prediction canonical content hash.

- [ ] **Step 4: Run focused tests**

Run: `uv run --extra portfolio --extra tabm pytest -q tests/test_portfolio_tabm_base_training.py`

Expected: PASS, including exact deterministic replay on the tiny fixture.

- [ ] **Step 5: Execute F1 without releasing metrics**

Run:

```bash
scripts/gpu/gpu-push
scripts/gpu/gpu-run --run-id hajunseo_cycle5_tabm_f1_s42_20260731 -- \
  python run_portfolio_tabm_base_stage.py \
    --cycle-root reports/portfolio/cycle_005 \
    --config configs/portfolio_t3_local_tabm_standalone_v1.json \
    --stage F1
```

Expected: BARAM GPU lock is acquired, F1 candidate prediction is written under the remote run output, contains no label columns, and no metric is released. Pull and hash-verify the registered artifacts before local sealing.

- [ ] **Step 6: Commit**

```bash
git add src/seawind_portfolio/tabm_base_training.py run_portfolio_tabm_base_stage.py tests/test_portfolio_tabm_base_training.py
git commit -m "feat: train deterministic local TabM base"
```

### Task 5: Seal and evaluate F1, then conditionally run F2/F3

**Files:**
- Create: `src/seawind_portfolio/tabm_base_evaluation.py`
- Create: `seal_portfolio_tabm_base_stage.py`
- Create: `evaluate_portfolio_tabm_base_stage.py`
- Create: `tests/test_portfolio_tabm_base_evaluation.py`
- Create: `tests/test_portfolio_cycle5_integration.py`

**Interfaces:**
- Produces: `compose_tabm_base_policy(parent, tabm, context, target_scope) -> pd.DataFrame`.
- Produces: `evaluate_tabm_base_policy(candidate, parent, labels, calibration) -> TabMBaseEvidence`.

- [ ] **Step 1: Write identity and batch-barrier tests**

```python
def test_tabm_base_replaces_only_g1_and_preserves_g2_g3_exactly():
    candidate = compose_tabm_base_policy(parent(), tabm_g1(), context(), ("kpx_group_1",))
    assert candidate.loc[candidate.target.eq("kpx_group_1"), "final_prediction"].equals(tabm_values())
    pd.testing.assert_series_equal(
        candidate.loc[~candidate.target.eq("kpx_group_1"), "final_prediction"],
        parent().loc[~parent().target.eq("kpx_group_1"), "final_prediction"],
        check_names=False,
    )


def test_metrics_cannot_release_until_parent_and_candidate_slots_terminal():
    batch = f1_batch_with_only_candidate_sealed()
    with pytest.raises(ValueError, match="batch"):
        release_tabm_metrics(batch)
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
uv run --extra portfolio --extra tabm pytest -q \
  tests/test_portfolio_tabm_base_evaluation.py \
  tests/test_portfolio_cycle5_integration.py
```

Expected: FAIL because evaluation module and CLIs do not exist.

- [ ] **Step 3: Implement full-policy composition and diagnostics**

Compute standalone total/1-nMAE/FiCR, prediction and residual Pearson/Spearman correlation, target/month deltas, eligible worst cohort, class-transition migration, row/capacity/actual mass, base volume audit, and 10%/20%/30% diagnostic graft gain. Mark all graft artifacts `selection_eligible=false`.

- [ ] **Step 4: Seal and release F1 as one batch**

Run:

```bash
uv run --extra portfolio python seal_portfolio_tabm_base_stage.py \
  --cycle-root reports/portfolio/cycle_005 --stage F1
uv run --extra portfolio python evaluate_portfolio_tabm_base_stage.py \
  --cycle-root reports/portfolio/cycle_005 --stage F1
```

Expected: screen and discovery metrics release only after both parent and candidate slots are terminal.

- [ ] **Step 5: Apply the frozen F1 survivor rule**

Reject on integrity failure, screen material regression, or discovery direction failure. If no survivor, mark F2/F3 policy `NOT_ELIGIBLE`, close Cycle 5 with no parent change, and skip Steps 6–8. If survivor exists, freeze exactly this policy and continue.

- [ ] **Step 6: Run F2 after F1 release**

Issue the F2 training-label manifest, train the same policy, seal the whole F2 batch, and release F2 metrics. Do not change any model or preprocessing field.

- [ ] **Step 7: Run F3 after F2 release**

Issue the signed F3 label-access manifest only after F2 release, freeze the F3 execution contract, train the same policy, seal the F3 batch, and release metrics.

- [ ] **Step 8: Run dual stability**

Generate Canonical/Recent predictions with the same frozen training procedure and stage-appropriate prior cutoffs. Seal both stability batches before release. Other weights remain diagnostic-only and cannot enter the candidate policy manifest.

- [ ] **Step 9: Run focused and full portfolio tests**

Run:

```bash
uv run --extra portfolio --extra tabm pytest -q \
  tests/test_portfolio_tabm_base_evaluation.py \
  tests/test_portfolio_cycle5_integration.py
uv run --extra portfolio pytest -q tests/test_portfolio_*.py
```

Expected: all tests PASS.

- [ ] **Step 10: Commit**

```bash
git add src/seawind_portfolio/tabm_base_evaluation.py seal_portfolio_tabm_base_stage.py evaluate_portfolio_tabm_base_stage.py tests/test_portfolio_tabm_base_evaluation.py tests/test_portfolio_cycle5_integration.py
git commit -m "feat: evaluate cycle 5 TabM base"
```

### Task 6: Seal Stage 4 decision and optionally full-refit

**Files:**
- Create: `build_portfolio_cycle5_decision.py`
- Modify: `full_refit_portfolio_cycle.py`
- Modify: `build_portfolio_submissions.py`
- Create: `tests/test_portfolio_cycle5_decision.py`

**Interfaces:**
- Consumes: sealed Candidate Policy manifest and released nested/dual evaluation artifacts.
- Produces: `cycle_005_stage4.json`, gate matrix, decision record, optional locked full-refit/test prediction/submission.

- [ ] **Step 1: Write machine-decision and immutability tests**

```python
def test_cycle5_decision_uses_no_leaderboard_fields():
    decision = build_cycle5_decision(frozen_evidence())
    assert decision["leaderboard_evidence_used"] is False
    assert decision["manual_override"] is False
    assert decision["promotion_sealed_before_leaderboard"] is True


def test_cycle5_full_refit_matches_frozen_tabm_contract():
    audit = audit_full_refit(frozen_policy(), full_refit_manifest())
    assert audit["feature_model_seed_preprocessing_scope_parity"] == "PASS"
```

- [ ] **Step 2: Run tests and verify RED**

Run: `uv run --extra portfolio --extra tabm pytest -q tests/test_portfolio_cycle5_decision.py`

Expected: FAIL because the Cycle 5 decision builder does not exist.

- [ ] **Step 3: Implement Candidate Policy and gate matrix**

The candidate policy requires F2, F3, Canonical, Recent, diagnostics, identity, and replay artifact roles; it does not require a seed aggregate for `DETERMINISTIC_SEED_42`. Build `BASE` gate evidence, calculate `nested_mean_delta`, apply dual direction/material guards, and write an automatic decision with no manual override.

- [ ] **Step 4: Seal decision before any submission**

Run:

```bash
uv run --extra portfolio --extra tabm python build_portfolio_cycle5_decision.py \
  --cycle-root reports/portfolio/cycle_005
```

Expected: decision input/gate/decision hashes are written and leaderboard evidence is absent.

- [ ] **Step 5: Conditionally full-refit**

Only for `CYCLE_APPROVED`, refit the exact feature, model, seed, preprocessing, epoch-selection procedure, and G1 scope on all authorized historical labels. Produce test G1 TabM values, preserve parent G2/G3 exactly, perform independent deterministic replay, and build submission row/value/capacity parity. Do not submit externally.

- [ ] **Step 6: Verify the complete cycle**

Run:

```bash
uv run --extra portfolio --extra tabm pytest -q
git status --short
```

Expected: all tests PASS; only intended source/config/test/report artifacts are modified or untracked.

- [ ] **Step 7: Commit**

```bash
git add build_portfolio_cycle5_decision.py full_refit_portfolio_cycle.py build_portfolio_submissions.py tests/test_portfolio_cycle5_decision.py
git commit -m "feat: seal cycle 5 TabM decision"
```

## Self-Review

- Spec coverage: exact inherited parent, team-artifact independence, BARAM A100 production runtime, label embargo, stage batch barrier, F1-only screen, F2→F3 signed access, nested/dual interpretation, base volume handling, diversity diagnostics, Stage 4-before-leaderboard, locked refit, and submission parity each map to a task.
- No placeholder implementation steps remain; conditional work has explicit terminal states.
- Type consistency: parent package, config, feature context, stage trainer, policy composition, evidence, and decision interfaces are defined once and reused under the same names.
- Scope boundary: Cycle 5 contains one standalone TabM base only. Any parent+TabM convex blend is deferred to a fresh cycle so Cycle 5 F3 is not reused for combination discovery.
