# GBDT V9.2 CatBoost·XGBoost External Fusion Transfer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** V9 C6 external feature package를 기존 CatBoost·XGBoost target별 contract에 원자적으로 추가하고, forward-held-out standalone 및 fixed-slot portfolio에서 재현 가능한 개선인지 검증한다.

**Architecture:** V3 composed Cat/XGB component를 새 adapter에서 먼저 replay해 family별 attribution 기준을 만든다. V9 native segment는 사용하지 않고 검증된 external segments와 fold-safe MOS 여섯 열만 각 incumbent native bundle 뒤에 붙인다. F1에서 family별 slot lambda를 고르고 F2에서 두 family를 검증한 뒤 pooled F1+F2로 family와 lambda 하나를 동결하여 F3 accept/reject와 한 번의 seed perturbation만 수행한다.

**Tech Stack:** Python 3.12, pandas, NumPy, CatBoost, XGBoost, scikit-learn, pytest, 기존 V3 rolling OOF/weighting/metric pipeline, V9 cutoff-safe feature/MOS builders

## Global Constraints

- 기준 설계: `docs/superpowers/specs/2026-07-20-gbdt-v92-cat-xgb-external-transfer-design.md`.
- 저장소 root: `/config/workspace/SeaWind`.
- OOF schema는 `rolling_3fold_v3_frozen`, fingerprint는 `62acf769342a531958e093fe9aa7a734e1b5d29e61827a1f10eca3f1ddfbe61d`다.
- Full anchor는 `gbdt_weighted_ensemble_v3`, Cat component는 `cat_group3_target_composed_v3`, XGB component는 `xgb_group3_target_composed_v3`다.
- V9 external allowlist hash `75764f15ec3ddb83a8626560c1ea30d1107777b200ddec5879e7f6f4a9f83381`, final schema hash `0b3dee660dd2b321db829dc274e516252ad1e2d6bcb32c1cd08217eb6323a548`, MOS contract hash `945a59206cbf110ea44d43e2366c61a3b073e0b2f45f71ec899855f7e86cc6a6`를 exact match한다.
- Added external columns는 G1/G2 148개, G3 187개다. Native columns는 family별 incumbent schema를 유지한다.
- Baseline seed는 42, confirm seed는 137이다. Alpha, objective, hyperparameter, backbone, training row, fold, clipping과 validation-weight semantics는 candidate 간 동일하다.
- Cat/XGB external candidates는 발전량을 직접 예측한다. Residual target, learned gate, conditional mixture는 사용하지 않는다.
- Lambda grid는 `{0.25, 0.50, 1.00}`이며 V3 weights는 고정한다. Renormalization과 Cat+XGB 동시 교체는 금지한다.
- F1은 discovery, F2는 family별 first validation, F3는 pooled F1+F2에서 고른 단일 family+lambda policy의 accept/reject다.
- Fold score 평균은 selection에 사용하지 않는다. Canonical row를 합쳐 official score를 재계산한다.
- V9 MOS OOF 값을 signature 검증 후 재사용하며 MOS auxiliary model을 다시 fit하지 않는다.
- 최대 pre-promotion budget은 forecast run ID 5개, generation outer fit 39회, MOS fit 0회다.
- KMA provenance 승인 전에는 test submission CSV와 `_submit.csv` suffix를 생성하지 않는다.
- Large models와 row-level parquet는 `reports/artifacts/` 아래 local-only로 유지한다. 요약 JSON/CSV/MD만 Git에 추가한다.
- 각 task는 RED → minimal GREEN → focused regression → 해당 task 파일만 commit 순서로 끝낸다.

---

## File Map

**Create:**

- `configs/gbdt_v92_contract.json` — gates, chronology, hashes, budgets, terminal states.
- `configs/gbdt_v92_candidate_catalog.json` — replay/external/conditional seed candidate IDs.
- `configs/gbdt_v92_family_manifest.json` — target별 incumbent source run, objective, backbone, alpha, artifact identity.
- `configs/gbdt_v92_portfolio_contract.json` — V3 component paths, target weights, lambda grid.
- `gbdt_v92.py` — immutable contracts, hashes, stage-access and ledger primitives.
- `features_gbdt_v92.py` — family-native bundle와 V9 external segment를 결합하는 adapter.
- `train_gbdt_v92.py` — Cat/XGB replay 및 direct external outer-fold trainer.
- `evaluate_gbdt_v92.py` — replay parity, standalone metrics, F1/F2 family selection.
- `compose_gbdt_v92.py` — fixed family-slot arithmetic, FiCR migration, portfolio gate.
- `confirm_gbdt_v92.py` — seed 137 selected-policy confirmation.
- `closeout_gbdt_v92.py` — budget/provenance/terminal reconciliation.
- `tests/test_gbdt_v92.py`
- `tests/test_features_gbdt_v92.py`
- `tests/test_train_gbdt_v92.py`
- `tests/test_evaluate_gbdt_v92.py`
- `tests/test_compose_gbdt_v92.py`
- `tests/test_closeout_gbdt_v92.py`
- `reports/gbdt_v92_external_family_transfer_report_ko.md` — execution 후 reader-facing report.

**Modify:**

- `report_results.py` — `gbdt_v92_external_family_transfer` dashboard loader.
- `tests/test_gbdt_v9_dashboard_scope.py` — V9.2 dashboard regression.
- `README.md`
- `docs/dashboard_usage.md`
- `scripts/colab_train.py`

**Generated at runtime:**

- `reports/analysis_runs/gbdt_v92_integrity_audit.json`
- `reports/analysis_runs/gbdt_v92_replay_parity.csv`
- `reports/analysis_runs/gbdt_v92_standalone_metrics.csv`
- `reports/analysis_runs/gbdt_v92_family_selection.json`
- `reports/analysis_runs/gbdt_v92_portfolio_metrics.csv`
- `reports/analysis_runs/gbdt_v92_ficr_migration.csv`
- `reports/analysis_runs/gbdt_v92_confirmation.json`
- `reports/analysis_runs/gbdt_v92_budget_reconciliation.json`
- `reports/analysis_runs/gbdt_v92_closeout.md`
- `reports/analysis_runs/gbdt_v92_closeout_manifest.json`
- `reports/artifacts/v92_*/`

---

### Task 1: Freeze contracts and teacher-blind reuse audit

**Files:**

- Create: `configs/gbdt_v92_contract.json`
- Create: `configs/gbdt_v92_candidate_catalog.json`
- Create: `configs/gbdt_v92_family_manifest.json`
- Create: `configs/gbdt_v92_portfolio_contract.json`
- Create: `gbdt_v92.py`
- Create: `tests/test_gbdt_v92.py`

**Interfaces:**

- `V92Contract`, `V92Candidate`, `FamilyTargetSpec`, `V92PortfolioContract` frozen dataclasses.
- `canonical_sha256(payload: Mapping[str, Any]) -> str`.
- `load_v92_contract(path: Path) -> V92Contract`.
- `load_v92_catalog(path: Path, contract: V92Contract) -> tuple[V92Candidate, ...]`.
- `load_family_manifest(path: Path, contract: V92Contract) -> Mapping[str, Mapping[str, FamilyTargetSpec]]`.
- `reserve_fit(ledger: Path, run_id: str, family: str, target: str, fold_id: str, seed: int) -> str`.
- `complete_fit(ledger: Path, reservation_id: str, artifact_signature: str) -> None`.

- [ ] **Step 1: Write failing catalog and family-contract tests**

```python
def test_v92_catalog_is_exact() -> None:
    contract = load_v92_contract(Path("configs/gbdt_v92_contract.json"))
    catalog = load_v92_catalog(
        Path("configs/gbdt_v92_candidate_catalog.json"), contract
    )
    assert [candidate.run_id for candidate in catalog] == [
        "v92_cat_native_replay",
        "v92_xgb_native_replay",
        "v92_cat_full_fusion",
        "v92_xgb_full_fusion",
        "v92_cat_full_fusion_seed137",
        "v92_xgb_full_fusion_seed137",
    ]


def test_target_specific_incumbents_are_frozen() -> None:
    manifest = load_family_manifest(FAMILY_MANIFEST, CONTRACT)
    assert manifest["catboost"]["kpx_group_1"].source_run_id == "cat_g1_hardened_genw_a225_v3"
    assert manifest["catboost"]["kpx_group_3"].alpha == 2.75
    assert manifest["xgboost"]["kpx_group_2"].objective == "reg:absoluteerror"
```

Also test exact V9 hashes, lambda grid, target weights, unknown-key rejection, maximum 39 fits, maximum one seed-137 execution, no combined Cat+XGB policy, and submission authorization defaulting to false.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_gbdt_v92.py -q
```

Expected: missing module/config failures.

- [ ] **Step 3: Implement immutable loaders and execution ledger**

Freeze the replay, F1-opening, F1+F2-selection, promotion and confirmation thresholds from the design. Config self-hash excludes only `config_sha256`. `reserve_fit` uses an exclusive lock, rejects duplicate fit keys, counts discarded completed fits, and fails before exceeding the run/fit budgets.

- [ ] **Step 4: Run teacher-blind Phase 0 audit**

```bash
.venv/bin/python -m gbdt_v92 audit --root .
```

Expected:

```text
status=PASS
candidate_count=6
forecast_run_budget=5
outer_fit_budget=39
mos_fit_budget=0
```

The audit reads configs, artifact metadata and feature headers only. Access to target, actual, OOF metric or candidate-result columns fails.

- [ ] **Step 5: Run tests and commit**

```bash
.venv/bin/pytest tests/test_gbdt_v92.py -q
git add configs/gbdt_v92_contract.json configs/gbdt_v92_candidate_catalog.json configs/gbdt_v92_family_manifest.json configs/gbdt_v92_portfolio_contract.json gbdt_v92.py tests/test_gbdt_v92.py
git commit -m "feat: freeze V9.2 family transfer contracts"
```

---

### Task 2: Build immutable family-native plus V9 external bundles

**Files:**

- Create: `features_gbdt_v92.py`
- Create: `tests/test_features_gbdt_v92.py`
- Reuse: `features_gbdt_v9.py`
- Reuse: `mos_gbdt_v9.py`
- Reuse: `configs/gbdt_v9_final_feature_schema.json`

**Interfaces:**

- `ExternalSegment(target: str, frame: pd.DataFrame, columns: tuple[str, ...], schema_sha256: str)`.
- `load_v9_external_segment(root: Path, target: str, fold_id: str) -> ExternalSegment`.
- `build_v92_bundle(root: Path, family: str, target: str, fold_id: str, include_external: bool) -> FeatureBundle`.
- `family_bundle_fingerprint(bundle: FeatureBundle) -> str`.
- `assert_mos_oof_lineage(root: Path, target: str, fold_id: str) -> None`.

- [ ] **Step 1: Write failing scope and immutability tests**

```python
@pytest.mark.parametrize(
    ("target", "expected_added"),
    [
        ("kpx_group_1", 148),
        ("kpx_group_2", 148),
        ("kpx_group_3", 187),
    ],
)
def test_external_segment_has_exact_target_scope(
    target: str, expected_added: int
) -> None:
    segment = load_v9_external_segment(ROOT, target, "F1")
    assert len(segment.columns) == expected_added
    assert len(segment.columns) == len(set(segment.columns))
    if target != "kpx_group_3":
        assert not any("ecmwf" in column.lower() for column in segment.columns)


def test_external_build_does_not_mutate_native_parent() -> None:
    native = build_v92_bundle(ROOT, "catboost", "kpx_group_1", "F1", False)
    before = family_bundle_fingerprint(native)
    build_v92_bundle(ROOT, "catboost", "kpx_group_1", "F1", True)
    assert family_bundle_fingerprint(native) == before
```

Also test Cat G1 keeps hardened native schema, other target/family schemas stay incumbent-specific, external order matches V9, MOS columns are exactly six, row key/order parity is exact, NaN remains NaN, build order is invariant, and MOS signatures match the outer fold.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_features_gbdt_v92.py -q
```

Expected: missing module failures.

- [ ] **Step 3: Implement the external-only adapter**

Read the V9 schema definitions and materialize only `kma_compact`, `gefs`, `ecmwf_det`, `interaction` plus the six MOS columns. Reject V9 `native` segments. Append to a deep copy of the family-native frame after verifying no name collision and exact target scope.

- [ ] **Step 4: Enforce MOS lineage and cutoff integrity**

`assert_mos_oof_lineage` checks source allowlist hash, MOS contract hash, outer fold, target, training cutoff and prediction signature. A mismatch raises `V92IntegrityError` before model construction; it never triggers a MOS refit.

- [ ] **Step 5: Run tests and commit**

```bash
.venv/bin/pytest tests/test_features_gbdt_v92.py tests/test_features_gbdt_v9.py tests/test_mos_gbdt_v9.py -q
git add features_gbdt_v92.py tests/test_features_gbdt_v92.py
git commit -m "feat: adapt V9 external features for Cat and XGB"
```

---

### Task 3: Train and verify CatBoost/XGBoost native replays

**Files:**

- Create: `train_gbdt_v92.py`
- Create: `evaluate_gbdt_v92.py`
- Create: `tests/test_train_gbdt_v92.py`
- Create: `tests/test_evaluate_gbdt_v92.py`

**Interfaces:**

- `V92FoldArtifact(run_id, family, target, fold_id, seed, prediction_path, model_path, artifact_signature)`.
- `make_v92_model(spec: FamilyTargetSpec, seed: int) -> CatBoostRegressor | XGBRegressor`.
- `train_v92_fold(root: Path, run_id: str, target: str, fold_id: str, seed: int) -> V92FoldArtifact`.
- `train_v92_stage(root: Path, run_ids: Sequence[str], folds: Sequence[str]) -> tuple[V92FoldArtifact, ...]`.
- `evaluate_replay_parity(root: Path, run_id: str) -> pd.DataFrame`.

- [ ] **Step 1: Write failing model and parity tests**

```python
def test_models_inherit_incumbent_objectives() -> None:
    manifest = load_family_manifest(FAMILY_MANIFEST, CONTRACT)
    cat = make_v92_model(manifest["catboost"]["kpx_group_1"], seed=42)
    xgb = make_v92_model(manifest["xgboost"]["kpx_group_3"], seed=42)
    assert cat.get_param("loss_function") == "MAE"
    assert xgb.get_xgb_params()["objective"] == "reg:absoluteerror"
    assert xgb.get_xgb_params()["random_state"] == 42


def test_replay_fails_on_local_max_delta_even_with_high_correlation() -> None:
    incumbent, replay = parity_frames_with_localized_delta(0.021)
    result = replay_parity(incumbent, replay, CONTRACT.replay_gate)
    assert result["correlation"] > 0.999
    assert result["max_absolute_delta_capacity"] > 0.020
    assert result["status"] == "FAIL"
```

Also test Cat validation Pool and XGB `sample_weight_eval_set` receive the frozen validation weights, clipping is identical, OOF keys are unique, objective/alpha/backbone cannot be overridden, and unreserved fits cannot start.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py -q
```

Expected: missing trainer/evaluator failures.

- [ ] **Step 3: Implement paired trainer and artifact signatures**

Reuse V3 model, weighting, fold and metric functions. Run ID determines family and `include_external`; arbitrary feature flags are forbidden. Persist training-row fingerprint, feature-schema hash, runtime/library versions, objective, weight policy, best iteration, prediction SHA and model SHA.

- [ ] **Step 4: Implement replay parity and family closure**

Concatenate target/fold replay rows and compare them with the signed incumbent component. Output family/target/fold plus `ALL`. Any key/schema/training-fingerprint or replay-gate failure closes only that family; both failures produce `CLOSED_NATIVE_REPLAY_FAILED`.

- [ ] **Step 5: Run Phase 1 — two run IDs, 18 fits**

```bash
.venv/bin/python train_gbdt_v92.py --root . --run-ids v92_cat_native_replay v92_xgb_native_replay --folds F1 F2 F3 --seed 42
.venv/bin/python evaluate_gbdt_v92.py --root . --phase replay
```

Expected budget: forecast runs `2/5`, outer fits `18/39`, MOS fits `0/0`.

- [ ] **Step 6: Run tests and commit bounded outputs**

```bash
.venv/bin/pytest tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py tests/test_train_gbdt_v9.py -q
git add train_gbdt_v92.py evaluate_gbdt_v92.py tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py reports/analysis_runs/gbdt_v92_replay_parity.csv
git commit -m "feat: replay V9.2 Cat and XGB anchors"
```

---

### Task 4: Train external F1/F2 candidates and freeze family selection

**Files:**

- Modify: `train_gbdt_v92.py`
- Modify: `evaluate_gbdt_v92.py`
- Modify: `tests/test_train_gbdt_v92.py`
- Modify: `tests/test_evaluate_gbdt_v92.py`
- Generate: `reports/analysis_runs/gbdt_v92_standalone_metrics.csv`
- Generate: `reports/analysis_runs/gbdt_v92_family_selection.json`

**Interfaces:**

- `pooled_official_delta(anchor_rows: pd.DataFrame, candidate_rows: pd.DataFrame) -> Mapping[str, float]`.
- `select_lambda_from_history(family: str, history_rows: pd.DataFrame, stage: str, contract: V92Contract) -> float | None`.
- `freeze_f3_policy(history: pd.DataFrame, contract: V92Contract) -> Mapping[str, Any]`.
- `assert_stage_access(run_id: str, fold_id: str, selection: Mapping[str, Any]) -> None`.

- [ ] **Step 1: Write failing pooled-selection tests**

```python
def test_f2_lambda_uses_only_f1_rows() -> None:
    history = synthetic_policy_rows(f1_best_lambda=0.25, f2_best_lambda=1.0)
    assert select_lambda_from_history("catboost", history, "F2", CONTRACT) == 0.25


def test_f3_selection_is_one_family_and_one_lambda() -> None:
    history = synthetic_family_history(cat_delta=0.0004, xgb_delta=0.0007)
    policy = freeze_f3_policy(history, CONTRACT)
    assert policy["family"] == "xgboost"
    assert policy["lambda"] in {0.25, 0.5, 1.0}
    assert policy["allowed_f3_run_ids"] == ["v92_xgb_full_fusion"]
```

Also test pooled rows recompute FiCR, F1 fold-score averages cannot select, tie-break order is Total → FiCR → prediction movement → lambda → family ID, F2 cannot change F1 lambda, closed replay cannot train external, and nonselected F3 access fails.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py -q
```

Expected: missing stage-access and selection implementations.

- [ ] **Step 3: Train F1 external candidates — two run IDs, six fits**

```bash
.venv/bin/python train_gbdt_v92.py --root . --run-ids v92_cat_full_fusion v92_xgb_full_fusion --folds F1 --seed 42
.venv/bin/python evaluate_gbdt_v92.py --root . --phase f1-opening
```

The evaluator writes family-specific F2 access and lambda. If neither family opens, write `CLOSED_NO_F1_FAMILY` and stop forecast training.

- [ ] **Step 4: Train only F1-open families on F2 — zero to six fits**

```bash
.venv/bin/python train_gbdt_v92.py --root . --authorized-selection reports/analysis_runs/gbdt_v92_family_selection.json --folds F2 --seed 42
.venv/bin/python evaluate_gbdt_v92.py --root . --phase f2-selection
```

Write standalone external-minus-replay and fixed-slot metrics for each opened family, then select one F3 family+lambda using pooled F1+F2 rows. If none passes Design Section 10.2, write `CLOSED_NO_F2_FAMILY`.

- [ ] **Step 5: Add bounded diversity diagnostics**

Record external/native residual correlation, external-minus-native prediction spread, Cat/LGB and XGB/LGB correlation change, near-6/near-8 class disagreement, high-wind, source-disagreement top-decile and external-missing slices. They are descriptive and cannot override gates.

- [ ] **Step 6: Run tests and commit**

```bash
.venv/bin/pytest tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py -q
git add train_gbdt_v92.py evaluate_gbdt_v92.py tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py reports/analysis_runs/gbdt_v92_standalone_metrics.csv reports/analysis_runs/gbdt_v92_family_selection.json
git commit -m "feat: select V9.2 external family policy"
```

Maximum budget after Task 4: forecast runs `4/5`, outer fits `30/39`, MOS fits `0/0`.

---

### Task 5: Complete selected F3 and evaluate fixed-slot portfolio

**Files:**

- Create: `compose_gbdt_v92.py`
- Create: `tests/test_compose_gbdt_v92.py`
- Modify: `train_gbdt_v92.py`
- Modify: `evaluate_gbdt_v92.py`
- Generate: `reports/analysis_runs/gbdt_v92_portfolio_metrics.csv`
- Generate: `reports/analysis_runs/gbdt_v92_ficr_migration.csv`

**Interfaces:**

- `replace_family_slot(anchor: pd.DataFrame, incumbent: pd.DataFrame, external: pd.DataFrame, family: str, lambda_: float, contract: V92PortfolioContract) -> pd.DataFrame`.
- `evaluate_v92_portfolio(anchor: pd.DataFrame, candidate: pd.DataFrame, contract: V92Contract) -> Mapping[str, Any]`.
- `prequential_rows(f2_policy_rows: pd.DataFrame, f3_policy_rows: pd.DataFrame) -> pd.DataFrame`.
- `actual_weighted_migration(anchor: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame`.

- [ ] **Step 1: Write failing slot and guard tests**

```python
def test_cat_slot_replacement_preserves_other_components() -> None:
    result = replace_family_slot(
        portfolio_anchor(), cat_incumbent(), cat_external(),
        "catboost", 0.5, PORTFOLIO_CONTRACT,
    )
    expected = anchor_prediction() + 0.5 * cat_weight() * (
        cat_external_prediction() - cat_incumbent_prediction()
    )
    np.testing.assert_allclose(result["prediction"], expected)
    assert result.attrs["lgb_component_sha256"] == portfolio_anchor().attrs["lgb_component_sha256"]


def test_g2_december_ficr_regression_blocks_promotion() -> None:
    decision = evaluate_v92_portfolio(
        matched_anchor(), candidate_with_g2_december_ficr_delta(-0.0011), CONTRACT
    )
    assert decision["gates"]["g2_2023_12_ficr"] is False
    assert decision["terminal_state"] == "CLOSED_G2_2023_12_GUARD"
```

Also test exact target weights, lambda zero anchor parity, lambda one full single-slot replacement, no renormalization, clipping after arithmetic, matched keys, FiCR migration reconciliation, and stage-specific policy hashes in prequential rows.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_compose_gbdt_v92.py -q
```

Expected: missing composition functions.

- [ ] **Step 3: Train only the frozen F3 family — zero or three fits**

```bash
.venv/bin/python train_gbdt_v92.py --root . --authorized-selection reports/analysis_runs/gbdt_v92_family_selection.json --folds F3 --seed 42
```

Reject a second family, different lambda, feature hash, seed or output path.

- [ ] **Step 4: Compose stage policies and evaluate final OOF gate**

```bash
.venv/bin/python compose_gbdt_v92.py --root . --selection reports/analysis_runs/gbdt_v92_family_selection.json --write-metrics
```

Write F2 selected-policy, F3 frozen-policy and prequential F2+F3 metrics. Recompute from row-level predictions and include every target, six hard cohorts, the separate `g2_2023_12` FiCR guard and actual-weighted migration. Run a paired day-block bootstrap on prequential daily deltas and require its 95% lower bound to exceed `-0.0002`.

- [ ] **Step 5: Run tests and commit**

```bash
.venv/bin/pytest tests/test_compose_gbdt_v92.py tests/test_evaluate_gbdt_v92.py tests/test_compose_gbdt_v9.py -q
git add compose_gbdt_v92.py train_gbdt_v92.py evaluate_gbdt_v92.py tests/test_compose_gbdt_v92.py reports/analysis_runs/gbdt_v92_portfolio_metrics.csv reports/analysis_runs/gbdt_v92_ficr_migration.csv
git commit -m "feat: evaluate V9.2 fixed family slot"
```

Maximum budget after Task 5: forecast runs `4/5`, outer fits `33/39`, MOS fits `0/0`.

---

### Task 6: Confirm one policy, close out, and publish dashboard evidence

**Files:**

- Create: `confirm_gbdt_v92.py`
- Create: `closeout_gbdt_v92.py`
- Create: `tests/test_closeout_gbdt_v92.py`
- Create after evidence: `reports/gbdt_v92_external_family_transfer_report_ko.md`
- Modify: `report_results.py`
- Modify: `tests/test_gbdt_v9_dashboard_scope.py`
- Modify: `README.md`
- Modify: `docs/dashboard_usage.md`
- Modify: `scripts/colab_train.py`
- Generate: `reports/analysis_runs/gbdt_v92_confirmation.json`
- Generate: `reports/analysis_runs/gbdt_v92_budget_reconciliation.json`
- Generate: `reports/analysis_runs/gbdt_v92_closeout.md`
- Generate: `reports/analysis_runs/gbdt_v92_closeout_manifest.json`

**Interfaces:**

- `run_seed_confirmation(root: Path, selection_path: Path, seed: int = 137) -> Mapping[str, Any]`.
- `reconcile_v92_budget(root: Path) -> Mapping[str, Any]`.
- `closeout_v92(root: Path) -> Mapping[str, Any]`.
- `load_gbdt_v92_dashboard_run() -> dict[str, Any]`.

- [ ] **Step 1: Write failing confirmation and closeout tests**

```python
def test_only_selected_family_can_use_confirm_seed() -> None:
    selection = frozen_selection(family="catboost")
    with pytest.raises(V92StageAccessError):
        authorize_confirm_run("v92_xgb_full_fusion_seed137", selection)
    assert authorize_confirm_run(
        "v92_cat_full_fusion_seed137", selection
    ).seed == 137


def test_closeout_blocks_submission_without_provenance() -> None:
    result = closeout_from_evidence(
        promotion_pass=True,
        confirmation_pass=True,
        budget_pass=True,
        provenance_pass=False,
    )
    assert result["terminal_state"] == "HOLD_EXTERNAL_PROVENANCE"
    assert result["submission_authorized"] is False
```

Dashboard tests assert a physical report file equals `report_markdown_ko`, V9.2 charts use only allowlisted summaries, absent artifacts show `NOT_RUN`, and V9/V8 values never backfill V9.2.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_closeout_gbdt_v92.py tests/test_gbdt_v9_dashboard_scope.py -q
```

Expected: missing confirmation, closeout and dashboard loader failures.

- [ ] **Step 3: Run one conditional seed confirmation — zero or six fits**

Only when Task 5 promotion passes:

```bash
.venv/bin/python confirm_gbdt_v92.py --root . --selection reports/analysis_runs/gbdt_v92_family_selection.json --folds F2 F3 --seed 137
```

Keep family, lambda, feature hashes and stage policies frozen. Close when Total delta is at most `-0.0002`, FiCR delta at most `-0.0004`, or worst hard-cohort delta at most `-0.0010`. If Task 5 failed, write `NOT_RUN_UPSTREAM_CLOSED` with zero reservations.

- [ ] **Step 4: Reconcile execution and write signed closeout**

```bash
.venv/bin/python closeout_gbdt_v92.py --root . --write-report
```

Hash every consumed config and bounded summary, count retained and discarded completed fits, choose exactly one terminal state, default `submission_authorized=false`, and reject any `_submit.csv` created by this lineage.

- [ ] **Step 5: Write the physical Korean result report**

`reports/gbdt_v92_external_family_transfer_report_ko.md` contains replay parity, Cat/XGB standalone results, family/lambda chronology, F2/F3/prequential portfolio metrics, target and FiCR migration, `g2_2023_12`, seed/budget/provenance state and the final conclusion. The dashboard reads the file bytes; Python must not dynamically construct report prose.

- [ ] **Step 6: Add dashboard and Colab routing**

`report_results.py` loads only V9.2 allowlisted JSON/CSV/MD after manifest verification. `scripts/colab_train.py` exposes explicit `v92-replay`, `v92-external`, `v92-selected-f3`, `v92-confirm` commands and rejects arbitrary candidate IDs.

```bash
.venv/bin/python report_results.py --dashboard-only
```

- [ ] **Step 7: Run full verification**

```bash
.venv/bin/pytest -q \
  tests/test_gbdt_v92.py \
  tests/test_features_gbdt_v92.py \
  tests/test_train_gbdt_v92.py \
  tests/test_evaluate_gbdt_v92.py \
  tests/test_compose_gbdt_v92.py \
  tests/test_closeout_gbdt_v92.py \
  tests/test_gbdt_v9_dashboard_scope.py \
  tests/test_repository_artifact_policy.py
git diff --check
test "$(wc -c < reports/dashboard.html)" -lt 4000000
test "$(wc -c < reports/results_manifest.json)" -lt 4000000
```

Expected: all tests pass, dashboard artifacts remain below 4 MB, the physical V9.2 report equals embedded Markdown, and no submission CSV exists.

- [ ] **Step 8: Commit closeout and dashboard files**

```bash
git add confirm_gbdt_v92.py closeout_gbdt_v92.py tests/test_closeout_gbdt_v92.py report_results.py tests/test_gbdt_v9_dashboard_scope.py README.md docs/dashboard_usage.md scripts/colab_train.py reports/gbdt_v92_external_family_transfer_report_ko.md reports/analysis_runs/gbdt_v92_confirmation.json reports/analysis_runs/gbdt_v92_budget_reconciliation.json reports/analysis_runs/gbdt_v92_closeout.md reports/analysis_runs/gbdt_v92_closeout_manifest.json reports/dashboard.html reports/results_manifest.json
git commit -m "feat: close out V9.2 external family transfer"
```

---

## Phase and run briefing

| Phase | 목적 | Forecast runs | Outer fits | 핵심 산출물 |
|---|---|---:|---:|---|
| Phase 0 | 계약·feature·MOS·portfolio identity 감사 | 0 | 0 | integrity audit, configs |
| Phase 1 | Cat/XGB native replay | 2 | 18 | replay parity |
| Phase 2 | Cat/XGB C6 transfer F1/F2 | 2 | 6–12 | standalone metrics, F3 selection |
| Phase 3 | 선택 family F3 + slot portfolio | 0 new | 0–3 | portfolio, FiCR migration |
| Phase 4 | 선택 policy seed 137 확인 | 0–1 | 0–6 | confirmation |
| Phase 5 | budget/provenance closeout와 dashboard | 0 | 0 | closeout, report, dashboard |
| **전체 최대** |  | **5** | **39** | submission은 별도 승인 |

실행 순서는 Phase 0 → Phase 1 → Phase 2 F1 → opening gate → Phase 2 F2 → F3 freeze → Phase 3 → promotion gate → Phase 4 → Phase 5다. 중간 gate가 닫히면 이후 forecast fit은 예약하지 않고 closeout만 실행한다.
