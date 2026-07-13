# GBDT V3 Phase 2 Group 3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete V3 Phase 2 by selecting target-specific family backbones and Group 3 weighting/regularization, evaluating an OOF-safe `p_stopped` power feature, and publishing the resulting analysis run.

**Architecture:** Add one target-only regression trainer that composes new target artifacts with fingerprint-compatible Phase 1 anchors, and one isolated stopped-probability builder that generates chronological cross-fitted power features. The Phase 2 orchestrator trains only the target settings that do not already exist, applies the predeclared promotion gates, writes a single `gbdt_v3_group3_analysis` run, and rebuilds the existing dashboard.

**Tech Stack:** Python 3.11/3.12, pandas, NumPy, scikit-learn, LightGBM, CatBoost, XGBoost, unittest/pytest, existing SeaWind dashboard/report pipeline, Google Colab CLI for expensive family training.

## Global Constraints

- The approved requirements are `docs/gbdt_weighted_ensemble_upgrade_plan_v3.md`, Phase 2.
- Use `rolling_3fold_v3_frozen`; every composed candidate must retain OOF fingerprint `25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100`.
- Phase 1 family-best generation alpha is `2.25` for LightGBM, CatBoost, and XGBoost.
- LightGBM uses `spatial_full_hardened`; CatBoost and XGBoost use `spatial_full` unless the target-specific G1 comparison selects hardened.
- Group 3 alpha values are exactly `1.75`, `2.25`, and `2.75`.
- LightGBM Group 3 profiles are default, `g3_stronger`, and `g3_stronger_lambda`; the last profile changes only `reg_lambda` from 4.0 to 6.0 relative to `g3_stronger`.
- A stopped feature passes only with overall robust gain at least `0.0005` or Group 3 robust gain at least `0.001`, while every other target drop stays within `0.001`.
- Cutout remains excluded unless each outer fold has at least 50 positives, at least two folds have ROC-AUC and PR-AUC, and AP lift is at least 2.
- Do not overwrite V2 or Phase 1 artifacts; new model directories end in `_v3_models/` and remain ignored by Git.
- Reports are Korean-only; no English markdown report is generated.

---

### Task 1: Freeze the Phase 2 candidate grid and regularization profile

**Files:**
- Create: `train_gbdt_group3_v3.py`
- Modify: `train_gbdt_candidates_v2.py`
- Create: `tests/test_train_gbdt_group3_v3.py`

**Interfaces:**
- Produces: `TargetCandidateSpec`, `phase2_target_specs()`, `target_artifact_paths()`, and `target_hyperparams(..., profile="g3_stronger_lambda")`.
- Consumes: `WeightPolicy`, `WeightSweepSpec`, `TARGET_COLS`, and Phase 1 candidate IDs.

- [ ] **Step 1: Write failing candidate-grid and profile tests**

```python
from train_gbdt_candidates_v2 import target_hyperparams
from train_gbdt_group3_v3 import phase2_target_specs


def test_phase2_grid_has_only_predeclared_group3_settings():
    specs = phase2_target_specs()
    keyed = {(s.family, s.target, s.feature_family, s.alpha, s.regularization_profile) for s in specs}
    assert ("lightgbm", "kpx_group_3", "spatial_full_hardened", 1.75, "default") in keyed
    assert ("lightgbm", "kpx_group_3", "spatial_full_hardened", 2.75, "default") in keyed
    assert ("lightgbm", "kpx_group_3", "spatial_full_hardened", 2.25, "g3_stronger") in keyed
    assert ("lightgbm", "kpx_group_3", "spatial_full_hardened", 2.25, "g3_stronger_lambda") in keyed
    assert ("catboost", "kpx_group_3", "spatial_full", 1.75, "default") in keyed
    assert ("catboost", "kpx_group_3", "spatial_full", 2.75, "default") in keyed
    assert ("xgboost", "kpx_group_3", "spatial_full", 1.75, "default") in keyed
    assert ("xgboost", "kpx_group_3", "spatial_full", 2.75, "default") in keyed
    assert len(specs) == 11


def test_g3_stronger_lambda_changes_only_lambda():
    stronger = target_hyperparams("kpx_group_3", "lightgbm", "g3_stronger")
    lambda_only = target_hyperparams("kpx_group_3", "lightgbm", "g3_stronger_lambda")
    assert lambda_only == {**stronger, "reg_lambda": 6.0}
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `uv run --no-project --with pytest --with numpy --with pandas --with lightgbm --with catboost --with xgboost-cpu --with scikit-learn pytest -q tests/test_train_gbdt_group3_v3.py`

Expected: import failure for `train_gbdt_group3_v3` or missing `g3_stronger_lambda` behavior.

- [ ] **Step 3: Implement the immutable target spec and profile**

```python
@dataclass(frozen=True)
class TargetCandidateSpec:
    run_id: str
    family: str
    target: str
    objective: str
    feature_family: str
    alpha: float
    regularization_profile: str = "default"
    max_estimators: int = 1400
    learning_rate: float = 0.035

    @property
    def policy(self) -> WeightPolicy:
        return WeightPolicy(kind="generation", alpha=self.alpha)
```

Implement exactly 11 specs: three G1 comparisons at alpha 2.25, two default Group 3 alpha variants per family, and two LightGBM Group 3 regularization variants at alpha 2.25.

In `target_hyperparams`, add:

```python
if profile == "g3_stronger_lambda" and target == "kpx_group_3":
    return {"num_leaves": 31, "min_child_samples": 120, "reg_lambda": 6.0, "colsample_bytree": 0.70}
```

- [ ] **Step 4: Run the tests and verify GREEN**

Run the Step 2 command.

Expected: all Task 1 tests pass.

- [ ] **Step 5: Commit Task 1**

```bash
git add train_gbdt_group3_v3.py train_gbdt_candidates_v2.py tests/test_train_gbdt_group3_v3.py
git commit -m "define V3 group3 candidate grid"
```

### Task 2: Train and validate target-only regression artifacts

**Files:**
- Modify: `train_gbdt_group3_v3.py`
- Modify: `tests/test_train_gbdt_group3_v3.py`

**Interfaces:**
- Produces: `train_target_candidate(spec, bundle, output_root) -> dict`, `load_target_result(...) -> dict`, and strict target artifact configs.
- Consumes: `fit_weighted_model`, `fit_fold_weights`, `prediction_frame`, `metrics_from_predictions`, `fold_masks`, and existing model save helpers.

- [ ] **Step 1: Write failing artifact-signature and OOF-key tests**

```python
def test_target_signature_changes_with_alpha_profile_and_feature_hash():
    base = target_signature_payload(fake_spec(alpha=2.25), "feature-a")
    assert canonical_sha256(base) != canonical_sha256(target_signature_payload(fake_spec(alpha=2.75), "feature-a"))
    assert canonical_sha256(base) != canonical_sha256(target_signature_payload(fake_spec(profile="g3_stronger"), "feature-a"))
    assert canonical_sha256(base) != canonical_sha256(target_signature_payload(fake_spec(alpha=2.25), "feature-b"))


def test_target_oof_keys_must_match_expected_target_fold_rows():
    expected = expected_target_oof_keys(labels_fixture(), "kpx_group_3")
    assert_target_oof_keys(expected.copy(), expected)
    with pytest.raises(ValueError, match="target OOF key mismatch"):
        assert_target_oof_keys(expected.iloc[:-1].copy(), expected)
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `uv run --no-project --with pytest --with numpy --with pandas --with lightgbm --with catboost --with xgboost-cpu --with scikit-learn pytest -q tests/test_train_gbdt_group3_v3.py -k 'signature or oof_keys'`

Expected: missing helper functions.

- [ ] **Step 3: Implement target-only training**

For the selected `spec.target` only:

1. Select the declared feature family and coerce test columns.
2. Fit each frozen outer fold with generation weights normalized on fold train.
3. Record unweighted official metrics and weighted early-stopping MAE separately.
4. Train one final target model using median best iteration.
5. Write `oof_predictions.csv`, `fold_metrics.csv`, `test_raw_predictions.csv`, `test_predictions.csv`, `feature_schema.csv`, the model file, and `candidate_config.json` beneath `open/<run_id>_models/`.
6. Reject duplicate, missing, or unexpected target/fold/timestamp keys.
7. Reuse only when the strict target artifact signature matches.

The config must contain `fold_schema_version`, `fold_schema_fingerprint`, full V3 OOF fingerprint, target OOF fingerprint, feature hash, alpha, profile, software versions, training code hashes, actual objective, and weighted/unweighted metric flags.

- [ ] **Step 4: Add CLI selection without implicit summary generation**

```text
python train_gbdt_group3_v3.py --mode train --candidates lgb_g1_basic_genw_a225_v3,lgb_g3_genw_a175_v3
```

The CLI must reject unknown candidate IDs and permit `--output-root` for isolated tests.

- [ ] **Step 5: Run Task 2 tests and existing Phase 1 tests**

Run: `uv run --no-project --with pytest --with numpy --with pandas --with lightgbm --with catboost --with xgboost-cpu --with scikit-learn pytest -q tests/test_train_gbdt_group3_v3.py tests/test_train_gbdt_weight_sweep_v3.py tests/test_weights_gbdt_v3.py`

Expected: all tests pass.

- [ ] **Step 6: Commit Task 2**

```bash
git add train_gbdt_group3_v3.py tests/test_train_gbdt_group3_v3.py
git commit -m "add target-only V3 group3 training"
```

### Task 3: Build chronological cross-fitted stopped probabilities

**Files:**
- Create: `stopped_probability_v3.py`
- Create: `tests/test_stopped_probability_v3.py`

**Interfaces:**
- Produces: `StoppedProbabilityBundle`, `chronological_inner_blocks()`, `build_stopped_probability_bundle(bundle, train_dir, cache_dir)`, and `stopped_classifier_metrics`.
- Consumes: SCADA pseudo-label construction from `analyze_scada_probability_gate_v2.py`, Spatial feature selection, and frozen outer folds.

- [ ] **Step 1: Write failing chronology and fallback tests**

```python
def test_inner_blocks_never_train_on_current_or_future_rows():
    blocks = chronological_inner_blocks(pd.date_range("2023-01-01", periods=12, freq="h"), block_count=3)
    for train_index, predict_index in blocks:
        if len(train_index):
            assert max(train_index) < min(predict_index)


def test_first_block_uses_prior_without_label_leakage():
    result = expanding_crossfit_probability(
        x=frame_fixture(),
        labels=label_fixture(),
        times=time_fixture(),
        model_factory=recording_classifier_factory(),
        block_count=3,
    )
    assert result.iloc[:4].eq(0.0).all()
    assert all(max(call.train_times) < min(call.predict_times) for call in recorded_calls)
```

- [ ] **Step 2: Run stopped-probability tests and verify RED**

Run: `uv run --no-project --with pytest --with numpy --with pandas --with lightgbm --with scikit-learn pytest -q tests/test_stopped_probability_v3.py`

Expected: module import failure.

- [ ] **Step 3: Implement leakage-safe probability generation**

For each target and outer fold:

- Build pseudo-labels only from SCADA rows in the classifier training interval.
- Generate outer-train `p_stopped` with three expanding chronological blocks.
- Use `0.0` for the first block where no earlier label exists and record its row count.
- Fit on all eligible outer-train SCADA rows and predict outer-valid rows.
- For the final power model, cross-fit all available train rows chronologically and predict test with a classifier fit on the full SCADA overlap.
- Never pass outer-valid or test pseudo-labels into classifier fitting, threshold selection, normalization, or calibration.
- Leave calibration disabled unless an inner validation comparison demonstrates lower Brier score; record `calibration_applied` and both Brier values.

Cache the probability rows and config under `open/gbdt_stopped_probability_v3_models/`, with train/predict interval metadata for every classifier fit.

- [ ] **Step 4: Add schema, range, and cache tests**

```python
def test_probability_bundle_is_complete_and_bounded():
    assert bundle.fold_train.keys() == expected_target_fold_keys
    assert bundle.fold_valid.keys() == expected_target_fold_keys
    for values in [*bundle.fold_train.values(), *bundle.fold_valid.values(), *bundle.final_train.values(), *bundle.test.values()]:
        assert values.notna().all()
        assert values.between(0.0, 1.0).all()
```

- [ ] **Step 5: Run Task 3 tests and commit**

Run the Step 2 command; expected all tests pass.

```bash
git add stopped_probability_v3.py tests/test_stopped_probability_v3.py
git commit -m "add OOF-safe stopped probability features"
```

### Task 4: Train stopped-feature power candidates and apply the gate

**Files:**
- Modify: `train_gbdt_group3_v3.py`
- Modify: `tests/test_train_gbdt_group3_v3.py`

**Interfaces:**
- Produces: `train_stopped_candidate`, `stopped_power_gate`, and conditional CatBoost/XGBoost candidate selection.
- Consumes: Task 2 target trainer and Task 3 probability bundle.

- [ ] **Step 1: Write failing gate tests**

```python
def test_stopped_gate_passes_on_overall_gain():
    decision = stopped_power_gate(base=metrics(robust=.580, g3=.570), stopped=metrics(robust=.5806, g3=.5702))
    assert decision["pass"] is True


def test_stopped_gate_passes_on_group3_gain_with_other_target_guard():
    decision = stopped_power_gate(
        base=metrics(robust=.580, g1=.590, g2=.580, g3=.570),
        stopped=metrics(robust=.5801, g1=.5892, g2=.5795, g3=.5711),
    )
    assert decision["pass"] is True


def test_stopped_gate_rejects_other_target_drop():
    decision = stopped_power_gate(
        base=metrics(robust=.580, g1=.590, g2=.580, g3=.570),
        stopped=metrics(robust=.581, g1=.5888, g2=.580, g3=.571),
    )
    assert decision["pass"] is False
```

- [ ] **Step 2: Run gate tests and verify RED**

Run: `uv run --no-project --with pytest --with numpy --with pandas --with lightgbm --with catboost --with xgboost-cpu --with scikit-learn pytest -q tests/test_train_gbdt_group3_v3.py -k stopped_gate`

Expected: missing gate function.

- [ ] **Step 3: Implement fold-specific `p_stopped` joins**

Append exactly two columns to the base feature frame: `p_stopped` and `p_stopped_prior_fallback`. Use Task 3 fold-train/fold-valid arrays during OOF training and final-train/test arrays during final fitting. Store their schema hashes and probability cache signature in the power candidate config.

Train LightGBM first as `lgb_spatial_l1_genw_stopped_v3`, using the selected target-specific LightGBM settings from Group 3 analysis. Only if the power gate passes, train `cat_spatial_mae_genw_stopped_v3` and `xgb_spatial_abs_genw_stopped_v3`.

- [ ] **Step 4: Verify gate behavior and regression tests**

Run: `uv run --no-project --with pytest --with numpy --with pandas --with lightgbm --with catboost --with xgboost-cpu --with scikit-learn pytest -q tests/test_train_gbdt_group3_v3.py tests/test_stopped_probability_v3.py`

Expected: all tests pass.

- [ ] **Step 5: Commit Task 4**

```bash
git add train_gbdt_group3_v3.py tests/test_train_gbdt_group3_v3.py
git commit -m "gate stopped features for V3 power models"
```

### Task 5: Compose family candidates and publish the Phase 2 run

**Files:**
- Modify: `train_gbdt_group3_v3.py`
- Modify: `report_results.py`
- Modify: `tests/test_train_gbdt_group3_v3.py`
- Modify: `tests/test_v2_v3_dashboard_scope.py`

**Interfaces:**
- Produces: `compose_family_candidate`, `create_group3_summary`, run ID `gbdt_v3_group3_analysis`, Korean report, dashboard manifest entry.
- Consumes: Phase 1 anchors, Task 2 target artifacts, and Task 4 stopped gate results.

- [ ] **Step 1: Write failing composition and dashboard tests**

```python
def test_composition_rejects_fingerprint_mismatch(tmp_path):
    with pytest.raises(ValueError, match="OOF fingerprint mismatch"):
        compose_family_candidate(anchor_fixture(), target_fixture(oof_fingerprint="wrong"), tmp_path)


def test_group3_analysis_payload_has_dashboard_contract(tmp_path):
    run = create_group3_summary(
        family_results=family_result_fixtures(),
        stopped_results=stopped_result_fixture(),
        report_dir=tmp_path,
    )
    assert run["run_id"] == "gbdt_v3_group3_analysis"
    assert run["run_name"] == "GBDT V3 Phase 2 Group 3 최적화"
    assert run["analysis_type"] == "gbdt_candidates_v2_audit"
    assert len(run["candidate_summary"]) == 3
```

- [ ] **Step 2: Run focused tests and verify RED**

Run: `uv run --no-project --with pytest --with numpy --with pandas --with lightgbm --with catboost --with xgboost-cpu --with scikit-learn pytest -q tests/test_train_gbdt_group3_v3.py tests/test_v2_v3_dashboard_scope.py`

Expected: missing composition helper and run.

- [ ] **Step 3: Implement target composition and summary**

For each family:

1. Select G1 by target robust score between the prescribed basic/hardened candidates.
2. Retain the Phase 1 alpha-2.25 anchor for G2.
3. Select G3 by robust score across alpha/profile candidates.
4. Compose OOF and test predictions only after target/fold/timestamp and schema fingerprints pass.
5. Record selected source run per target and avoid retraining unchanged target artifacts.
6. Compare the family target-composed candidate with its global Phase 1 anchor.

Write:

- `reports/analysis_runs/gbdt_v3_group3_summary.csv`
- `reports/analysis_runs/gbdt_v3_group3_target_robust.csv`
- `reports/analysis_runs/gbdt_v3_stopped_power_gate.csv`
- `reports/analysis_runs/gbdt_v3_group3_analysis.json`
- `reports/gbdt_v3_group3_report_ko.md`
- family-composed submission/model metadata artifacts under ignored model directories

- [ ] **Step 4: Add the dashboard-compatible analysis contract**

Use `analysis_type="gbdt_candidates_v2_audit"` with the already compatible `robust_score` fallback. Ensure summary cards show family count, best composed candidate, best robust score, and stopped gate decision. Actual manifest registration is verified after real summary generation in Task 6.

- [ ] **Step 5: Run summary and dashboard tests**

Run the Step 2 command.

Expected: all tests pass and the run is present with only finite JSON numbers.

- [ ] **Step 6: Commit Task 5**

```bash
git add train_gbdt_group3_v3.py report_results.py tests/test_train_gbdt_group3_v3.py tests/test_v2_v3_dashboard_scope.py
git commit -m "publish V3 phase2 group3 analysis"
```

### Task 6: Execute Phase 2 training and validate the real artifacts

**Files:**
- Modify: `docs/gbdt_weighted_ensemble_upgrade_plan_v3.md`
- Generate: `reports/analysis_runs/gbdt_v3_group3_*`
- Generate: `reports/analysis_runs/gbdt_v3_stopped_power_gate.csv`
- Generate: `reports/analysis_runs/gbdt_v3_group3_analysis.json`
- Generate: `reports/gbdt_v3_group3_report_ko.md`
- Generate: `reports/dashboard.html`
- Generate locally/ignored: `open/*_v3_models/` and composed V3 submissions

**Interfaces:**
- Produces: complete Phase 2 evidence for Phase 3 candidate pruning and ensemble construction.
- Consumes: all prior tasks and real Phase 1 artifacts.

- [ ] **Step 1: Run a local smoke candidate with an isolated output root**

Run one LightGBM target candidate and validate file/schema creation before remote family sweeps.

```bash
python train_gbdt_group3_v3.py --mode train --candidates lgb_g3_genw_a175_v3 --output-root /tmp/seawind-phase2-smoke
```

Expected: one strict target artifact with three Group 3 folds, no NaN, bounded predictions, and matching target OOF keys.

- [ ] **Step 2: Run family sweeps on Colab**

Use distinct sessions so results cannot overwrite each other:

```bash
python scripts/run_training.py --backend colab-cpu --session seawind-phase2-lgb --exec-timeout 10800 -- \
  python train_gbdt_group3_v3.py --mode train --families lightgbm

python scripts/run_training.py --backend colab-gpu --gpu T4 --session seawind-phase2-cat --exec-timeout 10800 -- \
  python train_gbdt_group3_v3.py --mode train --families catboost

python scripts/run_training.py --backend colab-gpu --gpu T4 --session seawind-phase2-xgb --exec-timeout 10800 -- \
  python train_gbdt_group3_v3.py --mode train --families xgboost
```

Expected: all 11 target specs exist locally after result merge and have strict configs.

- [ ] **Step 3: Build stopped probabilities and train the LightGBM stopped candidate**

```bash
python train_gbdt_group3_v3.py --mode stopped --families lightgbm
```

If the LightGBM stopped gate passes, run the same mode for CatBoost and XGBoost on Colab GPU. If it fails, record `SKIP` for those two families without training them.

- [ ] **Step 4: Compose and publish the summary**

```bash
python train_gbdt_group3_v3.py --mode summary
```

Expected: `gbdt_v3_group3_analysis` is in the manifest and dashboard; all declared Phase 2 CSV/report files exist.

- [ ] **Step 5: Validate real Phase 2 gates and artifacts**

Check:

- 11 target artifact configs have frozen schema and expected fingerprints.
- Each target artifact contains exactly three fold IDs and no duplicate keys.
- Every composed family candidate has 48,265 OOF rows.
- `p_stopped` fit metadata shows train end strictly earlier than predicted block start.
- Cutout is recorded as excluded unless its predeclared positive/fold gates pass.
- Submission shape is `(8760, 5)`, timestamps/IDs match sample submission, NaN and negatives are zero, and capacity limits hold.
- JSON loads with `parse_constant` rejection and dashboard contains the Phase 2 title.
- `tests/test_v2_v3_dashboard_scope.py` asserts that `gbdt_v3_group3_analysis` is registered with the expected title after the real summary is generated.

- [ ] **Step 6: Update the V3 plan with measured results**

Add `Phase 2 실행 결과: PASS` or `Phase 2 실행 결과: COMPLETE — stopped gate SKIP` plus selected G1/G2/G3 source runs, family robust scores, stopped gate deltas, and cutout decision. Do not mark Phase 3 complete.

- [ ] **Step 7: Run the complete test suite**

```bash
LD_LIBRARY_PATH=/tmp/seawind-libgomp/pkg/usr/lib/aarch64-linux-gnu \
uv run --no-project \
  --with pytest --with numpy --with pandas --with catboost --with lightgbm \
  --with xgboost-cpu --with joblib --with scikit-learn \
  pytest -q
```

Expected: all tests pass.

- [ ] **Step 8: Commit measured artifacts and plan result**

```bash
git add docs/gbdt_weighted_ensemble_upgrade_plan_v3.md reports tests train_gbdt_group3_v3.py stopped_probability_v3.py train_gbdt_candidates_v2.py report_results.py open/*_v3_submit.csv
git commit -m "complete GBDT v3 group3 phase"
```

### Task 7: Review, deploy-smoke, and publish

**Files:**
- No new production files.

**Interfaces:**
- Produces: reviewed main-branch Phase 2 dashboard and source.

- [ ] **Step 1: Request read-only code review**

Review the implementation range against this plan, with emphasis on chronological leakage, target artifact composition, gate arithmetic, and generated run integrity. Fix all Critical and Important findings using TDD.

- [ ] **Step 2: Create a fresh shallow clone and smoke the service**

```bash
git clone --depth=1 --no-local "file://$(pwd)" /tmp/seawind-phase2-deploy-smoke
cd /tmp/seawind-phase2-deploy-smoke
PORT=3202 python serve_dashboard.py
```

Verify `/api/results` returns HTTP 200, `gbdt_v3_group3_analysis` is present, and no `open/*_models/` directory is checked out.

- [ ] **Step 3: Browser-check the Phase 2 run**

Select `gbdt_v3_group3_analysis`, confirm finite robust charts/tables, the stopped decision, zero page/console errors, and capture a temporary screenshot outside the repository.

- [ ] **Step 4: Finish the branch and publish the user-selected path**

The user previously selected direct `main` publication for this upgrade workflow. After final verification, fast-forward main, push `origin/main`, and verify local/remote SHAs match without force-pushing.
