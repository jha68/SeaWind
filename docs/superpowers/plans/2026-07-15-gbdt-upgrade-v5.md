# GBDT Upgrade V5 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Track every checkbox and stop at the review gates.

**Goal:** Build an official-row and FiCR-centered V5 diagnostic, candidate, meta-validation, and information-first submission workflow that improves the frozen `gbdt_weighted_ensemble_v3` anchor without month memorization, validation-label leakage, or test-time SCADA.

**Architecture:** Phase 0~2 are a hard diagnostic gate and create no new forecast run. Pure metric, diagnostic, and inference-safety modules feed one bounded analysis publisher. Only evidence-backed branches enter a frozen V5 catalog; catalog-driven correction, expert, weighting, and conditional-ensemble modules reuse the frozen V3/V4 OOF schema. Actual-weighted FiCR migration, temporal/cross-winter stability, and distribution guards control promotion.

**Tech Stack:** Python 3.10+, pandas, NumPy, scikit-learn, LightGBM, XGBoost, CatBoost, pytest, existing static HTML/JavaScript dashboard, strict JSON/CSV artifacts.

## Global Constraints

- Do not train a V5 forecast model until Tasks 1~10 pass and the Phase 2 decision artifact freezes the candidate catalog.
- Preserve `rolling_3fold_v3_frozen`, 48,265 canonical OOF rows, and the existing key fingerprint.
- Reconcile every V5 official metric with `validation_gbdt_v2.official_group_metrics`.
- Treat SCADA and residual-derived labels as teacher-only. Reject them at every inference interface.
- Derive event labels from outer-training residuals only; an outer-validation row can never label itself.
- Do not hard-code a year-month into a candidate feature or gate.
- Do not overwrite V2/V3/V4 run, model, report, registry, or submission artifacts.
- Keep `reports/dashboard.html` and `reports/results_manifest.json` below 4,000,000 bytes each.
- Commit only files in the current task and preserve unrelated team artifacts.
- Run `git diff --check` before each task commit.

At the start of every implementation terminal, define the reproducible command prefix:

```bash
export V5_RUN="uv run --with pytest --with scikit-learn --with openpyxl --with lightgbm --with catboost --with xgboost-cpu"
```

## Frozen Inputs

```text
reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv
reports/runs/*.json
reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4*.csv
reports/official_scores.json
reports/submissions/gbdt_v4_submission_registry.csv
open/sample_submission.csv
```

Primary diagnostic run ID: `gbdt_official_ficr_diagnostics_v5`.

## Task 1: Add deterministic V5 test fixtures

**Files:**
- Create: `tests/fixtures_gbdt_v5.py`

- [ ] Add a boundary fixture containing exact 4%, 6%, 8%, 10%, 15%, and 20% errors; a repeated timestamp in two folds; three targets aligned on the same timestamps; two winters; and inference-safe NWP columns.

```python
CAPACITY = {
    "kpx_group_1": 21600.0,
    "kpx_group_2": 21600.0,
    "kpx_group_3": 21000.0,
}


def boundary_fixture() -> pd.DataFrame:
    rates = np.array([0.04, 0.06, 0.07, 0.08, 0.09, 0.15, 0.20, 0.21])
    actual = np.full(len(rates), 10800.0)
    return pd.DataFrame({
        "target": "kpx_group_1",
        "fold_id": "G12-F1",
        "forecast_kst_dtm": pd.date_range("2024-01-01", periods=len(rates), freq="h"),
        "actual": actual,
        "prediction": actual + rates * 21600.0,
    })
```

- [ ] Verify the fixture imports.

```bash
$V5_RUN python -c "from tests.fixtures_gbdt_v5 import boundary_fixture; assert len(boundary_fixture()) == 8"
```

Expected: exit code 0.

- [ ] Commit.

```bash
git add tests/fixtures_gbdt_v5.py
git commit -m "test: add GBDT V5 fixtures"
```

## Task 2: Implement the pure official/FiCR metric contract

**Files:**
- Create: `metrics_gbdt_v5.py`
- Create: `tests/test_metrics_gbdt_v5.py`

**Interfaces:**

```python
official_mask(target: str, actual: np.ndarray) -> np.ndarray
error_rate(target: str, actual: np.ndarray, prediction: np.ndarray) -> np.ndarray
ficr_class(rates: np.ndarray) -> np.ndarray
error_rate_band(rates: np.ndarray) -> pd.Categorical
summarize_official_metrics(frame: pd.DataFrame) -> dict[str, float]
summarize_ficr_bands(frame: pd.DataFrame) -> pd.DataFrame
capacity_normalized_bias(frame: pd.DataFrame) -> float
recoverable_ficr_mass(frame: pd.DataFrame) -> dict[str, float]
actual_weighted_migration(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame
```

- [ ] Write failing threshold and V2-reconciliation tests.

```python
def test_ficr_class_uses_inclusive_boundaries() -> None:
    rates = np.array([0.0, 0.06, 0.0600001, 0.08, 0.0800001])
    assert ficr_class(rates).tolist() == [4, 4, 3, 3, 0]


def test_v5_metrics_reconcile_with_v2() -> None:
    frame = boundary_fixture()
    expected = official_group_metrics(
        "kpx_group_1", frame.actual.to_numpy(), frame.prediction.to_numpy()
    )
    actual = summarize_official_metrics(frame)
    assert actual["score"] == pytest.approx(expected["official_score"], abs=1e-12)
    assert actual["ficr"] == pytest.approx(expected["official_ficr"], abs=1e-12)
```

Run `$V5_RUN pytest -q tests/test_metrics_gbdt_v5.py`; expect import failure.

- [ ] Implement the exact classes and report bands.

```python
ERROR_BANDS = [-np.inf, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, np.inf]
ERROR_LABELS = ["<=4%", "4-6%", "6-8%", "8-10%", "10-15%", "15-20%", ">20%"]


def ficr_class(rates: np.ndarray) -> np.ndarray:
    values = np.asarray(rates, dtype=float)
    return np.select([values <= 0.06, values <= 0.08], [4, 3], default=0).astype(int)
```

Import target capacities from `validation_gbdt_v2`; do not create a divergent production table.

- [ ] Add actual-weighted recoverable mass and migration conservation tests. Verify row count, actual sum, and settlement delta.
- [ ] Run tests and commit.

```bash
$V5_RUN pytest -q tests/test_metrics_gbdt_v5.py
git diff --check
git add metrics_gbdt_v5.py tests/test_metrics_gbdt_v5.py
git commit -m "feat: add official FiCR metrics for GBDT V5"
```

## Task 3: Implement fold-safe official monthly diagnostics

**Files:**
- Create: `diagnostics_gbdt_v5.py`
- Create: `tests/test_diagnostics_gbdt_v5.py`

**Interfaces:**

```python
audit_cross_fold_timestamps(frame: pd.DataFrame) -> pd.DataFrame
canonicalize_oof_timestamps(frame: pd.DataFrame, policy: str) -> pd.DataFrame
aggregate_official_year_month(frame: pd.DataFrame) -> pd.DataFrame
rank_official_top_days(frame: pd.DataFrame, top_n: int = 5) -> pd.DataFrame
remove_ranked_days(frame: pd.DataFrame, top_days: pd.DataFrame) -> pd.DataFrame
```

- [ ] Write a failing test proving repeated `(target, timestamp)` rows cannot be summed as two error events.
- [ ] Implement only three explicit policies: `error`, `fold_mean` after exact actual agreement, and `canonical` with a frozen fold map.
- [ ] Make top-day ranking refuse unresolved duplicates.
- [ ] Group official monthly summaries by run, family, target, fold, and `YYYY-MM`; call `metrics_gbdt_v5` instead of copying score formulas.
- [ ] Run tests and commit.

```bash
$V5_RUN pytest -q tests/test_diagnostics_gbdt_v5.py tests/test_metrics_gbdt_v5.py
git diff --check
git add diagnostics_gbdt_v5.py tests/test_diagnostics_gbdt_v5.py
git commit -m "feat: add fold-safe official diagnostics"
```

## Task 4: Add fine-bin decomposition and baseline sensitivity

**Files:**
- Modify: `diagnostics_gbdt_v5.py`
- Modify: `tests/test_diagnostics_gbdt_v5.py`

**Interfaces:**

```python
assign_generation_decile(target: str, actual: pd.Series) -> pd.Categorical
decompose_official_generation_mix(frame: pd.DataFrame, focus_month: str, baseline_mode: str) -> dict[str, float]
match_inference_safe_baseline(frame: pd.DataFrame, focus_mask: pd.Series, feature_columns: list[str]) -> pd.DataFrame
within_bin_strength(share: float) -> str
```

- [ ] Test `<10`, `10-20`, ..., `90-100%` boundaries and decomposition reconciliation.
- [ ] Implement `other_months`, `cold_season`, `same_calendar_month`, and `matched_regime` baselines. Matched baseline may use only inference-safe NWP/prediction features.
- [ ] Freeze interpretation: `>=0.80` strong, `<0.50` retracted, otherwise mixed. Require both fine-bin and matched-regime results to be strong before a broad-only branch opens.
- [ ] Run tests and commit.

```bash
$V5_RUN pytest -q tests/test_diagnostics_gbdt_v5.py
git diff --check
git add diagnostics_gbdt_v5.py tests/test_diagnostics_gbdt_v5.py
git commit -m "feat: add V5 baseline sensitivity diagnostics"
```

## Task 5: Add conditional residual and FiCR-class diversity

**Files:**
- Modify: `diagnostics_gbdt_v5.py`
- Modify: `tests/test_diagnostics_gbdt_v5.py`

**Interfaces:**

```python
conditional_model_residual_correlation(residual_matrix: pd.DataFrame, masks: dict[str, pd.Series]) -> pd.DataFrame
cross_target_residual_correlation(frame: pd.DataFrame, masks: dict[str, pd.Series]) -> pd.DataFrame
ficr_class_disagreement(prediction_matrix: pd.DataFrame, actual: pd.Series, target: pd.Series, masks: dict[str, pd.Series]) -> pd.DataFrame
cluster_residual_duplicates(correlation: pd.DataFrame, threshold: float = 0.995) -> pd.DataFrame
build_consensus(year_month: pd.DataFrame, clusters: pd.DataFrame, core_ids: set[str]) -> pd.DataFrame
build_family_winner_map(frame: pd.DataFrame) -> pd.DataFrame
```

- [ ] Test cross-target alignment on timestamp rather than row order.
- [ ] Test that high residual correlation can coexist with useful FiCR-class disagreement.
- [ ] Always calculate `all_official`, hard cohort, high NWP wind, stopped proxy, near-6, near-8, and matched-normal masks.
- [ ] Publish raw-run, residual-cluster, family, and Core 4 consensus separately.
- [ ] Run tests and commit.

```bash
$V5_RUN pytest -q tests/test_diagnostics_gbdt_v5.py
git diff --check
git add diagnostics_gbdt_v5.py tests/test_diagnostics_gbdt_v5.py
git commit -m "feat: add conditional GBDT diversity diagnostics"
```

## Task 6: Enforce teacher-only and inference-safe contexts

**Files:**
- Create: `regime_context_gbdt_v5.py`
- Create: `tests/test_regime_context_gbdt_v5.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class InferenceFeatureContract:
    allowed_columns: tuple[str, ...]
    teacher_only_columns: tuple[str, ...]

build_teacher_context(frame: pd.DataFrame) -> pd.DataFrame
build_inference_context(frame: pd.DataFrame, base_predictions: pd.DataFrame) -> pd.DataFrame
validate_inference_features(frame: pd.DataFrame, contract: InferenceFeatureContract) -> None
assert_oof_test_schema_parity(oof: pd.DataFrame, test: pd.DataFrame) -> None
```

- [ ] Parameterize a failing test over `actual`, `residual`, `ficr_class`, `scada_wind`, and `event_label`; each must raise at inference.
- [ ] Build inference features from GFS/LDAPS speed, circular direction, disagreement, forecast ramps, base predictions, family spread, stopped probability, and cross-target prediction differences.
- [ ] Keep SCADA wind, actual CF, residual sign, top-event labels, and FiCR class in a separately returned teacher context.
- [ ] Verify `pred_g1_minus_g2` and capacity-normalized G1-G2 prediction difference have OOF/test schema parity.
- [ ] Run tests and commit.

```bash
$V5_RUN pytest -q tests/test_regime_context_gbdt_v5.py
git diff --check
git add regime_context_gbdt_v5.py tests/test_regime_context_gbdt_v5.py
git commit -m "feat: enforce V5 inference-safe context"
```

## Task 7: Publish Phase 0~1 official/FiCR diagnostics

**Files:**
- Create: `analyze_gbdt_official_diagnostics_v5.py`
- Create: `tests/test_analyze_gbdt_official_diagnostics_v5.py`

**Interfaces:**

```python
discover_compatible_runs(root: Path) -> list[RunSource]
build_official_diagnostics(root: Path, include_weather: bool = True) -> OfficialDiagnosticsResult
publish_official_diagnostics(result: OfficialDiagnosticsResult, root: Path) -> dict[str, Any]
main() -> None
```

- [ ] Write a miniature-project integration test that requires bounded JSON, all planned CSVs, V2 reconciliation PASS, and explicit skipped-run reasons.
- [ ] Reuse stable V4 discovery/normalization helpers; do not copy the 1,300-line V4 entry point.
- [ ] Publish official monthly metrics, buckets, recoverable mass, fold-safe top days, fine-bin decomposition, conditional correlation, class disagreement, family winners, and four consensus units.
- [ ] Store source paths, hashes, 48,265 canonical rows, context availability, duplicate policy, and Core 4 IDs.
- [ ] Run focused tests.

```bash
$V5_RUN pytest -q tests/test_analyze_gbdt_official_diagnostics_v5.py tests/test_metrics_gbdt_v5.py tests/test_diagnostics_gbdt_v5.py tests/test_regime_context_gbdt_v5.py
```

- [ ] Execute the publisher.

```bash
$V5_RUN python analyze_gbdt_official_diagnostics_v5.py --root .
```

Expected baseline: reconciliation PASS, 60 compatible runs, 48,265 canonical rows. An intentional inventory change must be explained in the artifact.

- [ ] Commit code, tests, and bounded aggregate outputs only.

```bash
git diff --check
git add analyze_gbdt_official_diagnostics_v5.py tests/test_analyze_gbdt_official_diagnostics_v5.py reports/analysis_runs/gbdt_*v5* reports/gbdt_official_ficr_diagnostics_v5_report_ko.md
git commit -m "feat: publish official FiCR diagnostics v5"
```

Do not add row-level OOF or model files.

## Task 8: Evaluate outer-fold-safe regime detectability

**Files:**
- Create: `evaluate_gbdt_regime_detectability_v5.py`
- Create: `tests/test_evaluate_gbdt_regime_detectability_v5.py`

**Interfaces:**

```python
define_training_event_prototype(train: pd.DataFrame, target: str, top_days: int = 5) -> EventPrototype
label_rows_from_prototype(frame: pd.DataFrame, prototype: EventPrototype) -> pd.Series
match_normal_negatives(frame: pd.DataFrame, labels: pd.Series) -> pd.DataFrame
evaluate_outer_fold_detector(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame
evaluate_cross_winter_transfer(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame
build_peak_cohort_drilldowns(frame: pd.DataFrame) -> dict[str, pd.DataFrame]
evaluate_nwp_high_wind_proxy(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame
classify_detectability(summary: pd.DataFrame) -> str
```

- [ ] Write a sentinel test: multiplying outer-validation residuals by 100 must not change outer-validation event labels.
- [ ] Match negatives on target, cold-season flag, base-predicted CF decile, and inference-safe weather bins.
- [ ] Build the Phase 2 drilldowns in order: CF×NWP wind, CF×disagreement, CF×direction, CF×ramp, then hour only if unresolved. Include the G1/G2 December bias contrast, G3 residual sign, and G3 January mixture.
- [ ] Treat SCADA high-wind as a teacher label and report NWP-proxy precision, recall, PR-AUC, and fold stability before authorizing a high-wind gate.
- [ ] Report ROC-AUC, PR-AUC, prevalence-normalized PR lift, Brier score, calibration, per-fold values, bootstrap intervals, and cross-winter direction.
- [ ] Freeze the gate.

```python
def classify_detectability(summary: pd.DataFrame) -> str:
    if summary.roc_auc.mean() < 0.60 or summary.pr_lift.mean() <= 1.0:
        return "closed"
    strong = (
        summary.roc_auc.mean() >= 0.75
        and summary.pr_lift.mean() >= 1.5
        and summary.roc_auc.min() >= 0.65
        and bool(summary.cross_winter_direction_consistent.all())
    )
    return "strong" if strong else "exploratory_only"
```

- [ ] Run, publish, and commit.

```bash
$V5_RUN pytest -q tests/test_evaluate_gbdt_regime_detectability_v5.py tests/test_regime_context_gbdt_v5.py
$V5_RUN python evaluate_gbdt_regime_detectability_v5.py --root .
git diff --check
git add evaluate_gbdt_regime_detectability_v5.py tests/test_evaluate_gbdt_regime_detectability_v5.py reports/analysis_runs/gbdt_v5_event_detectability.csv reports/analysis_runs/gbdt_v5_peak_cohort_drilldowns.csv reports/analysis_runs/gbdt_v5_high_wind_proxy.csv
git commit -m "feat: gate V5 experts by detectability"
```

## Task 9: Analyze traceable public leaderboard alignment

**Files:**
- Create: `analyze_gbdt_public_alignment_v5.py`
- Create: `tests/test_analyze_gbdt_public_alignment_v5.py`

**Interfaces:**

```python
load_traceable_submissions(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]
join_local_public_metrics(local: pd.DataFrame, public: pd.DataFrame) -> pd.DataFrame
compute_rank_alignment(joined: pd.DataFrame) -> pd.DataFrame
leave_one_submission_out_alignment(joined: pd.DataFrame) -> pd.DataFrame
alignment_sample_gate(traceable_count: int) -> str
publish_public_alignment(result: AlignmentResult, root: Path) -> Path
```

- [ ] Write a failing sample gate test: 7=`warning_only`, 8 and 14=`directional`, 15=`weight_eligible`.
- [ ] Preserve unmatched team submissions in the audit table but set `alignment_eligible=false`; do not invent local run mappings.
- [ ] Compare local mean, target-balanced robust, FiCR, worst hard-cohort score, volume, recoverable mass, and tail mass with public total, FiCR, and `1-nMAE`.
- [ ] Store Spearman coefficient, sample size, leave-one-out range, sign stability, and eligibility. Public evidence can only break ties between locally valid candidates.
- [ ] Run, publish, and commit.

```bash
$V5_RUN pytest -q tests/test_analyze_gbdt_public_alignment_v5.py
$V5_RUN python analyze_gbdt_public_alignment_v5.py --root .
git diff --check
git add analyze_gbdt_public_alignment_v5.py tests/test_analyze_gbdt_public_alignment_v5.py reports/analysis_runs/gbdt_v5_public_alignment.csv
git commit -m "feat: analyze GBDT local public alignment"
```

## Task 10: Publish V5 evidence to the dashboard and main manifest

**Files:**
- Modify: `report_results.py`
- Modify: `docs/dashboard_usage.md`
- Create: `tests/test_v5_dashboard_scope.py`
- Regenerate: `reports/dashboard.html`
- Regenerate: `reports/results_manifest.json`

- [ ] Write a failing test requiring run ID `gbdt_official_ficr_diagnostics_v5`, run type `analysis`, full `2024-01` labels, artifact links, and files below 4 MB.
- [ ] Add one bounded analysis view containing official/all-row peaks, six-cohort buckets and bias, recoverable/tail mass, conditional diversity, consensus, detectability, transfer, and alignment status.
- [ ] Keep full run×month and pairwise detail in linked CSVs rather than embedded JSON.
- [ ] Regenerate and test.

```bash
$V5_RUN python -c "from report_results import build_dashboard; build_dashboard()"
$V5_RUN pytest -q tests/test_v5_dashboard_scope.py tests/test_v4_dashboard_scope.py tests/test_repository_artifact_policy.py
```

- [ ] Serve locally and check HTTP 200 and the V5 heading.

```bash
env PORT=8765 $V5_RUN python serve_dashboard.py
```

Use another terminal for `curl -fsSL http://127.0.0.1:8765/ | rg "Official / FiCR Diagnostics V5"`, then stop the server.

- [ ] Commit.

```bash
git diff --check
git add report_results.py docs/dashboard_usage.md tests/test_v5_dashboard_scope.py reports/dashboard.html reports/results_manifest.json
git commit -m "feat: publish GBDT V5 diagnostics dashboard"
```

This is the Phase 0~2 review checkpoint. No forecast training is authorized until the user approves the evidence and Task 11 catalog.

## Task 11: Freeze the evidence-gated candidate catalog

**Files:**
- Create: `configs/gbdt_v5_candidate_catalog.json`
- Create: `selection_gbdt_v5.py`
- Create: `tests/test_selection_gbdt_v5.py`
- Create: `reports/analysis_runs/gbdt_v5_phase2_decision.json`

**Interfaces:**

```python
load_v5_evidence(root: Path) -> V5Evidence
evaluate_branch_gates(evidence: V5Evidence) -> pd.DataFrame
select_regime_route(gates: pd.DataFrame) -> str
build_candidate_catalog(gates: pd.DataFrame, route: str) -> dict[str, Any]
validate_catalog(catalog: dict[str, Any]) -> None
freeze_catalog(catalog: dict[str, Any], path: Path) -> str
```

- [ ] Write failing tests for 13 shared-route candidates, 17 group-route candidates, unique semantic keys, and exclusion of closed branches.
- [ ] Encode exact gates: boundary mass plus positive migration; fine-bin/matched within-bin evidence; detector/transfer; shared correlation; leakage audit; G3 sign separability; official composition.
- [ ] Freeze these shared-route IDs:

```text
gbdt_v5_boundary_g1_tiny
gbdt_v5_boundary_g2_tiny
gbdt_v5_boundary_g3_tiny
gbdt_v5_shared_regime_safe
gbdt_v5_shared_regime_strong
gbdt_v5_g2_event_safe
gbdt_v5_g2_event_strong
gbdt_v5_g3_sign_magnitude_safe
gbdt_v5_g3_sign_magnitude_strong
gbdt_v5_g1_weight_piecewise
gbdt_v5_g1_weight_smooth
gbdt_v5_g3_weight_piecewise
gbdt_v5_g3_weight_smooth
```

The group route replaces two shared IDs with six `gbdt_v5_g{1,2,3}_regime_{safe,strong}` IDs.

- [ ] Store all Phase 0~2 SHA-256 values, route, open/closed reason, count, creation timestamp, and `frozen_before_training=true`.
- [ ] Run and commit.

```bash
$V5_RUN pytest -q tests/test_selection_gbdt_v5.py
$V5_RUN python selection_gbdt_v5.py --root . --freeze
git diff --check
git add selection_gbdt_v5.py configs/gbdt_v5_candidate_catalog.json tests/test_selection_gbdt_v5.py reports/analysis_runs/gbdt_v5_phase2_decision.json
git commit -m "feat: freeze evidence-gated GBDT V5 catalog"
```

Stop if the catalog hash changes after Phase 3 begins.

## Task 12: Implement boundary and broad-regime calibration

**Files:**
- Create: `calibration_gbdt_v5.py`
- Create: `tests/test_calibration_gbdt_v5.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class CalibrationSpec:
    run_id: str
    target: str | None
    strength: str
    max_capacity_delta: float
    gate_kind: str

fit_boundary_calibrator(train: pd.DataFrame, spec: CalibrationSpec) -> BoundaryCalibrator
fit_regime_calibrator(train: pd.DataFrame, spec: CalibrationSpec) -> RegimeCalibrator
predict_cross_fitted_correction(frame: pd.DataFrame, spec: CalibrationSpec) -> pd.DataFrame
apply_correction(prediction: np.ndarray, correction: np.ndarray, capacity: float, max_capacity_delta: float) -> np.ndarray
```

- [ ] Write failing tests for positive-bias downward direction, capacity caps, and outer-validation actual isolation.
- [ ] Fit direction/magnitude on outer-training official rows only. Boundary labels may weight training rows but may never enter validation/test features.
- [ ] Freeze caps at 1.5% capacity for tiny boundary, 3% for safe regime, and 5% for strong regime.
- [ ] Require a positive actual-weighted settlement migration and enforce the catalog's `4→0` guard before publication.
- [ ] Run and commit.

```bash
$V5_RUN pytest -q tests/test_calibration_gbdt_v5.py tests/test_metrics_gbdt_v5.py tests/test_regime_context_gbdt_v5.py
git diff --check
git add calibration_gbdt_v5.py tests/test_calibration_gbdt_v5.py
git commit -m "feat: add cross-fitted FiCR calibration"
```

## Task 13: Implement G2 event and G3 sign/magnitude experts

**Files:**
- Create: `experts_gbdt_v5.py`
- Create: `tests/test_experts_gbdt_v5.py`

**Interfaces:**

```python
fit_event_expert(train: pd.DataFrame, spec: ExpertSpec) -> EventExpert
fit_residual_sign_classifier(train: pd.DataFrame, spec: ExpertSpec) -> ResidualSignExpert
predict_event_correction(model: EventExpert, frame: pd.DataFrame) -> pd.DataFrame
predict_sign_magnitude_correction(model: ResidualSignExpert, frame: pd.DataFrame) -> pd.DataFrame
compose_broad_and_event_corrections(broad: pd.Series, event: pd.Series, capacity: float, cap: float) -> pd.Series
```

- [ ] Write a test proving outer-validation event labels are never read during fit.
- [ ] Write a test requiring G3 probabilities `p_under`, `p_near`, and `p_over` to sum to one and signed magnitude to follow predicted direction.
- [ ] Multiply G2 correction by an inference-safe event probability; close the branch unless detectability is `strong`.
- [ ] Train G3 residual sign first and non-negative magnitude second. Require under and over examples in each training fold.
- [ ] Sum broad and event corrections before applying one final cap so two layers cannot double the permitted movement.
- [ ] Run and commit.

```bash
$V5_RUN pytest -q tests/test_experts_gbdt_v5.py tests/test_calibration_gbdt_v5.py
git diff --check
git add experts_gbdt_v5.py tests/test_experts_gbdt_v5.py
git commit -m "feat: add G2 event and G3 residual experts"
```

## Task 14: Implement adaptive weights and the catalog runner

**Files:**
- Create: `weights_gbdt_v5.py`
- Create: `train_gbdt_candidates_v5.py`
- Create: `tests/test_weights_gbdt_v5.py`
- Create: `tests/test_train_gbdt_candidates_v5.py`

**Interfaces:**

```python
piecewise_group_weight(target: str, actual: np.ndarray, capacity: float, spec: WeightSpec) -> np.ndarray
smooth_group_weight(target: str, actual: np.ndarray, capacity: float, spec: WeightSpec) -> np.ndarray
validate_weight_distribution(weights: np.ndarray, spec: WeightSpec) -> None
load_frozen_catalog(path: Path) -> dict[str, Any]
train_catalog_candidate(candidate: dict[str, Any], root: Path) -> dict[str, Any]
run_catalog(root: Path, candidate_ids: list[str] | None = None, dry_run: bool = False) -> list[dict[str, Any]]
```

- [ ] Test all weights are finite, positive, capped, and training-fold-only.
- [ ] Implement exactly four weight candidates: G1/G3 × piecewise/smooth. Reuse V4 family/backbone parameters instead of reopening an unrelated hyperparameter sweep.
- [ ] Make the runner refuse a changed catalog hash and list exactly 13 or 17 unique IDs in dry-run.
- [ ] Route calibration/expert candidates to their modules and weighting candidates to existing family trainers. Write config, source hash, OOF, test prediction, validation, migration, and distribution metadata for every run.
- [ ] Run tests and commit without training.

```bash
$V5_RUN pytest -q tests/test_weights_gbdt_v5.py tests/test_train_gbdt_candidates_v5.py
git diff --check
git add weights_gbdt_v5.py train_gbdt_candidates_v5.py tests/test_weights_gbdt_v5.py tests/test_train_gbdt_candidates_v5.py
git commit -m "feat: add gated GBDT V5 candidate runner"
```

At the execution checkpoint, run `$V5_RUN python train_gbdt_candidates_v5.py --root . --dry-run`, inspect count and IDs, then request explicit training authorization.

## Task 15: Implement meta-validation and conditional composition

**Files:**
- Create: `conditional_ensemble_gbdt_v5.py`
- Create: `evaluate_gbdt_candidates_v5.py`
- Create: `tests/test_conditional_ensemble_gbdt_v5.py`
- Create: `tests/test_evaluate_gbdt_candidates_v5.py`

**Interfaces:**

```python
compose_conditional_predictions(anchor: pd.DataFrame, components: dict[str, pd.DataFrame], spec: CompositionSpec) -> pd.DataFrame
enumerate_v5_compositions(catalog: dict[str, Any], gates: pd.DataFrame) -> list[CompositionSpec]
evaluate_candidate(anchor: pd.DataFrame, candidate: pd.DataFrame, hard_masks: dict[str, pd.Series]) -> CandidateEvaluation
evaluate_compositions(root: Path) -> pd.DataFrame
select_confirmatory_candidates(evaluations: pd.DataFrame) -> pd.DataFrame
publish_candidate_decision(result: EvaluationResult, root: Path) -> dict[str, Path]
```

- [ ] Test that enumeration is deterministic, contains 16~30 compositions, and never calls a trainer.
- [ ] Evaluate broad-only, event-only, two-layer, shared-vs-group, G3 weight/sign combinations, conditional family blends, and safe/aggressive caps.
- [ ] Store official mean, target-balanced robust, fold scores, FiCR, `1-nMAE`, hard-cohort deltas, migration, distribution guards, conditional correlation, and class disagreement.
- [ ] Reject integrity failure, leakage, non-positive migration, distribution failure, and worst-cohort failure before considering public alignment.
- [ ] Require positive direction on at least 2/3 temporal folds for confirmatory status.
- [ ] Run and commit.

```bash
$V5_RUN pytest -q tests/test_conditional_ensemble_gbdt_v5.py tests/test_evaluate_gbdt_candidates_v5.py
git diff --check
git add conditional_ensemble_gbdt_v5.py evaluate_gbdt_candidates_v5.py tests/test_conditional_ensemble_gbdt_v5.py tests/test_evaluate_gbdt_candidates_v5.py
git commit -m "feat: evaluate conditional GBDT V5 candidates"
```

After Phase 3 artifacts exist, execute `$V5_RUN python evaluate_gbdt_candidates_v5.py --root .`. Expected outcome is 2~3 survivors or an explicit no-promotion decision.

## Task 16: Add confirmatory and information-first submission workflow

**Files:**
- Modify: `train_gbdt_candidates_v5.py`
- Create: `prepare_gbdt_submissions_v5.py`
- Create: `record_gbdt_submission_v5.py`
- Create: `tests/test_prepare_gbdt_submissions_v5.py`
- Create: `tests/test_record_gbdt_submission_v5.py`

**Interfaces:**

```python
build_confirmatory_specs(selected: pd.DataFrame, seeds: tuple[int, int]) -> list[ConfirmatorySpec]
train_confirmatory_candidates(specs: list[ConfirmatorySpec], root: Path) -> list[dict[str, Any]]
validate_confirmatory_results(results: pd.DataFrame) -> pd.DataFrame
build_information_submit_queue(results: pd.DataFrame) -> pd.DataFrame
write_submission_candidate(spec: SubmissionSpec, root: Path) -> Path
append_public_result(record: PublicResult, root: Path) -> None
resolve_submission_hypothesis(record: PublicResult, queue: pd.DataFrame) -> dict[str, Any]
```

- [ ] Test that 2 survivors create 4 runs and 3 survivors create 6 runs using seeds 42 and 2026.
- [ ] Require both seeds to pass inference, distribution, migration, temporal-fold, and cross-winter direction gates.
- [ ] Test queue order: G1-only, G2-only, G3-only, safe combined, then aggressive combined only when strength uncertainty remains.
- [ ] Store changed factor, expected migrations, alternative public outcomes, decision unlocked, and source SHA-256.
- [ ] Validate exact sample-submission column/order/timestamp schema, no NaN, capacity bounds, SHA-256, and UTF-8 BOM.
- [ ] Append public results immutably and preserve prior records.
- [ ] Run tests and commit without generating live submissions.

```bash
$V5_RUN pytest -q tests/test_prepare_gbdt_submissions_v5.py tests/test_record_gbdt_submission_v5.py
git diff --check
git add train_gbdt_candidates_v5.py prepare_gbdt_submissions_v5.py record_gbdt_submission_v5.py tests/test_prepare_gbdt_submissions_v5.py tests/test_record_gbdt_submission_v5.py
git commit -m "feat: add information-first V5 submissions"
```

## Task 17: Perform end-to-end verification and handoff

**Files:**
- Modify during execution: `docs/gbdt_weighted_ensemble_upgrade_plan_v5.md` to record actual Phase states
- Regenerate: bounded V5 report, dashboard, and manifest

- [ ] Run all focused V5 tests.

```bash
$V5_RUN pytest -q tests/test_*v5*.py
```

- [ ] Run all GBDT regressions and repository policy tests.

```bash
$V5_RUN pytest -q tests/test_*gbdt*.py tests/test_repository_artifact_policy.py
```

- [ ] Rebuild and strictly validate artifacts.

```bash
$V5_RUN python analyze_gbdt_official_diagnostics_v5.py --root .
$V5_RUN python -c "from report_results import build_dashboard; build_dashboard()"
$V5_RUN python -m json.tool reports/analysis_runs/gbdt_official_ficr_diagnostics_v5.json >/dev/null
$V5_RUN python -m json.tool reports/results_manifest.json >/dev/null
test "$(stat -c %s reports/dashboard.html)" -lt 4000000
test "$(stat -c %s reports/results_manifest.json)" -lt 4000000
```

- [ ] Run `git diff --check`, inspect `git status --short`, and confirm unrelated `open/`, team report, and lockfile changes are not staged.
- [ ] Serve and visually verify the V5 route, full `YYYY-MM` labels, links, gate states, and absence of browser console errors.
- [ ] Commit only completed status and bounded aggregate artifacts.

```bash
git add docs/gbdt_weighted_ensemble_upgrade_plan_v5.md docs/dashboard_usage.md reports/analysis_runs/gbdt_*v5* reports/gbdt_official_ficr_diagnostics_v5_report_ko.md reports/dashboard.html reports/results_manifest.json
git commit -m "docs: close GBDT V5 implementation checkpoint"
```

Do not mark V5 core complete unless Phase 5 confirmatory gates and required artifacts are actually complete. A no-promotion result is valid and must be recorded explicitly.

## Review Checkpoints

1. After Task 7: metric reconciliation, duplicate policy, official peak order, boundary mass, and 60-run inventory.
2. After Task 10: detectability, cross-winter transfer, public alignment sample size, and dashboard evidence.
3. After Task 11: frozen 13- or 17-candidate catalog approval before training.
4. After Task 14: dry-run ID and compute-budget review.
5. After Task 15: 2~3 confirmatory survivors or no-promotion decision.
6. After Task 16: each information-first submission is approved and recorded before the next contrast.

## Separated Execution Commands

Diagnostics cannot silently trigger training.

```bash
# Phase 0~1
$V5_RUN python analyze_gbdt_official_diagnostics_v5.py --root .

# Phase 2 and catalog freeze
$V5_RUN python evaluate_gbdt_regime_detectability_v5.py --root .
$V5_RUN python analyze_gbdt_public_alignment_v5.py --root .
$V5_RUN python selection_gbdt_v5.py --root . --freeze

# Phase 3 dry-run, followed by separately authorized training
$V5_RUN python train_gbdt_candidates_v5.py --root . --dry-run
$V5_RUN python train_gbdt_candidates_v5.py --root .

# Phase 4
$V5_RUN python evaluate_gbdt_candidates_v5.py --root .

# Phase 5~6 only when confirmatory survivors exist
$V5_RUN python prepare_gbdt_submissions_v5.py --root . --confirmatory
$V5_RUN python prepare_gbdt_submissions_v5.py --root . --queue
```
