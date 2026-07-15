# GBDT Upgrade V5 Implementation Plan — Revision 3

> **For Codex:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to execute this plan task-by-task with the listed review gates. Do not start Phase 3 training until the Phase 2 hypothesis freeze is complete.

**Goal:** Build an official-row and FiCR-centered V5 workflow that identifies direction- and cap-specific recoverable loss, proves test-time detectability, compares cheap and complex corrections on forward-nested OOF, and produces information-first submission candidates without calendar memorization, validation-label leakage, or test-time SCADA.

**Architecture:** Phase 0~2 add pure metric, diagnostic, inference-safety, detectability, cheap-policy, lineage, and publication modules. They create no forecast run. A hashed hypothesis artifact authorizes only evidence-backed Phase 3 branches. Phase 4 freezes deterministic compositions before outer results and compares candidate and anchor on identical forward-nested keys. Phase 5 routes each survivor to an equivalent stochastic or temporal/resampling confirmation. Phase 6 prepares but does not externally submit an information-first queue.

**Tech Stack:** Python 3.10+, pandas, NumPy, scikit-learn, LightGBM, XGBoost, CatBoost, pytest, existing static HTML/JavaScript dashboard, strict JSON/CSV artifacts.

## Global execution contract

- Do not train a V5 forecast model until Tasks 1~11 pass and Task 12 writes a valid Phase 3 catalog from a hashed Phase 2 hypothesis freeze.
- Preserve `rolling_3fold_v3_frozen`, 48,265 canonical OOF rows, and the existing key fingerprint.
- Reconcile every V5 official metric with `validation_gbdt_v2.official_group_metrics`.
- Treat SCADA and residual-derived state as teacher-only; reject those columns at every inference interface.
- Define label thresholds, event prototypes, caps, operating points, weights, and conditional components on inner/outer-training history only.
- Never hard-code a year-month as a detector label or inference feature.
- Use the same correction-cap and final `[0, capacity]` clipping path in oracle, cheap policy, candidate, migration, OOF, and submission calculations.
- Preserve V2/V3/V4 artifacts. Write every V5 file to a V5-specific path.
- Keep `reports/dashboard.html` and `reports/results_manifest.json` below 4,000,000 bytes.
- Preserve unrelated workspace files and stage only the files named by each task.
- Run `git diff --check` and the task-specific tests before every task commit.

At the start of each implementation shell:

```bash
export V5_RUN="uv run --with pytest --with scikit-learn --with openpyxl --with lightgbm --with catboost --with xgboost-cpu"
```

## Frozen inputs

```text
reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv
reports/artifacts/gbdt_weighted_ensemble_v3/fold_metrics.csv
reports/runs/gbdt_weighted_ensemble_v3.json
reports/runs/*.json
reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4*.csv
reports/official_scores.json
reports/submissions/gbdt_v4_submission_registry.csv
reports/submissions/gbdt_v4_submission_registry.json
reports/submissions/gbdt_v4_info_g2_no_lgb_mixed_actual_result.json
reports/submissions/gbdt_v4_confirm_g3_xgb_a250_actual_result.json
reports/submissions/gbdt_v4_confirm_g2_cat_a185_actual_result.json
open/sample_submission.csv
```

Primary analysis run ID: `gbdt_official_ficr_diagnostics_v5`.

## Task 1: Add deterministic V5 fixtures

**Files:**

- Create: `tests/fixtures_gbdt_v5.py`
- Test: `tests/test_fixtures_gbdt_v5.py`

**Step 1: Write the failing fixture tests**

The fixture must include:

- exact 4%, 6%, 8%, 10%, 15%, and 20% capacity errors
- equal-magnitude overprediction and underprediction
- lower-bound, upper-bound, and simultaneous cap/capacity clipping cases
- one timestamp repeated in two folds
- three targets aligned and one target non-official
- shared blocks `S1`, `S2`, `S3`
- winter boundary timestamps
- eligible and ineligible event days
- inference-safe NWP columns and explicit teacher-only columns

```python
def test_boundary_fixture_has_both_directions_and_exact_thresholds() -> None:
    frame = boundary_fixture()
    assert set(frame["signed_error_rate_expected"]) >= {
        -0.20, -0.08, -0.06, -0.04, 0.04, 0.06, 0.08, 0.20
    }


def test_shared_fixture_contains_minimum_official_target_cases() -> None:
    frame = shared_state_fixture()
    counts = frame.groupby("forecast_kst_dtm")["is_official_expected"].sum()
    assert {1, 2, 3}.issubset(set(counts))
```

**Step 2: Run the tests to verify failure**

```bash
$V5_RUN pytest -q tests/test_fixtures_gbdt_v5.py
```

Expected: FAIL because `tests/fixtures_gbdt_v5.py` does not exist.

**Step 3: Implement the fixtures**

Expose:

```python
CAPACITY: dict[str, float]
boundary_fixture() -> pd.DataFrame
clipping_fixture() -> pd.DataFrame
duplicate_fold_fixture() -> pd.DataFrame
shared_state_fixture() -> pd.DataFrame
event_day_fixture() -> pd.DataFrame
temporal_block_fixture() -> pd.DataFrame
```

**Step 4: Verify and commit**

```bash
$V5_RUN pytest -q tests/test_fixtures_gbdt_v5.py
git diff --check
git add tests/fixtures_gbdt_v5.py tests/test_fixtures_gbdt_v5.py
git commit -m "test: add deterministic GBDT V5 fixtures"
```

Expected: PASS.

## Task 2: Implement the official/FiCR metric contract

**Files:**

- Create: `metrics_gbdt_v5.py`
- Create: `tests/test_metrics_gbdt_v5.py`

**Interfaces:**

```python
official_mask(target: str, actual: np.ndarray) -> np.ndarray
signed_error_rate(target: str, actual: np.ndarray, prediction: np.ndarray) -> np.ndarray
absolute_error_rate(target: str, actual: np.ndarray, prediction: np.ndarray) -> np.ndarray
ficr_class(rates: np.ndarray) -> np.ndarray
error_rate_band(rates: np.ndarray) -> pd.Categorical
capacity_normalized_bias(frame: pd.DataFrame) -> float
apply_capped_correction(
    target: str,
    prediction: np.ndarray,
    raw_delta: np.ndarray,
    cap_fraction: float,
) -> tuple[np.ndarray, np.ndarray]
summarize_official_metrics(frame: pd.DataFrame) -> dict[str, float]
summarize_directional_boundary_mass(frame: pd.DataFrame) -> pd.DataFrame
summarize_cap_recovery(frame: pd.DataFrame, caps: tuple[float, ...]) -> pd.DataFrame
optimistic_boundary_gain_ceiling(frame: pd.DataFrame) -> float
actual_weighted_migration(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame
reconcile_migration_delta(before: pd.DataFrame, after: pd.DataFrame) -> float
```

**Step 1: Write failing contract tests**

Cover:

- `0.06` and `0.08` inclusive boundaries
- positive signed error means overprediction
- direction-split near-6, near-8, and hard-tail mass
- capacity-normalized bias equals `mean(prediction - actual) / capacity`
- cap 1%, 2%, 3% recoverability
- cap3 oracle gain `>=` cap2 `>=` cap1
- lower, upper, and simultaneous cap/capacity clipping
- migration row count and actual mass conservation
- migration settlement delta equals direct FiCR delta within `1e-12`
- V2 reconciliation for every target

```python
def test_ficr_class_uses_inclusive_boundaries() -> None:
    rates = np.array([0.0, 0.06, 0.0600001, 0.08, 0.0800001])
    assert ficr_class(rates).tolist() == [4, 4, 3, 3, 0]


def test_oracle_gain_is_monotone_in_cap() -> None:
    result = summarize_cap_recovery(boundary_fixture(), caps=(0.01, 0.02, 0.03))
    gain = result.groupby("cap_fraction")["oracle_gain_under_cap"].sum()
    assert gain.loc[0.03] >= gain.loc[0.02] >= gain.loc[0.01]
```

**Step 2: Run the tests to verify failure**

```bash
$V5_RUN pytest -q tests/test_metrics_gbdt_v5.py
```

Expected: FAIL on missing module.

**Step 3: Implement one pure source of truth**

No file I/O is allowed in `metrics_gbdt_v5.py`. Add:

```python
FROZEN_V5_CONSTANTS = {
    "robust_score_tolerance": -0.0005,
    "mean_score_material_gain": 0.0003,
    "ficr_material_gain": 0.0006,
    "minimum_material_oracle_gain": 0.0012,
    "worst_target_score_tolerance": -0.0010,
    "worst_hard_cohort_score_tolerance": -0.0020,
    "prediction_volume_warning_fraction": 0.05,
    "prediction_volume_block_fraction": 0.10,
    "g3_near_zero_threshold": 0.04,
}
```

Cap recovery rows must be long-format with:

```text
target, cohort, cap_fraction, correction_direction, transition,
recoverable_actual_mass, recoverable_value, oracle_gain_under_cap,
recoverable_probability, expected_recoverable_value
```

`transition` is one of `3_to_4`, `0_to_3`, or `0_to_4`; the mutually
exclusive transition probabilities are `q34`, `q03`, and `q04`.

Directional bands are frozen as `(+0.06, +0.07]`, `[-0.07, -0.06)`,
`(+0.08, +0.10]`, `[-0.10, -0.08)`, above `+0.20`, and below `-0.20`.

**Step 4: Verify and commit**

```bash
$V5_RUN pytest -q tests/test_metrics_gbdt_v5.py
git diff --check
git add metrics_gbdt_v5.py tests/test_metrics_gbdt_v5.py
git commit -m "feat: add GBDT V5 official FiCR metrics"
```

Expected: PASS.

## Task 3: Implement fold-safe official diagnostics

**Files:**

- Create: `diagnostics_gbdt_v5.py`
- Create: `tests/test_diagnostics_gbdt_v5.py`

**Interfaces:**

```python
audit_canonical_oof_keys(frame: pd.DataFrame) -> dict[str, object]
canonicalize_duplicate_oof(frame: pd.DataFrame) -> pd.DataFrame
official_year_month(frame: pd.DataFrame) -> pd.DataFrame
official_top_days(frame: pd.DataFrame, top_n: int = 5) -> pd.DataFrame
daily_official_ficr_loss(frame: pd.DataFrame) -> pd.DataFrame
ficr_class_disagreement(predictions: pd.DataFrame) -> pd.DataFrame
conditional_residual_correlation(
    predictions: pd.DataFrame,
    cohort_masks: Mapping[str, pd.Series],
) -> pd.DataFrame
```

**Step 1: Write failing tests**

- Duplicate timestamps cannot be double-counted in top-day totals.
- Canonicalization preserves one prediction per target/timestamp and records the policy.
- Official monthly metrics use official rows only.
- Conditional correlation requires identical target/timestamp masks.
- FiCR disagreement can be non-zero even when residual correlation is high.

**Step 2: Run the tests**

```bash
$V5_RUN pytest -q tests/test_diagnostics_gbdt_v5.py
```

Expected: FAIL on missing module.

**Step 3: Implement and verify**

Reuse V4 source normalization only where the schema contract is identical. Do not import V4 monthly score logic.

```bash
$V5_RUN pytest -q tests/test_diagnostics_gbdt_v5.py
git diff --check
git add diagnostics_gbdt_v5.py tests/test_diagnostics_gbdt_v5.py
git commit -m "feat: add fold-safe GBDT V5 diagnostics"
```

## Task 4: Add decomposition, consensus, and cheap-policy primitives

**Files:**

- Modify: `diagnostics_gbdt_v5.py`
- Modify: `tests/test_diagnostics_gbdt_v5.py`

**Interfaces:**

```python
ten_percent_generation_bin(actual_cf: pd.Series) -> pd.Categorical
generation_decomposition(
    frame: pd.DataFrame,
    focus_mask: pd.Series,
    baseline_mode: Literal[
        "same_fold_other_months",
        "cold_season",
        "same_calendar_month_cross_fold",
        "matched_cf_weather",
    ],
) -> dict[str, float]
consensus_units(run_table: pd.DataFrame, residual_corr: pd.DataFrame) -> pd.DataFrame
family_winner_map(predictions: pd.DataFrame, masks: Mapping[str, pd.Series]) -> pd.DataFrame
evaluate_oracle_policy(frame: pd.DataFrame, cap_fraction: float) -> dict[str, float]
select_constant_policy(
    inner: pd.DataFrame,
    cap_fraction: float,
    grid: tuple[float, ...],
) -> dict[str, float]
fit_linear_policy(inner: pd.DataFrame, cap_fraction: float) -> dict[str, float]
apply_frozen_policy(outer: pd.DataFrame, policy: Mapping[str, object]) -> pd.DataFrame
```

**Step 1: Write failing tests**

- 10% bins reconcile exactly to official actual mass.
- Every baseline mode uses only allowed rows.
- Matched baseline never uses teacher-only weather at inference.
- Cheap parameters selected on inner data remain unchanged after outer residuals change.
- Cheap objective rejects `1-nMAE delta < -0.0005`, non-positive migration, cap violations, and hard-guard failures.
- Tie within `1e-6` resolves by FiCR, migration, smaller correction.

**Step 2: Implement the frozen grids**

```python
CONSTANT_CORRECTION_GRID = (
    -0.03, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.03
)
CAP_GRID = (0.01, 0.02, 0.03)
```

Linear correction is `clip(a + b * predicted_cf, -cap, +cap)` and passes through `apply_capped_correction`.

**Step 3: Verify and commit**

```bash
$V5_RUN pytest -q tests/test_diagnostics_gbdt_v5.py
git diff --check
git add diagnostics_gbdt_v5.py tests/test_diagnostics_gbdt_v5.py
git commit -m "feat: add V5 decomposition and cheap policy bounds"
```

## Task 5: Enforce teacher-only and inference-safe contexts

**Files:**

- Create: `regime_context_gbdt_v5.py`
- Create: `tests/test_regime_context_gbdt_v5.py`

**Interfaces:**

```python
build_teacher_context(source: pd.DataFrame) -> pd.DataFrame
build_inference_context(
    source: pd.DataFrame,
    base_predictions: pd.DataFrame,
) -> pd.DataFrame
validate_inference_columns(columns: Sequence[str]) -> None
align_cross_target_predictions(predictions: pd.DataFrame) -> pd.DataFrame
assert_oof_test_schema_parity(oof: pd.DataFrame, test: pd.DataFrame) -> None
```

**Step 1: Write failing leakage tests**

Reject columns matching or aliasing:

```text
actual, actual_cf, residual, signed_error_rate, absolute_error_rate,
ficr_class, boundary_band, shared_hard_state, event_label,
scada_wind, scada_high_wind
```

Allow timestamp-aligned:

```text
GFS/LDAPS wind, direction, spread, ramp, calendar features,
base predictions, family disagreement, stopped probability,
pred_cf_g1, pred_cf_g2, raw/absolute G1-G2 differences,
Cat/LGB/XGB-specific G1-G2 spreads
```

**Step 2: Run, implement, and verify**

```bash
$V5_RUN pytest -q tests/test_regime_context_gbdt_v5.py
```

Expected first run: FAIL. After implementation:

```bash
$V5_RUN pytest -q tests/test_regime_context_gbdt_v5.py
git diff --check
git add regime_context_gbdt_v5.py tests/test_regime_context_gbdt_v5.py
git commit -m "feat: enforce V5 inference-safe regime context"
```

## Task 6: Publish Phase 0~1 official/FiCR diagnostics

**Files:**

- Create: `analyze_gbdt_official_diagnostics_v5.py`
- Create: `tests/test_analyze_gbdt_official_diagnostics_v5.py`

**Step 1: Write failing integration tests**

Verify:

- 60 compatible existing OOF runs are discovered and classified without silently dropping failures
- 48,265 canonical anchor rows and unchanged fingerprint
- metric contract JSON contains all frozen constants
- every declared CSV exists and has a fixed schema
- no row-level predictions enter bounded dashboard JSON
- report states target-specific winter availability honestly

**Step 2: Implement the CLI**

```bash
$V5_RUN python analyze_gbdt_official_diagnostics_v5.py \
  --anchor-run-id gbdt_weighted_ensemble_v3 \
  --run-id gbdt_official_ficr_diagnostics_v5
```

Write:

```text
reports/analysis_runs/gbdt_official_ficr_diagnostics_v5.json
reports/analysis_runs/gbdt_v5_metric_contract.json
reports/analysis_runs/gbdt_v5_official_year_month.csv
reports/analysis_runs/gbdt_v5_ficr_buckets.csv
reports/analysis_runs/gbdt_v5_recoverable_ficr_mass.csv
reports/analysis_runs/gbdt_v5_directional_boundary_mass.csv
reports/analysis_runs/gbdt_v5_cap_recovery.csv
reports/analysis_runs/gbdt_v5_ficr_migration.csv
reports/analysis_runs/gbdt_v5_official_top_days.csv
reports/analysis_runs/gbdt_v5_official_generation_decomposition.csv
reports/analysis_runs/gbdt_v5_baseline_sensitivity.csv
reports/analysis_runs/gbdt_v5_peak_cohort_drilldowns.csv
reports/analysis_runs/gbdt_v5_conditional_correlation.csv
reports/analysis_runs/gbdt_v5_ficr_class_disagreement.csv
reports/analysis_runs/gbdt_v5_family_winners.csv
reports/gbdt_official_ficr_diagnostics_v5_report_ko.md
```

**Step 3: Verify tests and schemas**

```bash
$V5_RUN pytest -q tests/test_analyze_gbdt_official_diagnostics_v5.py
$V5_RUN python -m json.tool reports/analysis_runs/gbdt_v5_metric_contract.json >/dev/null
git diff --check
git add analyze_gbdt_official_diagnostics_v5.py tests/test_analyze_gbdt_official_diagnostics_v5.py
git commit -m "feat: publish GBDT V5 official diagnostics"
```

Do not commit generated reports until Task 11's bounded publication review.

## Task 7: Implement labels and operational detectability

**Files:**

- Create: `evaluate_gbdt_regime_detectability_v5.py`
- Create: `tests/test_evaluate_gbdt_regime_detectability_v5.py`

**Interfaces:**

```python
fit_boundary_multiclass_descriptive(
    outer_train: pd.DataFrame,
) -> FittedDetector
make_recoverable_failure_label(
    frame: pd.DataFrame,
    cap_fraction: float,
    direction: Literal["over", "under"],
) -> pd.Series
make_shared_state_label(frame: pd.DataFrame, block: str) -> pd.Series
make_g3_sign_label(frame: pd.DataFrame) -> pd.Series
fit_operational_detector(
    outer_train: pd.DataFrame,
    label: pd.Series,
    feature_columns: Sequence[str],
) -> FittedDetector
score_operating_points(
    detector: FittedDetector,
    outer_valid: pd.DataFrame,
    cap_fraction: float,
    direction: str,
    budgets: tuple[float, ...] = (0.05, 0.10),
) -> pd.DataFrame
```

The exact operational label name stored in artifacts is
`recoverable_failure_under_cap_c_direction`. It is separate from the
descriptive three-class target.

**Step 1: Write failing label tests**

- Descriptive probabilities are `p4`, `p3`, `p0` and sum to one.
- `expected_ficr_loss = p3 + 4*p0`.
- Multiclass AUC never opens a candidate branch.
- Binary target is cap- and direction-specific.
- Loss-capture denominator matches the same cap and direction.
- Shared label contains no month feature, requires same held-out role and at least two official targets.
- G3 near-zero is frozen at absolute 4%.
- Changing outer-valid residuals may change evaluation labels but cannot change trained thresholds, model, operating point, or predictions.

**Step 2: Add exact temporal blocks**

```python
WINTER_BLOCKS = {
    "winter_2022_23": ("2022-12-01", "2023-03-01"),
    "winter_2023_24": ("2023-12-01", "2024-03-01"),
    "winter_2024_25": ("2024-12-01", "2025-03-01"),
}
SHARED_BLOCKS = {
    "S1": ("2023-07-01", "2024-01-01"),
    "S2": ("2024-01-01", "2024-07-01"),
    "S3": ("2024-07-01", "2025-01-01"),
}
```

G1/G2 may report only the available partial winter transfer. G3 returns `NOT_AVAILABLE` for cross-winter. Shared evaluation is `S1 -> S2` and `S1+S2 -> S3`.

**Step 3: Implement, verify, and commit**

```bash
$V5_RUN pytest -q tests/test_evaluate_gbdt_regime_detectability_v5.py
git diff --check
git add evaluate_gbdt_regime_detectability_v5.py tests/test_evaluate_gbdt_regime_detectability_v5.py
git commit -m "feat: add V5 operational regime detectability"
```

## Task 8: Add event consensus, transfer, and cheap-policy evaluation

**Files:**

- Modify: `evaluate_gbdt_regime_detectability_v5.py`
- Modify: `tests/test_evaluate_gbdt_regime_detectability_v5.py`

**Interfaces:**

```python
define_eligible_event_days(outer_train: pd.DataFrame) -> pd.DataFrame
mark_family_hard_days(outer_train: pd.DataFrame) -> pd.DataFrame
event_consensus(
    family_days: pd.DataFrame,
    residual_clusters: pd.DataFrame,
) -> pd.DataFrame
evaluate_temporal_transfer(spec: Mapping[str, object]) -> pd.DataFrame
evaluate_cheap_policy_ladder(spec: Mapping[str, object]) -> pd.DataFrame
gate_detector(operating_points: pd.DataFrame) -> dict[str, object]
```

**Step 1: Write failing tests**

Event eligibility:

```text
official_rows >= 12
actual_mass >= max(1.2 * capacity, outer_train_daily_actual_mass_q10)
family hard threshold = outer_train daily FiCR-loss q90
```

Tests reject low-row, low-mass, and anchor-only events; accept 2-of-3 family or at least two independent-cluster consensus. Learned quantiles must not change when outer-valid rows change.

Detector strong gate:

```text
binary ROC-AUC >= 0.75
PR-AUC lift >= 1.5
every held-out block AUC >= 0.65
applicable temporal direction stable
budget precision lift >= 1.5
top-10% cap-matched loss capture >= 0.25
```

**Step 2: Implement output CLIs**

```bash
$V5_RUN python evaluate_gbdt_regime_detectability_v5.py \
  --analysis-run-id gbdt_official_ficr_diagnostics_v5 \
  --output-dir reports/analysis_runs
```

Write:

```text
reports/analysis_runs/gbdt_v5_high_wind_proxy.csv
reports/analysis_runs/gbdt_v5_event_detectability.csv
reports/analysis_runs/gbdt_v5_detector_operating_points.csv
reports/analysis_runs/gbdt_v5_event_consensus.csv
reports/analysis_runs/gbdt_v5_cheap_policy_bounds.csv
reports/analysis_runs/gbdt_v5_temporal_transfer.csv
```

`gbdt_v5_cheap_policy_bounds.csv` must publish
`optimistic_boundary_gain_ceiling`, `oracle_gain_under_cap`,
`cross_fitted_feasible_gain`, and `oracle_feasible_gap` under the same cap,
direction, clipping, and outer-evaluation population.

**Step 3: Verify and commit**

```bash
$V5_RUN pytest -q tests/test_evaluate_gbdt_regime_detectability_v5.py
git diff --check
git add evaluate_gbdt_regime_detectability_v5.py tests/test_evaluate_gbdt_regime_detectability_v5.py
git commit -m "feat: gate V5 events and cheap policies"
```

## Task 9: Freeze the Phase 2 hypotheses

**Files:**

- Create: `freeze_gbdt_hypotheses_v5.py`
- Create: `tests/test_freeze_gbdt_hypotheses_v5.py`

**Artifact:** `reports/analysis_runs/gbdt_v5_hypothesis_freeze.json`

**Step 1: Write failing immutability tests**

The artifact freezes per branch:

```text
branch_id, target_scope, audit_cohorts, label_rule, correction_direction,
feature_allowlist, cap_grid, primary_metric, correction_budgets,
score_guards, migration_guard, distribution_guards,
cheap_policy_result, authorized_complexity, actual_status,
actual_scope, reopening_rule, evidence_sha256
```

Reject post-freeze changes to direction, label threshold, feature allowlist, cap, metric, guard, or evidence hash unless `catalog_version` changes and `status=exploratory`.

The three Revision 3 decisions must be frozen exactly as `G2_LGB_GLOBAL_REMOVAL_CURRENT_V3_BLEND=CLOSED_BY_ACTUAL`, `G2_CAT_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT25=CLOSED_BY_ACTUAL_NO_MATERIAL`, and `G3_XGB_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT35=CLOSED_BY_ACTUAL_NO_MATERIAL`. Tests must reject an adjacent global alpha or full-removal branch while accepting a new inference-safe regime mechanism that satisfies the recorded reopening rule.

**Step 2: Implement branch decisions**

```text
close if oracle_gain_under_cap < 0.0012
cheap_only if cheap FiCR gain >= 0.0006,
              migration positive,
              all guards pass,
              cheap/oracle >= 0.80
complex_allowed if remaining oracle gap >= 0.0006
                and detector gate passes
```

**Step 3: Verify the CLI and commit**

```bash
$V5_RUN pytest -q tests/test_freeze_gbdt_hypotheses_v5.py
$V5_RUN python freeze_gbdt_hypotheses_v5.py \
  --analysis-dir reports/analysis_runs \
  --output reports/analysis_runs/gbdt_v5_hypothesis_freeze.json
$V5_RUN python -m json.tool reports/analysis_runs/gbdt_v5_hypothesis_freeze.json >/dev/null
git diff --check
git add freeze_gbdt_hypotheses_v5.py tests/test_freeze_gbdt_hypotheses_v5.py
git commit -m "feat: freeze GBDT V5 hypotheses"
```

## Task 10: Implement public lineage and dual benchmarks

**Files:**

- Create: `analyze_gbdt_public_alignment_v5.py`
- Create: `tests/test_analyze_gbdt_public_alignment_v5.py`

**Interfaces:**

```python
build_lineage_id(record: Mapping[str, object]) -> str | None
cluster_prediction_deltas(
    predictions: pd.DataFrame,
    threshold: float = 0.995,
) -> pd.DataFrame
effective_independent_count(lineages: pd.DataFrame) -> int
lineage_bootstrap_spearman(
    frame: pd.DataFrame,
    n_bootstrap: int = 2000,
) -> dict[str, float]
leave_one_lineage_out_sign(frame: pd.DataFrame) -> pd.DataFrame
build_dual_benchmark_registry(workspace: Path) -> dict[str, object]
```

**Step 1: Write failing tests**

- Lineage includes root SHA, base family, target scope, mechanism, feature lineage, training-data lineage.
- Missing lineage fields remain visible as `untraceable` but do not fit correlation.
- Absolute delta correlation `>=0.995` merges effective clusters.
- `effective_count = min(unique_lineages, delta_clusters)`.
- Under 8 publishes warning; 8~14 directional only; 15+ stable metrics may tie-break.
- Bootstrap CI, rank direction, and leave-one-lineage sign are present.
- Missing team-best file remains `metadata_only` and prohibits diversity.
- The registry contains 11 scored records and the three Revision 3 evidence JSON files reconcile to their submission SHA256, parent V3 metrics, component deltas, and official score formula within `5e-11`.
- The three new prediction-delta vectors are distinct from one another under the `0.995` clustering threshold; the analyzer still computes the effective count over all traceable records before permitting any public tie-break.

**Step 2: Implement and verify**

```bash
$V5_RUN pytest -q tests/test_analyze_gbdt_public_alignment_v5.py
$V5_RUN python analyze_gbdt_public_alignment_v5.py \
  --registry reports/submissions/gbdt_v4_submission_registry.csv \
  --anchor-run-id gbdt_weighted_ensemble_v3
```

Write:

```text
reports/analysis_runs/gbdt_v5_public_alignment.csv
reports/analysis_runs/gbdt_v5_public_lineages.csv
reports/benchmarks/gbdt_v5_dual_benchmark.json
```

```bash
git diff --check
git add analyze_gbdt_public_alignment_v5.py tests/test_analyze_gbdt_public_alignment_v5.py
git commit -m "feat: audit V5 public lineages and benchmarks"
```

## Task 11: Publish the reviewed Phase 0~2 evidence

**Files:**

- Modify: `reports/dashboard.html`
- Modify: `reports/results_manifest.json`
- Modify: `docs/dashboard_usage.md`
- Create: `tests/test_v5_dashboard_scope.py`

**Step 1: Write failing dashboard tests**

Require one bounded V5 view with:

- official versus all-row peaks
- directional boundary and cap recovery
- FiCR migration
- conditional correlation and class disagreement
- event/detector operating points
- cheap/oracle/feasible comparison
- temporal availability
- public effective count and dual benchmark artifact status
- Revision 3 actual-delta table and scoped `CLOSED_BY_ACTUAL` status/reopening rule
- Phase gate and run budget

Reject row-level data in embedded JSON, missing artifact links, truncated `YYYY-MM` labels, and files over 4,000,000 bytes.

**Step 2: Generate and review artifacts**

Run Tasks 6, 8, 9, and 10 CLIs. Inspect every generated CSV/JSON schema and the Korean report before adding it to the manifest.

**Step 3: Update dashboard and manifest**

Use existing V4 bounded payload patterns. Do not add one route per candidate.

**Step 4: Verify and commit**

```bash
$V5_RUN pytest -q \
  tests/test_analyze_gbdt_official_diagnostics_v5.py \
  tests/test_evaluate_gbdt_regime_detectability_v5.py \
  tests/test_freeze_gbdt_hypotheses_v5.py \
  tests/test_analyze_gbdt_public_alignment_v5.py \
  tests/test_v5_dashboard_scope.py
$V5_RUN python -m json.tool reports/results_manifest.json >/dev/null
test "$(wc -c < reports/dashboard.html)" -lt 4000000
test "$(wc -c < reports/results_manifest.json)" -lt 4000000
git diff --check
git add \
  reports/dashboard.html reports/results_manifest.json docs/dashboard_usage.md \
  reports/analysis_runs/gbdt_v5_*.csv \
  reports/analysis_runs/gbdt_v5_*.json \
  reports/analysis_runs/gbdt_official_ficr_diagnostics_v5.json \
  reports/benchmarks/gbdt_v5_dual_benchmark.json \
  reports/gbdt_official_ficr_diagnostics_v5_report_ko.md \
  tests/test_v5_dashboard_scope.py
git commit -m "docs: publish GBDT V5 diagnostic evidence"
```

## Task 12: Freeze the Phase 3 candidate catalog

**Files:**

- Create: `build_gbdt_candidate_catalog_v5.py`
- Create: `reports/gbdt_v5_candidate_catalog.json`
- Create: `tests/test_build_gbdt_candidate_catalog_v5.py`
- Create: `tests/test_gbdt_v5_candidate_catalog.py`

**Step 1: Write failing catalog tests**

The catalog must:

- reference the exact hypothesis-freeze SHA256
- include only `open` or `cheap_only` branches
- give each group at most one boundary slot
- use mechanism-specific IDs
- contain no year-month feature, actual, residual, FiCR class, or SCADA inference column
- cap the shared route at 13 and group-specific route at 17
- exclude the closed G2 global LGB-removal, G2 Cat global-alpha, and G3 XGB global-alpha hypotheses
- require a new mechanism lineage plus the exact recorded reopening rule before any scoped closure can re-enter an exploratory catalog

Valid boundary IDs:

```text
gbdt_v5_boundary_risk_g1_tiny
gbdt_v5_boundary_constant_g1_tiny
gbdt_v5_boundary_linear_g1_tiny
```

with equivalent G2/G3 IDs.

**Step 2: Generate the catalog without training**

```bash
$V5_RUN python build_gbdt_candidate_catalog_v5.py \
  --hypothesis-freeze reports/analysis_runs/gbdt_v5_hypothesis_freeze.json \
  --output reports/gbdt_v5_candidate_catalog.json
```

Expected: catalog and run-count audit only; no model or prediction artifact.

**Step 3: Verify and commit**

```bash
$V5_RUN pytest -q \
  tests/test_build_gbdt_candidate_catalog_v5.py \
  tests/test_gbdt_v5_candidate_catalog.py
$V5_RUN python -m json.tool reports/gbdt_v5_candidate_catalog.json >/dev/null
git diff --check
git add \
  build_gbdt_candidate_catalog_v5.py reports/gbdt_v5_candidate_catalog.json \
  tests/test_build_gbdt_candidate_catalog_v5.py \
  tests/test_gbdt_v5_candidate_catalog.py
git commit -m "chore: freeze GBDT V5 candidate catalog"
```

## Task 13: Implement boundary and broad calibration

**Files:**

- Create: `calibration_gbdt_v5.py`
- Create: `tests/test_calibration_gbdt_v5.py`

**Interfaces:**

```python
fit_boundary_risk_detector(
    outer_train: pd.DataFrame,
    spec: Mapping[str, object],
) -> FittedCalibration
fit_broad_regime_calibration(
    outer_train: pd.DataFrame,
    spec: Mapping[str, object],
) -> FittedCalibration
apply_calibration(
    model: FittedCalibration,
    inference_frame: pd.DataFrame,
) -> pd.DataFrame
summarize_gate_coverage_shift(
    oof_predictions: pd.DataFrame,
    test_predictions: pd.DataFrame,
) -> pd.DataFrame
```

**Step 1: Write failing TDD tests**

- Detector sees inference-safe features only.
- Actual boundary class is never read at inference.
- Label, features, cap, and operating point equal the freeze artifact.
- Every correction uses the common clipping function.
- Shared detector uses one gate with group-specific coefficients.
- Shared route fails when pairwise correlation-rise or bootstrap gates fail.
- Gate coverage WARN/BLOCK uses OR, not AND.

```text
WARN: abs shift > max(0.02, 2*IQR) OR ratio outside [0.5, 2.0]
BLOCK: abs shift > max(0.05, 3*IQR) OR ratio outside [1/3, 3]
ratio = (test + 0.005) / (OOF median + 0.005)
```

**Step 2: Implement, verify, and commit**

```bash
$V5_RUN pytest -q tests/test_calibration_gbdt_v5.py
git diff --check
git add calibration_gbdt_v5.py tests/test_calibration_gbdt_v5.py
git commit -m "feat: add V5 boundary and broad calibration"
```

## Task 14: Implement G2 event and G3 sign experts

**Files:**

- Create: `experts_gbdt_v5.py`
- Create: `tests/test_experts_gbdt_v5.py`

**Interfaces:**

```python
fit_event_detector(outer_train: pd.DataFrame, spec: Mapping[str, object]) -> FittedExpert
fit_event_correction(outer_train: pd.DataFrame, spec: Mapping[str, object]) -> FittedExpert
fit_g3_sign_classifier(outer_train: pd.DataFrame, spec: Mapping[str, object]) -> FittedExpert
fit_sign_conditional_magnitude(
    outer_train: pd.DataFrame,
    sign_model: FittedExpert,
    spec: Mapping[str, object],
) -> FittedExpert
apply_expert(model: FittedExpert, inference_frame: pd.DataFrame) -> pd.DataFrame
```

**Step 1: Write failing tests**

- Event branch refuses anchor-only and ineligible-day evidence.
- Event label/prototype is outer-training-only.
- High-wind gate uses NWP proxy, never SCADA wind.
- G3 classes use the frozen 4% threshold.
- Sign magnitude is capped and routed through common clipping.
- Outer-valid labels cannot change fitted predictions.

**Step 2: Implement, verify, and commit**

```bash
$V5_RUN pytest -q tests/test_experts_gbdt_v5.py
git diff --check
git add experts_gbdt_v5.py tests/test_experts_gbdt_v5.py
git commit -m "feat: add V5 event and sign experts"
```

## Task 15: Implement adaptive weights, candidate runner, and gates

**Files:**

- Create: `weights_gbdt_v5.py`
- Create: `train_gbdt_candidates_v5.py`
- Create: `evaluate_gbdt_candidates_v5.py`
- Create: `tests/test_weights_gbdt_v5.py`
- Create: `tests/test_train_gbdt_candidates_v5.py`
- Create: `tests/test_evaluate_gbdt_candidates_v5.py`

**Step 1: Write failing tests**

- Weights are target/group and 10%-CF-bin specific but use actual CF only at training.
- G1/G3 weights may depend on generation bin, boundary risk, or an inference-safe regime, but may not launch an adjacent G2 Cat or G3 XGB global alpha sweep.
- The current G2 LGB Mixed 50% source remains the Phase 3 anchor; Task 15 must not add a G2 global weight sweep.
- Candidate runner executes exactly the frozen catalog, no hidden sweep.
- OOF and test schemas match.
- Candidate artifact records hypothesis SHA, catalog SHA, seed, cap, features, source fingerprints.
- Selection applies all frozen guards before score ranking.
- Prediction volume >5% is WARN/aggressive-only; >10% rejects.
- Migration non-positive, cap violation, gate BLOCK, or hypothesis mismatch rejects.
- A complex branch must materially outperform its cheap authorized policy.

The frozen candidate hierarchy is:

```text
1. nested robust delta >= -0.0005
2. nested mean gain >= +0.0003
   OR Pareto FiCR gain >= +0.0006 with the 1-nMAE guard
3. actual-weighted migration net positive
4. worst-target delta >= -0.0010
5. worst-hard-cohort delta >= -0.0020
6. target prediction-volume move >5% WARN, >10% reject
7. correction cap, final clipping, schema, and hypothesis hash valid
8. complex candidate materially better than the authorized cheap policy
```

**Step 2: Implement dry-run first**

```bash
$V5_RUN python train_gbdt_candidates_v5.py \
  --catalog reports/gbdt_v5_candidate_catalog.json \
  --dry-run
```

Expected: exact count at or below 13 shared / 17 group-specific, zero training output.

**Step 3: Implement the authorized training path**

The later execution command is:

```bash
$V5_RUN python train_gbdt_candidates_v5.py \
  --catalog reports/gbdt_v5_candidate_catalog.json \
  --train
$V5_RUN python evaluate_gbdt_candidates_v5.py \
  --catalog reports/gbdt_v5_candidate_catalog.json
```

The evaluator writes `reports/analysis_runs/gbdt_v5_gate_coverage_shift.csv`
with OOF/fold/test gate coverage, gate-probability and correction-magnitude
distributions, predicted CF, target volume, and clipping frequency.

Do not run `--train` while authoring or reviewing this plan.

**Step 4: Verify and commit**

```bash
$V5_RUN pytest -q \
  tests/test_weights_gbdt_v5.py \
  tests/test_train_gbdt_candidates_v5.py \
  tests/test_evaluate_gbdt_candidates_v5.py
git diff --check
git add \
  weights_gbdt_v5.py train_gbdt_candidates_v5.py evaluate_gbdt_candidates_v5.py \
  tests/test_weights_gbdt_v5.py tests/test_train_gbdt_candidates_v5.py \
  tests/test_evaluate_gbdt_candidates_v5.py
git commit -m "feat: add catalog-driven GBDT V5 candidates"
```

## Task 16: Freeze and evaluate forward-nested compositions

**Files:**

- Create: `conditional_ensemble_gbdt_v5.py`
- Create: `configs/gbdt_v5_composition_catalog.json`
- Create: `tests/test_conditional_ensemble_gbdt_v5.py`
- Create: `tests/test_gbdt_v5_composition_catalog.py`

**Interfaces:**

```python
freeze_composition_catalog(
    candidate_artifacts: Sequence[Path],
    output: Path,
) -> dict[str, object]
optimize_inner_composition(
    inner: pd.DataFrame,
    spec: Mapping[str, object],
) -> dict[str, object]
evaluate_outer_composition(
    outer: pd.DataFrame,
    frozen_choice: Mapping[str, object],
) -> pd.DataFrame
evaluate_forward_nested(
    predictions: pd.DataFrame,
    catalog: Mapping[str, object],
) -> pd.DataFrame
```

**Step 1: Write failing catalog and isolation tests**

- Catalog has 16~30 deterministic compositions and is hashed before F2/F3 or S2/S3 results.
- Post-result additions require a new exploratory version.
- G12/G3 use F1→F2, F1+F2→F3.
- Shared uses S1→S2, S1+S2→S3.
- No outer row chooses its own component, weight, threshold, or cap.
- Candidate and anchor evaluation keys are identical.
- Nested-anchor parity test fails on one-row mismatch.
- Two-block robust is named `nested_target_robust`, not legacy robust.
- Full-OOF refit score is descriptive only.
- A component-level PASS cannot bypass final-composition evaluation; the G3 XGB A2.50 fixture must reproduce the rule that a component PASS followed by a composition FAIL is not promotable.
- Any G2 LGB weight departure is a frozen inference-safe conditional composition selected on inner history, applied only to its gated regime, and evaluated against the 50% anchor on identical outer keys.

**Step 2: Implement frozen selection fields**

```text
candidate_nested_F2_F3_score
anchor_nested_F2_F3_score
delta_nested_F2_F3
nested_target_robust
candidate_full_oof_refit_score_descriptive
anchor_full_oof_score_descriptive
```

First apply all guards, then maximize `delta_nested_F2_F3`. Tie order: nested FiCR, migration value, fewer components, smaller correction.

**Step 3: Run tests and the later evaluation CLI**

```bash
$V5_RUN pytest -q \
  tests/test_conditional_ensemble_gbdt_v5.py \
  tests/test_gbdt_v5_composition_catalog.py
$V5_RUN python conditional_ensemble_gbdt_v5.py \
  --candidate-catalog reports/gbdt_v5_candidate_catalog.json \
  --write-composition-catalog configs/gbdt_v5_composition_catalog.json \
  --freeze-only
```

Expected: catalog only. After Phase 3 artifacts exist:

```bash
$V5_RUN python conditional_ensemble_gbdt_v5.py \
  --composition-catalog configs/gbdt_v5_composition_catalog.json \
  --evaluate
```

Writes `reports/analysis_runs/gbdt_v5_nested_composition_evaluation.csv`.

**Step 4: Commit**

```bash
git diff --check
git add \
  conditional_ensemble_gbdt_v5.py configs/gbdt_v5_composition_catalog.json \
  tests/test_conditional_ensemble_gbdt_v5.py \
  tests/test_gbdt_v5_composition_catalog.py
git commit -m "feat: add forward-nested V5 composition"
```

## Task 17: Add equivalent confirmation and submission preparation

**Files:**

- Create: `confirm_gbdt_candidates_v5.py`
- Create: `prepare_gbdt_submissions_v5.py`
- Create: `record_gbdt_submission_v5.py`
- Create: `tests/test_confirm_gbdt_candidates_v5.py`
- Create: `tests/test_prepare_gbdt_submissions_v5.py`
- Create: `tests/test_record_gbdt_submission_v5.py`

**Step 1: Write failing confirmation tests**

- Stochastic candidates use seeds `42` and `2026`.
- Fitted deterministic policies compare expanding and recent-12-month windows.
- Fully deterministic policies use 1,000 day-block bootstraps plus frozen adjacent-cap sensitivity.
- Duplicate deterministic executions are not independent evidence.
- Confirmatory slots total 4~6; stochastic fits total 0~6.
- Promotion requires consistent forward direction, official components, migration, and distribution guards.

**Step 2: Write failing submission tests**

Each queue record contains:

```text
submission_id, source_run_ids, catalog_sha, hypothesis_sha,
changed_target, changed_mechanism, question, expected_metric_direction,
expected_migrations, success_interpretation, failure_interpretation,
decision_unlocked, gate_coverage_status, volume_status, provenance_sha
```

Reject gate BLOCK, volume reject, missing catalog hash, missing provenance, missing sample-submission parity, any scoped `CLOSED_BY_ACTUAL` hypothesis, and any already answered mechanism lineage with absolute prediction-delta correlation at least `0.995`. A reopened submission must carry a new inference-safe mechanism, a new frozen question, and the satisfied reopening rule. The code only writes files and registry records; it never uploads externally.

**Step 3: Implement and verify**

```bash
$V5_RUN pytest -q \
  tests/test_confirm_gbdt_candidates_v5.py \
  tests/test_prepare_gbdt_submissions_v5.py \
  tests/test_record_gbdt_submission_v5.py
```

Later execution:

```bash
$V5_RUN python confirm_gbdt_candidates_v5.py \
  --nested-results reports/analysis_runs/gbdt_v5_nested_composition_evaluation.csv
$V5_RUN python prepare_gbdt_submissions_v5.py \
  --confirmatory-results reports/analysis_runs/gbdt_v5_confirmatory_results.csv \
  --max-submissions 5
```

Writes:

```text
reports/analysis_runs/gbdt_v5_confirmatory_results.csv
reports/submissions/gbdt_v5_submission_queue.csv
reports/submissions/gbdt_v5_submission_queue.json
reports/submissions/gbdt_v5_submission_registry.csv
reports/submissions/gbdt_v5_submission_registry.json
```

**Step 4: Commit**

```bash
git diff --check
git add \
  confirm_gbdt_candidates_v5.py prepare_gbdt_submissions_v5.py \
  record_gbdt_submission_v5.py \
  tests/test_confirm_gbdt_candidates_v5.py \
  tests/test_prepare_gbdt_submissions_v5.py \
  tests/test_record_gbdt_submission_v5.py
git commit -m "feat: add V5 confirmation and submission workflow"
```

## Task 18: Run end-to-end verification and handoff

**Files:**

- Modify: `reports/dashboard.html`
- Modify: `reports/results_manifest.json`
- Modify: `docs/dashboard_usage.md`
- Create: `tests/test_gbdt_v5_end_to_end.py`

**Step 1: Add an end-to-end smoke test**

Use fixtures and dry-run catalogs to prove:

```text
metric contract
-> diagnostics
-> detectability and cheap policy
-> hypothesis freeze
-> candidate catalog dry-run
-> composition catalog freeze
-> confirmatory routing
-> submission queue validation
```

The smoke test must not train a full forecast model or write an external submission.

**Step 2: Run focused tests**

```bash
$V5_RUN pytest -q \
  tests/test_metrics_gbdt_v5.py \
  tests/test_diagnostics_gbdt_v5.py \
  tests/test_regime_context_gbdt_v5.py \
  tests/test_analyze_gbdt_official_diagnostics_v5.py \
  tests/test_evaluate_gbdt_regime_detectability_v5.py \
  tests/test_freeze_gbdt_hypotheses_v5.py \
  tests/test_analyze_gbdt_public_alignment_v5.py \
  tests/test_v5_dashboard_scope.py \
  tests/test_gbdt_v5_candidate_catalog.py \
  tests/test_calibration_gbdt_v5.py \
  tests/test_experts_gbdt_v5.py \
  tests/test_weights_gbdt_v5.py \
  tests/test_train_gbdt_candidates_v5.py \
  tests/test_evaluate_gbdt_candidates_v5.py \
  tests/test_conditional_ensemble_gbdt_v5.py \
  tests/test_gbdt_v5_composition_catalog.py \
  tests/test_confirm_gbdt_candidates_v5.py \
  tests/test_prepare_gbdt_submissions_v5.py \
  tests/test_record_gbdt_submission_v5.py \
  tests/test_gbdt_v5_end_to_end.py
```

**Step 3: Run the repository suite**

```bash
$V5_RUN pytest -q
$V5_RUN python -m json.tool reports/results_manifest.json >/dev/null
find reports/analysis_runs reports/benchmarks reports/submissions configs \
  -type f \( -name 'gbdt_v5_*.json' -o -name 'gbdt_official_ficr_diagnostics_v5.json' \) \
  -print0 | xargs -0 -n1 $V5_RUN python -m json.tool >/dev/null
test "$(wc -c < reports/dashboard.html)" -lt 4000000
test "$(wc -c < reports/results_manifest.json)" -lt 4000000
git diff --check
```

Expected: all tests PASS, every JSON parses, size guards pass, no whitespace errors.

**Step 4: Verify the rendered dashboard**

Serve locally:

```bash
python -m http.server 8000 --directory reports
```

Verify:

- `http://127.0.0.1:8000/dashboard.html` loads
- V5 section renders all bounded summaries
- artifact links resolve
- no console error
- no truncated `YYYY-MM` label
- team benchmark is visibly `metadata_only` while its file is absent

**Step 5: Commit the verified integration**

```bash
git add \
  reports/dashboard.html reports/results_manifest.json docs/dashboard_usage.md \
  tests/test_gbdt_v5_end_to_end.py
git commit -m "test: verify GBDT V5 workflow end to end"
```

## Run and submission budget

| Phase | Maximum new candidate/model fits | Diagnostic fits / compositions | Submissions |
|---|---:|---:|---:|
| 0 | 0 | metric, label, lineage, integrity contracts | 0 |
| 1 | 0 | compatible-run directional official diagnostics | 0 |
| 2 | 0 | cheap policies, detectability, consensus, transfer, freeze | 0 |
| 3 | 13 shared route or 17 group route | reduced by frozen gates | 0 |
| 4 | 0 | 16~30 forward-nested compositions | 0 |
| 5 | 0~6 stochastic refits | 4~6 equivalent confirmation slots | 0 |
| 6 | 0 | submission contrasts | 3~5 |
| **Maximum** | **19 shared route / 23 group route** | actual count may be lower | **3~5** |

## Review checkpoints

1. **After Task 6:** metric, clipping, duplicate-key, and artifact-schema review. No Phase 2 interpretation if this fails.
2. **After Task 9:** detectability, event consensus, cheap-policy, temporal-availability, and hypothesis-freeze review.
3. **After Task 11:** bounded dashboard and published evidence review.
4. **After Task 12:** candidate catalog count, IDs, feature allowlist, and hypothesis hash review. Explicit authorization is required before `--train`.
5. **After Task 15:** candidate integrity and distribution-gate review.
6. **After Task 16:** nested-anchor parity and frozen composition review.
7. **After Task 17:** equivalent confirmation and information value review before any actual public submission.

## Separated execution commands

These commands are intentionally separated so diagnostic approval cannot accidentally start training.

```bash
# Phase 0~1: no forecast training
$V5_RUN python analyze_gbdt_official_diagnostics_v5.py \
  --anchor-run-id gbdt_weighted_ensemble_v3 \
  --run-id gbdt_official_ficr_diagnostics_v5

# Phase 2 and immutable hypothesis freeze
$V5_RUN python evaluate_gbdt_regime_detectability_v5.py \
  --analysis-run-id gbdt_official_ficr_diagnostics_v5 \
  --output-dir reports/analysis_runs
$V5_RUN python freeze_gbdt_hypotheses_v5.py \
  --analysis-dir reports/analysis_runs \
  --output reports/analysis_runs/gbdt_v5_hypothesis_freeze.json

# Phase 3 catalog build only; inspect before separately authorizing --train
$V5_RUN python build_gbdt_candidate_catalog_v5.py \
  --hypothesis-freeze reports/analysis_runs/gbdt_v5_hypothesis_freeze.json \
  --output reports/gbdt_v5_candidate_catalog.json

# Phase 3 authorized training
$V5_RUN python train_gbdt_candidates_v5.py \
  --catalog reports/gbdt_v5_candidate_catalog.json \
  --train
$V5_RUN python evaluate_gbdt_candidates_v5.py \
  --catalog reports/gbdt_v5_candidate_catalog.json

# Phase 4 frozen forward-nested composition
$V5_RUN python conditional_ensemble_gbdt_v5.py \
  --candidate-catalog reports/gbdt_v5_candidate_catalog.json \
  --write-composition-catalog configs/gbdt_v5_composition_catalog.json \
  --freeze-only
$V5_RUN python conditional_ensemble_gbdt_v5.py \
  --composition-catalog configs/gbdt_v5_composition_catalog.json \
  --evaluate

# Phase 5~6 only when nested survivors exist
$V5_RUN python confirm_gbdt_candidates_v5.py \
  --nested-results reports/analysis_runs/gbdt_v5_nested_composition_evaluation.csv
$V5_RUN python prepare_gbdt_submissions_v5.py \
  --confirmatory-results reports/analysis_runs/gbdt_v5_confirmatory_results.csv \
  --max-submissions 5
```

Plan complete and saved to `docs/superpowers/plans/2026-07-15-gbdt-upgrade-v5.md`.
