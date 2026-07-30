# Tier 2 G1 Small Residual Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Execute Cycle 2 as an artifact-independent, bounded G1 residual-CF experiment, and promote it only if the frozen nested, dual-protocol, integrity, identity, volume, and hard-cohort gates all pass.

**Architecture:** The adapter consumes only the frozen cycle-parent prediction and inference-available compact semantic NWP state. F1 compares three predeclared small regressors with strictly-prior walk-forward labels and freezes at most one survivor; F2 uses F1 labels, F3 uses F1+F2 labels only after the F2 batch release, and Canonical/Recent are post-freeze stability guards. Every model predicts a capacity-factor residual that is clipped to `[-0.025, +0.025]`; non-G1 targets remain exact identity, while the G2 run is a diagnostic shadow that cannot change the parent.

**Tech Stack:** Python 3.12, pandas, NumPy, scikit-learn 1.5–1.6, PyArrow, pytest, existing `seawind_portfolio` scorer/registry/hash/batch contracts.

## Global Constraints

- Cycle 2 parent is the unchanged Cycle 1 frozen parent policy `parent_cycle_001_reconstructed_approximation_5b0b1ab9811f`; Cycle 1 decisions, gates, caps, and artifacts are immutable.
- The immutable public V9.3 score remains benchmark evidence only and is not used for candidate selection.
- The hypothesis ID is `T2_B_G1_SMALL_RESIDUAL_ADAPTER`; G1 is primary and G2 is `CONDITIONAL_SHADOW_NO_PARENT_AUTHORITY`.
- Team artifacts are neither required nor imported. The source is the repository-local frozen parent OOF/test and the locally reconstructed semantic NWP table.
- F1 screen is the first 30 complete operational days and is rejection-only. F1 discovery is the remaining complete days.
- Current validation labels are never available to the trainer or prediction writer. A stage training-label manifest may authorize only earlier stages.
- F2 metrics are batch-released before the F1+F2 training grant is signed. F3 metrics cannot be read before every expected F3 slot is terminal.
- Canonical and Recent are stability guards, not independent holdouts.
- `numeric_score_tolerance=2e-13`, `non_degradation_tolerance=5e-5`, `minimum_material_gain=0.0007220979`, `material_regression_limit=0.0014441958`, worst-target limit `0.001`, worst-cohort limit `0.002`, specialist volume auto limit `0.05`, and reject limit `0.10`.
- The correction is `bounded_correction_cf = clip(raw_correction_cf, -0.025, +0.025)` and `final_prediction = clip(parent + bounded_correction_cf * capacity, 0, capacity)`.
- No inference gate may use actual, residual, error rate, FiCR class, or `is_official`.
- Missing weather values are median-imputed from authorized training rows only and accompanied by the existing frozen missing indicators.
- No monotonic constraint is applied in this lineage because no residual direction is physically predeclared for parent CF, wind disagreement, or gust.
- A technical failure is never silently converted to identity. Identity is allowed only for frozen insufficient-support rules.
- G2 shadow results cannot alter the G1 survivor, Cycle 2 decision, next parent, or submission role.
- No full refit or submission is created unless Stage 4 returns `CYCLE_APPROVED`, `BOUNDED_UPSIDE`, or `ORTHOGONAL_DIVERSITY` with an authorized role.

---

### Task 1: Freeze the Cycle 2 source and hypothesis contracts

**Files:**
- Create: `configs/portfolio_cycle2_blueprint.json`
- Create: `configs/portfolio_t2_g1_residual_v1.json`
- Create: `src/seawind_portfolio/residual_contract.py`
- Create: `tests/test_portfolio_residual_contract.py`
- Create: `initialize_portfolio_cycle2.py`

**Interfaces:**
- Consumes: Cycle 1 close record, gate calibration, parent OOF/test, semantic source manifest.
- Produces: `ResidualAdapterConfig`, `load_residual_adapter_config(path)`, and a Cycle 2 registry root with only `T2_B_G1_SMALL_RESIDUAL_ADAPTER` eligible.

- [ ] **Step 1: Write failing contract tests**

Test that the contract fixes exactly three variants, a `0.025` CF cap, G1 primary/G2 shadow authority, source feature order, strictly-prior minimum support, and forbidden upstream state. Test that a config containing phase entropy, phase delta, G3 adapter state, or validation-label feature names is rejected.

- [ ] **Step 2: Verify RED**

Run:

```bash
uv run --extra portfolio pytest tests/test_portfolio_residual_contract.py -q
```

Expected: import failure because `seawind_portfolio.residual_contract` does not exist.

- [ ] **Step 3: Implement the frozen contract**

Define:

```python
@dataclass(frozen=True)
class ResidualAdapterConfig:
    lineage_id: str
    primary_target: str
    shadow_targets: tuple[str, ...]
    variants: tuple[str, ...]
    correction_cap_cf: float
    minimum_history_rows: int
    minimum_history_days: int
    ridge_alpha: float
    spline_knots: int
    spline_degree: int
    feature_order: tuple[str, ...]
    calendar_features: tuple[str, ...]
    spline_features: tuple[str, ...]
```

The variants are frozen as:

```text
R1_LINEAR_RIDGE
R2_BAYESIAN_RIDGE
R3_ADDITIVE_SPLINE_RIDGE
```

Feature state is frozen as:

```text
parent_cf
parent_delta_1h_cf
parent_delta_2h_cf
parent_curvature_cf
hour_sin/hour_cos
dayofyear_sin/dayofyear_cos
month_sin/month_cos
gfs_wind_speed_10m
ldaps_wind_speed_10m
gfs_gust_surface
ldaps_wind_speed_50m_max
ldaps_wind_speed_50m_min
wind_speed_10m_difference
wind_vector_10m_distance
and the seven corresponding frozen missing indicators
```

Parent deltas are computed within `operational_day_id`; boundary deltas are zero and receive explicit boundary indicators.

- [ ] **Step 4: Verify GREEN and initialize Cycle 2**

Run the focused test, then initialize `reports/portfolio/cycle_002` only after the implementation commit hash and environment lock hash are written to the blueprint.

- [ ] **Step 5: Commit**

```bash
git add configs/portfolio_cycle2_blueprint.json \
  configs/portfolio_t2_g1_residual_v1.json \
  src/seawind_portfolio/residual_contract.py \
  tests/test_portfolio_residual_contract.py \
  initialize_portfolio_cycle2.py \
  docs/superpowers/plans/2026-07-30-tier2-g1-small-residual-adapter.md
git commit -m "feat: freeze Cycle 2 residual adapter contract"
```

---

### Task 2: Build label-free residual state and bounded predictions

**Files:**
- Create: `src/seawind_portfolio/residual_state.py`
- Create: `src/seawind_portfolio/residual_model.py`
- Create: `tests/test_portfolio_residual_state.py`
- Create: `tests/test_portfolio_residual_model.py`
- Create: `prepare_portfolio_residual_state.py`

**Interfaces:**
- Consumes: parent prediction rows, authorized capacity context, `semantic_source_65.parquet`, and `ResidualAdapterConfig`.
- Produces: `build_residual_state(...)`, `fit_residual_variant(...)`, `predict_residual_variant(...)`, and label-free state artifacts.

- [ ] **Step 1: Write failing state tests**

Use literal fixtures to prove:

- joins are exact on target and KST timestamp;
- capacity is read from authorized context;
- operational-day boundary deltas are zero and never borrow the prior day;
- output contains no `actual`, `is_official`, residual label, FiCR, or phase/G3 state;
- training-only medians are applied to validation missing values;
- non-finite post-transform state is a technical failure.

- [ ] **Step 2: Verify RED**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_residual_state.py \
  tests/test_portfolio_residual_model.py -q
```

- [ ] **Step 3: Implement the three small regressors**

All variants fit `actual_cf - parent_cf` on official authorized training rows.
The frozen sample weight is:

```text
w = 0.5 + 0.5 × actual_cf / mean(training actual_cf)
w = clip(w, 0.5, 2.0)
```

`R1` uses median imputation, standardization, and `Ridge(alpha=10)`.
`R2` uses the same linear state with `BayesianRidge` and stores predictive
standard deviation as diagnostics only; it does not tune a posterior threshold.
`R3` applies a degree-2, 5-knot additive `SplineTransformer` to the frozen
continuous features, passes calendar/boundary indicators linearly, standardizes,
and fits `Ridge(alpha=10)`. It contains no cross-feature interaction.

Every variant applies:

```text
raw_correction_cf = model.predict(state)
bounded_correction_cf = clip(raw_correction_cf, -0.025, +0.025)
```

- [ ] **Step 4: Verify GREEN**

Assert exact identity under insufficient support, cap compliance, reconciliation,
and label-free prediction schema.

- [ ] **Step 5: Commit**

```bash
git add src/seawind_portfolio/residual_state.py \
  src/seawind_portfolio/residual_model.py \
  tests/test_portfolio_residual_state.py \
  tests/test_portfolio_residual_model.py \
  prepare_portfolio_residual_state.py
git commit -m "feat: build bounded residual adapter state"
```

---

### Task 3: Execute F1 walk-forward discovery and freeze one survivor

**Files:**
- Create: `src/seawind_portfolio/residual_discovery.py`
- Create: `src/seawind_portfolio/residual_evaluation.py`
- Create: `tests/test_portfolio_residual_discovery.py`
- Create: `tests/test_portfolio_residual_evaluation.py`
- Create: `prepare_portfolio_residual_f1_access.py`
- Create: `run_portfolio_residual_f1.py`
- Create: `evaluate_portfolio_residual_f1.py`
- Create: `seal_portfolio_residual_f1.py`

**Interfaces:**
- Consumes: label-free state, frozen parent, F1 signed training-label grant, restricted F1 labels only in the evaluator, and gate calibration.
- Produces: sealed R1/R2/R3/P0 F1 predictions, diagnostics, F1 report, and zero or one frozen survivor policy.

- [ ] **Step 1: Write failing chronology and selector tests**

Prove that each operational day fit uses only timestamps before that day, the
first seven complete days are identity support fallback, screen/discovery are
disjoint, screen is rejection-only, and only F1 metrics enter the selector.

- [ ] **Step 2: Verify RED**

Run the two focused test files and confirm missing imports/functions.

- [ ] **Step 3: Implement F1 execution**

Generate full-key predictions for every variant. G1 is modified; G2/G3 are exact
parent identity. Fit failures raise `TECHNICAL_FAILED`; support fallback remains
in the scored fold.

- [ ] **Step 4: Implement F1 selection**

Eligibility requires:

```text
integrity pass
F1_SCREEN G1 total delta >= -material_regression_limit
F1_DISCOVERY G1 total delta >= minimum_material_gain
F1_DISCOVERY portfolio total delta >= -non_degradation_tolerance
```

Ranking is:

```text
primary: G1 discovery total delta
secondary: portfolio discovery total delta
tertiary: G1 discovery FiCR delta
tie-break: R1 → R2 → R3
then smaller mean absolute correction
```

Freeze at most one survivor. Evaluate the selected configuration on G2 as a
separate `DIAGNOSTIC_SHADOW` artifact that cannot enter the candidate policy.

- [ ] **Step 5: Verify GREEN and run F1**

Seal the whole F1 batch before releasing any metric. If no survivor exists,
record `NOT_ELIGIBLE`, close Cycle 2 without F2/F3, and skip Tasks 4–6 execution
while retaining their tested orchestration code only if already needed.

- [ ] **Step 6: Commit**

```bash
git add src/seawind_portfolio/residual_discovery.py \
  src/seawind_portfolio/residual_evaluation.py \
  tests/test_portfolio_residual_discovery.py \
  tests/test_portfolio_residual_evaluation.py \
  prepare_portfolio_residual_f1_access.py \
  run_portfolio_residual_f1.py \
  evaluate_portfolio_residual_f1.py \
  seal_portfolio_residual_f1.py
git commit -m "feat: select Cycle 2 residual survivor"
```

---

### Task 4: Run nested F2 and F3 confirmation

**Files:**
- Create: `src/seawind_portfolio/residual_confirmation.py`
- Create: `tests/test_portfolio_residual_confirmation.py`
- Create: `run_portfolio_residual_f2.py`
- Create: `evaluate_portfolio_residual_f2.py`
- Create: `run_portfolio_residual_f3.py`
- Create: `evaluate_portfolio_residual_f3.py`

**Interfaces:**
- Consumes: the F1-frozen survivor, batch release records, and signed label-access manifests.
- Produces: sealed P0/P1 F2 and F3 predictions, released metrics, migrations, volume audits, and replay evidence.

- [ ] **Step 1: Write failing nested-access tests**

Prove F2 fits only F1, F3 cannot run before F2 batch release and signed grant,
F3 fits only F1+F2, and F3 metrics cannot alter the policy.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement F2 and F3**

The model family, feature order, preprocessing, alpha, spline basis, sample
weight, cap, target scope, and correction order remain frozen. F2 and F3 each
have a stage-level P0/P1 batch barrier.

- [ ] **Step 4: Verify GREEN and execute**

Release F2 metrics, issue the F3 label grant, freeze the F3 contract, then
generate and release F3. Record `nested_mean_delta = 0.5*F2 + 0.5*F3`.

- [ ] **Step 5: Commit**

```bash
git add src/seawind_portfolio/residual_confirmation.py \
  tests/test_portfolio_residual_confirmation.py \
  run_portfolio_residual_f2.py evaluate_portfolio_residual_f2.py \
  run_portfolio_residual_f3.py evaluate_portfolio_residual_f3.py
git commit -m "feat: confirm residual adapter on nested folds"
```

---

### Task 5: Run dual stability, independent audit, and machine decision

**Files:**
- Create: `src/seawind_portfolio/residual_stability.py`
- Create: `tests/test_portfolio_residual_stability.py`
- Create: `run_portfolio_residual_dual.py`
- Create: `evaluate_portfolio_residual_dual.py`
- Create: `audit_portfolio_residual.py`
- Create: `build_portfolio_cycle2_decision.py`

**Interfaces:**
- Consumes: the pre-F3 frozen policy, nested artifacts, frozen dual windows, cohort schema, and calibration.
- Produces: Canonical/Recent stability artifacts, exact audits, gate matrix, candidate policy manifest, and immutable Stage 4 decision.

- [ ] **Step 1: Write failing stability/audit tests**

Prove dual windows use only earlier signed labels, are not counted as extra
confirmation, non-target identity is exact, FiCR transition reconstruction
matches the scorer, and hard cohorts enforce the frozen minimum rows/days/blocks.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement dual and audit**

The dual policy is the exact F3-frozen survivor. Report target/portfolio
Canonical and Recent deltas, 3×3 FiCR transitions, correction cap hits,
clipping, volume, worst target, and worst eligible cohort.

- [ ] **Step 4: Implement Stage 4 decision**

Compute all gate rows mechanically. `BOUNDED_UPSIDE` may fail only one scalar
performance gate by at most `0.0005`; integrity, identity, chronology, replay,
cohort, target direction, and volume guards must pass. Default
`manual_override=false`.

- [ ] **Step 5: Verify GREEN and execute**

Promotion and submission roles are sealed before any leaderboard action.

- [ ] **Step 6: Commit**

```bash
git add src/seawind_portfolio/residual_stability.py \
  tests/test_portfolio_residual_stability.py \
  run_portfolio_residual_dual.py \
  evaluate_portfolio_residual_dual.py \
  audit_portfolio_residual.py \
  build_portfolio_cycle2_decision.py
git commit -m "feat: decide Cycle 2 residual policy"
```

---

### Task 6: Conditional full refit, submission, and cycle close

**Files:**
- Create: `tests/test_portfolio_cycle2_integration.py`
- Create: `full_refit_portfolio_residual.py`
- Create: `build_portfolio_cycle2_submissions.py`
- Create: `close_portfolio_cycle2.py`
- Create: `render_portfolio_cycle2_report.py`

**Interfaces:**
- Consumes: sealed Stage 4 decision and candidate policy.
- Produces: conditional full-refit/test prediction/submission lineage and an unconditional Cycle 2 close record.

- [ ] **Step 1: Write failing decision-aware integration tests**

Test both approved and rejected paths. A rejected policy must produce no full
refit or submission and retain the parent. An approved policy must preserve
feature, cap, scope, preprocessing, model, and seed contracts exactly.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement conditional refit and submission**

For an approved policy, fit the frozen procedure on all authorized historical
OOF rows and apply it to the same semantic test schema and frozen parent test.
Do not reselect any setting. Enforce sample-submission row order and value
parity.

- [ ] **Step 4: Implement cycle close and Korean report**

Apply the already sealed decision, update next-parent/champion registries
without recomputing promotion, and record the next eligible backlog.

- [ ] **Step 5: Full verification**

Run:

```bash
uv run --extra portfolio pytest \
  tests/test_portfolio_*.py \
  tests/test_audit_portfolio_*.py \
  tests/test_refit_portfolio_*.py -q
uv run python -m compileall src *.py
git diff --check
```

- [ ] **Step 6: Commit**

```bash
git add tests/test_portfolio_cycle2_integration.py \
  full_refit_portfolio_residual.py \
  build_portfolio_cycle2_submissions.py \
  close_portfolio_cycle2.py \
  render_portfolio_cycle2_report.py
git commit -m "feat: close Cycle 2 residual experiment"
```
