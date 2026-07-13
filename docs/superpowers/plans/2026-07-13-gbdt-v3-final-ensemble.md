# GBDT V3 Final Ensemble Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete V3 Phase 3~4 by producing strict OOF diagnostics, a deterministic constrained target-wise ensemble, an evidence-gated conditional correction decision, a validated submission, and the two final dashboard runs.

**Architecture:** `analyze_gbdt_oof_v3.py` owns artifact identity, aligned OOF loading, diagnostic tables, and the Phase 4 evidence gate. `train_gbdt_weighted_ensemble_v3.py` owns deterministic weight search, optional condition-local weight shifts, final OOF/submission construction, artifact validation, and report/dashboard publication. Both modules consume existing frozen V3 artifacts without retraining base models.

**Tech Stack:** Python 3.11/3.12, pandas, NumPy, SciPy-free deterministic simplex enumeration, existing SeaWind official metric helpers, pytest, existing JSON/HTML dashboard pipeline.

## Global Constraints

- Fold schema is exactly `rolling_3fold_v3_frozen`; the full OOF key fingerprint is exactly `25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100`.
- Every aligned candidate and the V2 benchmark must contain exactly 48,265 unique `(target, fold_id, forecast_kst_dtm)` OOF rows with identical actual values.
- Primary robust score is `mean(fold official score) - 0.3 * std(fold official score)`.
- Pair pruning requires residual correlation `>= 0.98` and best 0.05-grid pair-blend gain `< 0.0005`; drop the lower-robust candidate.
- Target weights must satisfy `weight >= 0`, `sum(weight) = 1`, at most 5 non-zero candidates, single candidate weight `<= 0.70`, and single-family total weight `<= 0.85`.
- Search is deterministic: 0.10 coarse simplex, retain the top 10 per target, then 0.05 local refinement; a refined result is eligible only when its fold score delta versus its coarse parent is positive in at least 2 of 3 folds.
- Ensemble objective is `mean(fold official score) - 0.3 * std(fold official score) - 0.1 * max(0, worst_target_drop)`, where `worst_target_drop` is the largest target-robust loss against that target's best eligible atomic candidate.
- V3 promotion requires V2 robust gain `>= 0.001`, or mean-score gain `>= 0.0015` with worst target drop `<= 0.001`; otherwise the V3 file is produced but V2 remains recommended.
- Phase 4 can run only when oracle gain is `>= 0.005`, a condition has candidate win rate `>= 55%` in at least two folds, and every involved fold has at least 200 official-evaluation rows.
- Conditional weight movement is one of `0.05`, `0.10`, or `0.15`, never exceeds 0.15, must improve robust score by `>= 0.0005`, improve at least two folds, keep worst target drop `<= 0.001`, and keep total test prediction movement within 5% of the base ensemble.
- `p_stopped` is excluded because its Phase 2 power gate failed; `p_cutout` is excluded because its gate had zero valid folds.
- Only one Korean Markdown report is generated; no English report is created.
- Final submission shape is `(8760, 5)`, keys exactly match `open/sample_submission.csv`, all targets are finite/non-negative, Group 1/2 are at most 21,600, Group 3 is at most 21,000, and timestamps range from `2025-01-01 01:00:00` through `2026-01-01 00:00:00`.

## Fixed Candidate Registry

The eligible base pool is intentionally small:

| candidate | family | role |
|---|---|---|
| `cat_group3_target_composed_v3` | catboost | Phase 2 best target-composed CatBoost |
| `xgb_group3_target_composed_v3` | xgboost | Phase 2 best target-composed XGBoost |
| `lgb_group3_target_composed_v3` | lightgbm | Phase 2 LightGBM target-composed anchor |
| `lgb_spatial_l1_mixed_a225_b025_v3` | lightgbm | Phase 1 best mixed-weight LightGBM; keep its distribution warning visible |

The following are diagnostic-only and may contribute at most one candidate if the residual-correlation/pair-gain gate passes: `lgb_highwind_l1_v2`, `lgb_disagreement_l1_v2`, `xgb_highwind_abs_v2`, `xgb_disagreement_abs_v2`. `gbdt_weighted_ensemble_v2_insight` is the benchmark and never enters the V3 optimizer. No full 48,265-row trusted V3 Huber/L2/RMSE audit artifact exists, so objective diversity is recorded as unavailable rather than retrained.

---

### Task 1: Strict artifact registry and aligned OOF loader

**Files:**
- Create: `analyze_gbdt_oof_v3.py`
- Create: `tests/test_analyze_gbdt_oof_v3.py`

**Interfaces:**
- Produces: `CandidateArtifact`, `candidate_registry()`, `load_aligned_oof(registry, data_dir)`, `candidate_fold_scores(aligned)`, and `robust_score(values)`.
- `load_aligned_oof` returns an ordered `dict[str, pd.DataFrame]` whose frames are sorted by `(target, fold_id, forecast_kst_dtm)` and carry `candidate`, `family`, `prediction`, `actual`, `residual`, `abs_error`, `error_rate`, and `is_official_eval`.

- [ ] **Step 1: Write failing registry and alignment tests**

Add tests that construct two temporary candidate directories, assert deterministic registry order, reject missing keys, duplicate keys, actual mismatches, non-finite predictions, wrong fingerprint/config identity, and accept the exact frozen schema.

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
uv run --no-project --with pytest --with numpy --with pandas pytest -q tests/test_analyze_gbdt_oof_v3.py -k 'registry or aligned or fingerprint'
```

Expected: collection/import failure because `analyze_gbdt_oof_v3.py` does not exist.

- [ ] **Step 3: Implement the minimal strict loader**

Implement frozen dataclasses/constants, strict JSON reads with non-finite rejection, config/run/family checks, key hashing through `validation_gbdt_v3.oof_key_fingerprint`, exact actual equality, prediction capacity bounds, and candidate/family columns. Do not load model binaries.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run the Step 2 command. Expected: all selected tests pass with pristine output.

- [ ] **Step 5: Run the complete new test file and commit**

```bash
uv run --no-project --with pytest --with numpy --with pandas pytest -q tests/test_analyze_gbdt_oof_v3.py
git add analyze_gbdt_oof_v3.py tests/test_analyze_gbdt_oof_v3.py
git commit -m "add strict V3 ensemble artifact loader"
```

### Task 2: OOF diagnostics and Phase 4 evidence gate

**Files:**
- Modify: `analyze_gbdt_oof_v3.py`
- Modify: `tests/test_analyze_gbdt_oof_v3.py`

**Interfaces:**
- Produces: `official_top_errors`, `ficr_segment_summary`, `pair_win_loss`, `pair_diagnostics`, `oracle_summary`, `spread_diagnostics`, `condition_masks`, `conditional_expert_gate`, `select_ensemble_pool`, and `build_diagnostics_payload`.
- `condition_masks` consumes aligned OOF plus timestamp-keyed weather columns `gfs_ws100_mean`, `ldaps_ws50_mean`, and `forecast_disagreement_index` and returns exactly four conditions: `group3_disagreement_top_decile`, `group3_low_wind_5`, `high_wind_risk_18`, and `prediction_spread_top_decile`.

- [ ] **Step 1: Write failing diagnostic behavior tests**

Use deterministic synthetic 3-fold data to assert: official/all Top 20 separation; FiCR classes at 6% and 8% boundaries; signed pair win/loss deltas by target/month/hour/CF/wind/disagreement bins; Pearson/Spearman residual correlations; 0.05 pair grid gain; oracle family/overall summaries; spread Spearman/error lift; and two-fold/200-row conditional gate behavior.

- [ ] **Step 2: Run tests and verify RED**

```bash
uv run --no-project --with pytest --with numpy --with pandas pytest -q tests/test_analyze_gbdt_oof_v3.py -k 'top_error or ficr or pair or oracle or spread or condition or pool'
```

Expected: failures for the missing diagnostic functions.

- [ ] **Step 3: Implement diagnostics**

Use `official_group_metrics` for every score. Define actual-CF bins `[0, .1, .2, .4, .6, .8, 1.01]`, GFS wind bins `[-inf, 3, 5, 10, 18, inf]`, and disagreement quintiles with duplicate-safe ranks. Low wind is both GFS and LDAPS `<= 5`; high-wind risk is either source `>= 18`. Quantile conditions use prediction/weather only, never actual. Pair condition support is evaluated independently in each fold.

- [ ] **Step 4: Implement deterministic pool selection**

Always retain the four fixed base candidates unless pair pruning removes a redundant lower-robust candidate. Evaluate diagnostic-only candidates against retained base candidates; retain at most the diagnostic candidate with the highest pair gain only when it satisfies both residual correlation `< 0.98` and pair gain `>= 0.0005`. Record all include/exclude reasons, including unavailable objective diversity and stopped/cutout exclusions.

- [ ] **Step 5: Run focused and full diagnostic tests, then commit**

```bash
uv run --no-project --with pytest --with numpy --with pandas pytest -q tests/test_analyze_gbdt_oof_v3.py
git add analyze_gbdt_oof_v3.py tests/test_analyze_gbdt_oof_v3.py
git commit -m "add V3 OOF ensemble diagnostics"
```

### Task 3: Deterministic constrained target-wise optimizer

**Files:**
- Create: `train_gbdt_weighted_ensemble_v3.py`
- Create: `tests/test_train_gbdt_weighted_ensemble_v3.py`

**Interfaces:**
- Consumes: aligned artifacts and selected pool from `analyze_gbdt_oof_v3.py`.
- Produces: `enumerate_simplex`, `weight_passes_constraints`, `evaluate_target_weight`, `coarse_target_search`, `refine_target_search`, `choose_global_target_weights`, `build_ensemble_oof`, and `build_submission`.

- [ ] **Step 1: Write failing constraint/search tests**

Assert exact 0.10/0.05 grid values, sum-to-one tolerance, candidate/family/support caps, deterministic tie-breaking, top-10 retention, refinement parent tracking, two-fold adoption, objective worst-target penalty, exact OOF key preservation, and clipped submission construction.

- [ ] **Step 2: Run tests and verify RED**

```bash
uv run --no-project --with pytest --with numpy --with pandas pytest -q tests/test_train_gbdt_weighted_ensemble_v3.py -k 'simplex or constraint or search or objective or submission'
```

Expected: import failure because `train_gbdt_weighted_ensemble_v3.py` does not exist.

- [ ] **Step 3: Implement deterministic coarse and refinement search**

Enumerate integer simplex units without randomness. Evaluate target/fold official scores in vectorized batches. Rank by ensemble objective, then higher mean score, lower standard deviation, fewer non-zero candidates, and lexicographic weight tuple. Refinement transfers 0.05 units among candidates around each top coarse row while enforcing every constraint.

- [ ] **Step 4: Implement global selection and builders**

Choose among the cross-product of each target's eligible top rows, compute the nine-fold objective and worst-target penalty, create OOF/fold/validation frames, and blend submission columns with exact sample keys and capacity clipping.

- [ ] **Step 5: Run focused and full optimizer tests, then commit**

```bash
uv run --no-project --with pytest --with numpy --with pandas pytest -q tests/test_train_gbdt_weighted_ensemble_v3.py
git add train_gbdt_weighted_ensemble_v3.py tests/test_train_gbdt_weighted_ensemble_v3.py
git commit -m "add constrained V3 ensemble optimizer"
```

### Task 4: Conditional correction, artifact validation, and publication CLI

**Files:**
- Modify: `train_gbdt_weighted_ensemble_v3.py`
- Modify: `tests/test_train_gbdt_weighted_ensemble_v3.py`
- Modify: `report_results.py`
- Modify: `tests/test_v2_v3_dashboard_scope.py`

**Interfaces:**
- Produces: `evaluate_conditional_shifts`, `validate_submission`, `validate_final_artifacts`, `write_diagnostics_run`, `write_final_outputs`, and CLI modes `diagnostics`, `ensemble`, and `all`.

- [ ] **Step 1: Write failing conditional/publication tests**

Assert gate-failed `NOT_APPLIED`, legal 0.05/0.10/0.15 shifts, no movement above 0.15, two-fold/robust/worst-target/distribution guards, strict submission dates/keys/caps, strict finite JSON, required artifact files, Korean-only report, and dashboard registration of both `gbdt_v3_ensemble_diagnostics` and `gbdt_weighted_ensemble_v3`.

- [ ] **Step 2: Run tests and verify RED**

```bash
uv run --no-project --with pytest --with numpy --with pandas pytest -q tests/test_train_gbdt_weighted_ensemble_v3.py tests/test_v2_v3_dashboard_scope.py -k 'conditional or validate or publish or ensemble_diagnostics or weighted_ensemble_v3'
```

Expected: failures because publication/conditional interfaces and run registrations are absent.

- [ ] **Step 3: Implement conditional shift evaluation**

Evaluate only expert directions returned by `conditional_expert_gate`. Shift weight from the losing candidate to the winning candidate within the condition, rebuild OOF, and apply every Global Constraint. If no candidate passes, preserve the base ensemble byte-for-byte and record `VERIFIED_NOT_APPLIED` with measured rejection reasons.

- [ ] **Step 4: Implement strict outputs and dashboard payloads**

Write:

```text
open/gbdt_weighted_ensemble_v3_submit.csv
open/gbdt_weighted_ensemble_v3_models/ensemble_weights.csv
open/gbdt_weighted_ensemble_v3_models/oof_predictions.csv
open/gbdt_weighted_ensemble_v3_models/fold_metrics.csv
open/gbdt_weighted_ensemble_v3_models/candidate_manifest.json
reports/gbdt_weighted_ensemble_v3_report_ko.md
reports/analysis_runs/gbdt_v3_ensemble_diagnostics.json
reports/analysis_runs/gbdt_v3_ensemble_diagnostics_*.csv
reports/runs/gbdt_weighted_ensemble_v3.json
```

The final model description must list target weights, family/objective/feature/weight policy, fold schema/fingerprint, V2 score/test-total deltas, and stopped/conditional exclusion/adoption reasons before the Summary section.

- [ ] **Step 5: Run publication tests and commit**

```bash
uv run --no-project --with pytest --with numpy --with pandas pytest -q tests/test_train_gbdt_weighted_ensemble_v3.py tests/test_v2_v3_dashboard_scope.py
git add train_gbdt_weighted_ensemble_v3.py tests/test_train_gbdt_weighted_ensemble_v3.py report_results.py tests/test_v2_v3_dashboard_scope.py
git commit -m "publish V3 final ensemble pipeline"
```

### Task 5: Execute real analysis, record measured gates, and verify deployment artifacts

**Files:**
- Modify: `docs/gbdt_weighted_ensemble_upgrade_plan_v3.md`
- Create/Modify: generated files listed in Task 4
- Modify: `reports/dashboard.html`
- Modify: `reports/results_manifest.json`

**Interfaces:**
- Consumes all strict local candidate artifacts and sample submission.
- Produces the measured final V3 decision and deployment-ready tracked dashboard artifacts.

- [ ] **Step 1: Run the real pipeline**

```bash
LD_LIBRARY_PATH=/tmp/seawind-libgomp/pkg/usr/lib/aarch64-linux-gnu \
uv run --no-project --with numpy --with pandas --with scikit-learn --with openpyxl \
  python train_gbdt_weighted_ensemble_v3.py --mode all
```

Expected: strict artifact loading succeeds, both dashboard runs are written, and final validation prints the selected weights, V2 promotion decision, Phase 4 decision, and submission checks.

- [ ] **Step 2: Record measured results in the V3 plan**

Append exact candidate pool, selected target weights, robust/mean/V2 deltas, oracle gain, condition gates, Phase 4 adoption decision, submission totals, and `Phase 3~4 실행 결과: COMPLETE`. Mark V3 complete only if every completion definition item is evidenced.

- [ ] **Step 3: Run strict artifact checks**

Parse all new JSON with `parse_constant` rejection; assert all required CSV schemas/counts/keys; assert report is Korean-only and the dashboard contains both final run titles; assert no `*_models` directory or model binary is staged.

- [ ] **Step 4: Run the complete suite**

```bash
LD_LIBRARY_PATH=/tmp/seawind-libgomp/pkg/usr/lib/aarch64-linux-gnu \
uv run --no-project \
  --with pytest --with numpy --with pandas --with catboost --with lightgbm \
  --with xgboost-cpu --with joblib --with scikit-learn \
  pytest -q
```

Expected: all tests pass with zero failures.

- [ ] **Step 5: Commit measured artifacts**

Stage explicit code, tests, plan, report, analysis/prediction JSON+CSV, dashboard/manifest, final submission, and only the small final ensemble metadata/OOF CSV files needed by the plan. Do not stage model binaries or source candidate model directories.

```bash
git commit -m "complete GBDT v3 final ensemble"
```
