# GBDT Monthly Residual Diagnostics V4 Design

## Goal

Build one reproducible analysis run, `gbdt_monthly_residual_diagnostics_v4`, that explains whether monthly validation MAE peaks come from year/fold effects, generation mix, a small number of event days, SCADA stopped-operation proxies, or weather-regime shifts across every published GBDT validation run. The workflow must not retrain models or create a submission.

## Decision and Alternatives

Three delivery shapes were considered.

1. Publish one diagnostics run per model. This preserves detail but would add 60 dashboard entries and duplicate the same context.
2. Diagnose only the V3 ensemble and Core 3. This is fast but cannot prove whether the pattern is shared beyond the selected models.
3. Pool all compatible OOF predictions into one analysis run. This keeps shared context and definitions consistent, supports cross-run consensus, and avoids dashboard clutter.

The selected approach is option 3. Core 4 results remain the reader-facing detail, while all compatible runs contribute to consensus, family summaries, and downloadable audit tables.

## Source of Truth and Grain

The submission CSV is not the validation source of truth because hidden test actuals, folds, and residuals are unavailable. It is optional distribution-shift context only.

The controlling sources are:

- `reports/runs/*.json`: published prediction-run inventory and each run's `validation_predictions_path`.
- Run OOF/validation CSVs: one row per `(run_id, target, fold_id, forecast_kst_dtm)` with actual and prediction values.
- `reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv`: canonical deployed V3 ensemble OOF.
- `reports/analysis_runs/scada_stopped_classifier_v2_audit_predictions.csv`: stopped-operation proxy by `(target, fold_id, forecast_kst_dtm)`.
- `features_gbdt_v2.build_base_frames()`: group-local GFS and LDAPS wind context derived from the frozen train weather inputs.
- `open/train/scada_vestas_train.csv` and `open/train/scada_unison_train.csv`: hourly group SCADA wind proxy.

Current expected coverage is 60 published validation runs, 48,265 OOF rows per run, and 2,895,900 pooled residual rows before aggregation.

## Architecture

Create `analyze_gbdt_monthly_residual_diagnostics_v4.py` with five bounded units.

1. **Run inventory and schema audit**
   - Discover runs from published JSON rather than scanning model folders.
   - Require `target`, `fold_id`, `forecast_kst_dtm`, `actual`, and `prediction`.
   - Require unique OOF keys within each run.
   - Recompute residual and absolute error; compare stored values when present with `rtol=0` and `atol=1e-9`.
   - Require exact target/fold/timestamp key alignment with the V3 canonical OOF for inclusion in cross-run consensus.
   - Require actual values to match the canonical OOF with `rtol=0` and `atol=1e-9`.
   - Record excluded runs and reasons instead of silently dropping them.

2. **Shared context builder**
   - Derive `year`, `month`, `year_month`, capacity factor, official-evaluation flag, and generation bin once from canonical actuals.
   - Use generation bins `<10%`, `10-30%`, `30-50%`, `50-70%`, and `>=70%`.
   - Join the stopped-operation proxy and record join coverage.
   - Build local GFS/LDAPS/SCADA wind context once, not once per model.
   - Define `high_scada_wind` and `high_nwp_disagreement` with each target's 90th-percentile context thresholds so wind-height scale differences are not interpreted as absolute measurement agreement.

3. **Pooled residual aggregation**
   - Append `run_id` and deterministic `family` metadata to each compatible OOF table.
   - Aggregate year-month, calendar-month, generation-bin, event, daily-concentration, and family-consensus tables.
   - Define run-specific top-five error days within each target/year-month.
   - Use mutually exclusive event buckets: `stopped_proxy`, `top5_error_day_nonstopped`, and `normal`.
   - Preserve separate all-row MAE and official-row MAE. Do not treat them as interchangeable.

4. **Cross-run consensus and diversity**
   - Count the peak year-month and peak calendar month by target across compatible runs.
   - Compute pairwise residual correlation by target.
   - Cluster near-duplicate runs at residual correlation `>=0.995` with union-find and expose family-diverse representatives.
   - Treat highly correlated models as shared evidence, not independent confirmations.

5. **Publisher and dashboard summary**
   - Write detailed CSVs for the full 60-run evidence.
   - Write a strict, bounded analysis JSON containing data-quality status, consensus summaries, Core 4 detail, representative clusters, and source paths.
   - Write a Korean markdown report with verified findings, likely explanations, unresolved questions, and next experiments.
   - Add a dedicated dashboard renderer for `gbdt_monthly_residual_diagnostics_v4`.

## Metrics and Decompositions

### Year-month metrics

For each run, target, fold, and `YYYY-MM`:

- rows and official rows
- MAE, official-row MAE, bias, median absolute error, and P90 absolute error
- actual mean and capacity-factor distribution
- top-five-day absolute-error contribution
- stopped-proxy row share and absolute-error contribution
- high-wind and high-NWP-disagreement row shares and error contributions

### Generation-mix decomposition

For each generation bin, calculate row share, MAE, bias, and absolute-error contribution. Compare each focus month with the other months in the same target/fold as the baseline and separate:

- composition effect: generation-bin shares changed
- within-bin effect: errors increased inside the same generation bins

The decomposition must reconcile to the observed monthly MAE difference up to floating-point tolerance.

### Event sensitivity

Recompute focus-month MAE under the following exclusions:

- top five error days removed
- stopped-proxy rows removed
- both exclusions applied

The output must state whether the focus month remains the peak after each sensitivity cut.

## Reader-facing Scope

The dashboard JSON remains compact because the existing self-contained dashboard is already close to its size guard. Core 3 means `cat_spatial_mae_genw_a225_v3`, `lgb_spatial_l1_mixed_a225_b025_v3`, and `xgb_spatial_abs_genw_a225_v3`; Core 4 adds `gbdt_weighted_ensemble_v3`. The JSON includes:

- compatible/excluded run counts and join coverage
- consensus peak month by target and year
- V3 ensemble full `YYYY-MM` profile
- V3 event and generation-mix decomposition
- Core 3 comparison
- family-level correlation/cluster summary
- top error days for the V3 ensemble and Core 3

Detailed all-run rows remain in linked CSV artifacts. The dashboard does not embed the 2.9 million-row residual fact.

The existing prediction monthly chart must also stop truncating validation data to 12 rows and stop removing the year from labels. Its purpose is descriptive; the dedicated diagnostics view owns causal interpretation.

## Output Artifacts

- `reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4.json`
- `reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4_run_summary.csv`
- `reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4_year_month.csv`
- `reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4_calendar_month.csv`
- `reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4_generation_bin.csv`
- `reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4_event.csv`
- `reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4_top_days.csv`
- `reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4_pairwise_residual.csv`
- `reports/gbdt_monthly_residual_diagnostics_v4_report_ko.md`
- updated `reports/results_manifest.json`
- updated `reports/dashboard.html`

No raw pooled residual CSV is published because it duplicates the 60 source OOF files and adds unnecessary repository volume.

## Failure and Quality Gates

- Fail publication if the canonical V3 OOF is invalid, duplicated, or missing.
- Fail publication if no compatible run remains.
- Exclude and record noncanonical runs when keys or actuals do not reconcile.
- Record optional SCADA/weather context as unavailable when its source is missing; core residual diagnostics may still publish with a visible caveat. If a context source exists but has a partial key join, disable that context's metrics and record the unmatched count instead of imputing values.
- Enforce finite JSON values and bounded embedded tables.
- Keep both `reports/dashboard.html` and `reports/results_manifest.json` below `4,000,000` bytes.
- Preserve the frozen source OOF and submission files unchanged.

## Testing Strategy

Use test-first development for each production unit.

- Unit tests cover schema validation, duplicate keys, actual mismatches, family classification, generation bins, event precedence, exact mix decomposition, and peak-month sensitivity.
- A fixture with multiple small compatible/incompatible runs verifies inclusion and exclusion accounting without depending on the 60 real files.
- Integration tests execute the real publisher, assert all 60 current runs are compatible, verify 48,265 canonical keys, and reconcile 2,895,900 pooled source rows through aggregate counts.
- Dashboard tests assert the dedicated renderer and route, full `YYYY-MM` labels, bounded source JSON, manifest inclusion, and artifact links.
- Final verification runs strict JSON checks, targeted tests, the full suite, and HTTP checks for the HTML and API payload.

## Non-goals

- No GBDT retraining or hyperparameter search.
- No new submission CSV.
- No use of hidden test labels.
- No SHAP computation across all 60 models.
- No claim that SCADA/NWP associations prove causality.
