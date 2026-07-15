# GBDT Upgrade V5 Design

## Goal

Build a score-aligned GBDT V5 workflow that first replaces the V4 MAE-centered monthly diagnosis with official-row and FiCR-centered evidence, then opens only the correction, expert, weighting, and ensemble experiments justified by that evidence. V5 must improve the DACON-style objective without memorizing a specific month, using unavailable test SCADA, or treating highly correlated runs as independent confirmation.

## Decision and Alternatives

Three approaches were considered.

1. Train the V4-proposed calibration and event experts while official/FiCR diagnostics are built in parallel. This is faster but can optimize the wrong cohorts if the official-row peak order differs from the all-row MAE order.
2. Add a small FiCR threshold correction directly to the V4 ensemble. This is cheap, but it does not distinguish the broad 2024-01 regime, the event-driven G2 2023-12 failure, and the composition-driven G3 2023-11 failure.
3. Make official/FiCR diagnostics a hard gate before any V5 forecast-model training. This delays candidate training but prevents MAE-centered prioritization from conflicting with the leaderboard evidence that FiCR separates the strongest submissions.

Option 3 is selected. Phase 0 through Phase 2 produce no new forecast-model run. Their results can reorder, narrow, or close the Phase 3 candidate branches.

## Evidence Carried Forward

The V4 monthly residual diagnosis established the following descriptive facts for `gbdt_weighted_ensemble_v3`.

| Cohort | MAE | Bias | Bias / Capacity | Composition | Within-bin | Top-5 contribution | Peak after top-5 removal |
|---|---:|---:|---:|---:|---:|---:|---|
| G1 2023-12 | 3,367 | -393 | -1.8% | 56.0% | 44.0% | 30.0% | 2023-12 |
| G1 2024-01 | 4,016 | +1,837 | +8.5% | 6.5% | 93.5% | 44.5% | 2024-01 |
| G2 2023-12 | 3,141 | +1,005 | +4.7% | 26.7% | 73.3% | 40.5% | 2023-01 |
| G2 2024-01 | 4,039 | +2,916 | +13.5% | 6.0% | 94.0% | 46.2% | 2024-01 |
| G3 2023-11 | 3,326 | +25 | +0.1% | 81.1% | 18.9% | 26.0% | 2023-11 |
| G3 2024-01 | 3,173 | +816 | +3.9% | 37.9% | 62.1% | 31.1% | 2024-01 |

These are all-row MAE findings, not proof that the same cohorts dominate official FiCR loss. V5 treats them as hypotheses until official-only diagnostics reproduce them.

The actual submission history also establishes that score separation among strong submissions is driven more by FiCR than by `1-nMAE`. The controlling score identity is:

```text
total = 0.5 * (1 - nMAE) + 0.5 * FiCR
```

## Metric Contract

### Official population

For target capacity `C`, an OOF row is official when:

```text
actual >= 0.10 * C
```

For official rows:

```text
error_rate = abs(prediction - actual) / C
unit_price = 4 when error_rate <= 0.06
             3 when 0.06 < error_rate <= 0.08
             0 when error_rate > 0.08
FiCR = sum(actual * unit_price) / sum(actual * 4)
```

All boundary comparisons use inclusive upper limits matching `validation_gbdt_v2.official_group_metrics`.

### Diagnostic error-rate bands

V5 publishes actual-weighted and row-count summaries for:

```text
<=4%, 4-6%, 6-8%, 8-10%, 10-15%, 15-20%, >20%
```

The 6% and 8% thresholds remain explicit even when a wider report bucket is used.

### Capacity-normalized bias

For each cohort:

```text
capacity_normalized_bias = mean(prediction - actual) / capacity
```

The metric is descriptive. A mean bias near a FiCR boundary does not prove that individual row errors cluster around that boundary; the error-rate distribution and actual-weighted mass must confirm it.

### Recoverable FiCR Mass

V5 defines four boundary metrics over official actual-generation mass.

```text
near_6_boundary_mass = actual-weighted share with 0.06 < error_rate <= 0.07
near_8_boundary_mass = actual-weighted share with 0.08 < error_rate <= 0.10
recoverable_ficr_mass = near_6_boundary_mass + near_8_boundary_mass
unrecoverable_tail_mass = actual-weighted share with error_rate > 0.20
```

It also reports the optimistic settlement ceiling of crossing only the nearest boundary:

```text
recoverable_ficr_value_ceiling =
  (sum(actual * 1 for near-6 rows) + sum(actual * 3 for near-8 rows))
  / sum(actual * 4 for all official rows)
```

This is a prioritization upper bound, not an expected gain. It assumes no regression on rows already inside a threshold.

### Actual-weighted FiCR migration

Every correction candidate produces a before/after matrix over classes `4`, `3`, and `0`. Each cell includes row count, actual-generation sum, actual-generation share, and settlement-value delta. Net migration is positive only when actual-weighted gains exceed actual-weighted regressions.

### Consensus units

V5 reports four levels separately:

- raw run consensus
- near-duplicate residual-cluster consensus
- model-family consensus
- Core 4 consensus

Raw `60/60` agreement is never described as 60 independent confirmations.

## Architecture

V5 adds focused modules rather than extending the 1,300-line V4 diagnostics entry point.

### `metrics_gbdt_v5.py`

Owns pure, reusable official/FiCR calculations:

- official row masking
- error-rate bands and FiCR classes
- actual-weighted bucket summaries
- Recoverable FiCR Mass and value ceiling
- actual-weighted migration matrices
- official group/portfolio metric reconciliation with V2

It has no file I/O and is the single source of truth for V5 threshold semantics.

### `diagnostics_gbdt_v5.py`

Owns pure diagnostic transforms:

- official-only year-month aggregation
- fold-safe official top-error-day ranking
- 10-percentage-point generation bins
- baseline-sensitive composition/within-bin decomposition
- conditional residual correlations
- cross-target residual correlation
- FiCR class disagreement
- family and cluster consensus
- family winner maps

### `regime_context_gbdt_v5.py`

Builds two explicitly separated feature sets.

1. Teacher-only context: SCADA wind and labels derived from actual residual behavior.
2. Inference-safe context: GFS/LDAPS wind, direction, spread, ramp, time features, base predictions, cross-family disagreement, stopped probability, and cross-target prediction differences.

Teacher-only columns fail validation if passed to a forecast, calibration, gate, or test-prediction interface.

### `analyze_gbdt_official_diagnostics_v5.py`

Orchestrates source discovery, canonical OOF audits, aggregation, bounded publication, and the Korean report. It reuses V4 normalization and context-loading behavior where the contracts are identical, but all official/FiCR tables are produced by the V5 metric and diagnostic modules.

### `evaluate_gbdt_regime_detectability_v5.py`

Evaluates whether a hard-event or broad-regime label can be detected from inference-safe features before an expert model is authorized.

- Positive event prototypes are defined from outer-training history only.
- Validation-fold residuals never define their own positive label.
- Negatives are matched on target, season, and base-predicted capacity factor.
- Outputs include ROC-AUC, PR-AUC, prevalence-normalized PR lift, Brier score, calibration, fold stability, and cross-winter transfer.

### `analyze_gbdt_public_alignment_v5.py`

Joins only traceable submitted run IDs with local metrics and recorded public score components. It reports Spearman rank correlations and leave-one-out stability for candidate local selection metrics. It does not fit selection weights when fewer than 15 traceable submissions are available; with 8 to 14 it provides directional ranking evidence only, and with fewer than 8 it publishes a sample-size warning without weight recommendations.

### Candidate modules

- `calibration_gbdt_v5.py`: boundary-targeted tiny correction and broad-regime residual calibration
- `experts_gbdt_v5.py`: event detector, event correction, G3 residual-sign classifier, and sign-conditional magnitude correction
- `weights_gbdt_v5.py`: capped piecewise and smooth season-by-generation training weights
- `conditional_ensemble_gbdt_v5.py`: inference-safe gated blends and two-layer broad-plus-event compositions
- `train_gbdt_candidates_v5.py`: catalog-driven forecast candidate runner
- `evaluate_gbdt_candidates_v5.py`: meta-validation, FiCR migration, distribution guard, and winner gates
- `prepare_gbdt_submissions_v5.py`: information-first submission queue and immutable provenance records
- `record_gbdt_submission_v5.py`: public result capture, local/public metric linkage, and hypothesis resolution

## Phase Design

### Phase 0 — Integrity and metric contract

Forecast training runs: **0**.

Required checks:

- exact reconciliation with `validation_gbdt_v2.official_group_metrics`
- `(target, forecast_kst_dtm)` duplication across folds
- fold-safe top-day behavior when duplicate timestamps exist
- capacity-normalized bias
- error-rate band and boundary semantics
- actual-weighted Recoverable FiCR Mass
- migration matrix conservation
- conditional-correlation cohort masks
- traceability of public submissions to local run IDs

Any failure blocks Phase 1 publication.

### Phase 1 — Official/FiCR diagnosis

Forecast training runs: **0**.

Required outputs:

- all-row versus official-only peak comparison
- official monthly score, `1-nMAE`, FiCR, bucket distribution, bias, and top days
- official 10% generation-bin decomposition
- actual-weighted boundary and tail mass
- hard-cohort family winner and FiCR class disagreement
- raw/cluster/family/Core 4 consensus
- overall and conditional residual correlations
- cross-target correlation for normal and 2024-01-like periods

Phase 1 can reorder or close the six V4 cohort hypotheses.

### Phase 2 — Cause and detectability diagnosis

Forecast training runs: **0**. Diagnostic classifier fits are reported separately and never registered as forecast runs.

The analysis is sequential to avoid sparse cross-products.

1. `CF × NWP wind`
2. `CF × GFS-LDAPS disagreement`
3. `CF × direction sector`
4. `CF × ramp magnitude`
5. hour/daytime only when an earlier cut remains unexplained

Required cohort work:

- High-wind: use SCADA wind only as a teacher label, then measure the precision, recall, PR-AUC, and fold stability of an inference-safe GFS/LDAPS proxy before authorizing any high-wind gate
- G1/G2 2024-01: boundary mass, broad bias, shared latent-regime correlation, and cross-winter transfer
- G2 2023-12: outer-train-defined top-event prototype, hourly event teardown, and event detectability
- G3 2023-11: fine-bin official composition and three-class residual-sign structure
- G1 2023-12: G1/G2 prediction-difference and spatial/direction interaction
- G3 2024-01: weighting-plus-conditional-correction split

Baseline sensitivity uses:

1. same-fold other months
2. cold-season months
3. same calendar month in another year, labeled as cross-fold sensitivity
4. matched actual CF plus matched inference-safe weather regime

The `within-bin` claim is considered strong only when it remains at least 80% under 10% generation bins and the matched-regime baseline. A result below 50% retracts the strong regime interpretation; 50% to 80% remains mixed and cannot open a broad-only correction branch by itself.

### Phase 3 — Gated candidate generation

Forecast training runs: **13 on the shared-regime route, 17 on the group-specific route**.

Candidate branches:

| Branch | Runs | Open condition |
|---|---:|---|
| FiCR boundary correction | 3 | material near-6 or near-8 actual-weighted mass and positive simulated net migration |
| Broad regime calibration | 2 shared or 6 group-specific | detectability and cross-winter transfer pass; shared route also requires cross-target evidence |
| G2 event expert | 2 | event detector gate passes without validation-label leakage |
| G3 sign+magnitude expert | 2 | residual sign is conditionally separable and offset correction is rejected |
| G1/G3 adaptive weighting | 4 | official fine-bin composition remains material |

No candidate uses hard-coded `2024-01`, actual generation at inference, SCADA wind at inference, or validation-fold residuals in its gate.

#### Detectability gate

- strong: ROC-AUC at least 0.75, PR-AUC lift at least 1.5 times prevalence, every scored held-out fold ROC-AUC at least 0.65, and cross-winter direction consistent
- exploratory only: ROC-AUC from 0.60 to below 0.75
- closed: ROC-AUC below 0.60, no PR lift, or unstable cross-winter sign

An exploratory-only detector cannot create a submission candidate.

#### Shared-regime gate

Use a shared detector with group-specific correction coefficients only when:

- all three 2024-01 biases have the same sign on official rows
- at least two of the three target-pair residual correlations rise by at least 0.10 versus matched normal rows
- the day-block-bootstrap interval for the correlation increase excludes zero for those pairs
- a shared detector passes the detectability and cross-winter gates

Otherwise use group-specific calibration or close the branch.

### Phase 4 — Meta-validation and conditional composition

New forecast training runs: **0**.

Evaluate 16 to 30 deterministic compositions:

- broad-only versus event-only versus two-layer broad-plus-event correction
- G1/G2 shared gate with group coefficients versus group-specific gates
- G3 weighting plus conditional sign/magnitude correction
- conditional family blend based on inference-safe regime probabilities

Selection uses official mean and robust score, FiCR migration, worst hard-cohort score, distribution guards, hard-cohort residual correlation, and FiCR class disagreement. Overall residual correlation alone cannot authorize or reject a blend.

### Phase 5 — Confirmatory retraining

Forecast training runs: **4 to 6**.

Retrain the two or three surviving forecast candidates with two frozen seeds. Require consistent direction across held-out temporal folds, cross-winter slices, official score components, and distribution guards.

### Phase 6 — Information-first submission

New forecast training runs: **0**. Planned submissions: **3 to 5**.

Submit isolated causal contrasts first:

1. G1 boundary/broad calibration only
2. G2 event/regime correction only
3. G3 composition/sign correction only
4. safe combined V5 only after the isolated results are recorded
5. aggressive combined V5 only when it answers a remaining selection question

Every submission record states the hypothesis, changed target/factor, expected FiCR migrations, possible outcomes, and decision unlocked.

## Candidate Selection Objective

The objective is a gate hierarchy, not a single overfit scalar.

1. Official robust score must not be worse than the anchor beyond the frozen numerical tolerance.
2. Official mean score must improve or remain on the Pareto frontier with a material FiCR gain.
3. Actual-weighted FiCR migration must be net positive, including regressions from `4` to `3` or `0`.
4. No hard cohort can deteriorate beyond the catalog guard.
5. Prediction volume, capacity-factor tail, clipping, and correction magnitude must remain within the frozen safe envelope.
6. Conditional residual diversity or FiCR class disagreement must add value in the cohort where the candidate is intended to help.

Public leaderboard alignment can choose among locally valid metrics but cannot override integrity, leakage, or distribution gates.

## Inference-Safety Rules

- Actual generation and actual generation bins are allowed only in diagnostic labels, training sample weights, and validation metrics.
- SCADA wind is teacher-only. A SCADA-discovered regime must be reproduced with GFS, LDAPS, direction, spread, or ramp before opening a candidate branch.
- Top-error-day labels are defined from outer-training history only. The held-out fold never labels itself.
- Base predictions from another target are inference-safe only when they are produced without that target's hidden label and aligned by timestamp.
- `pred_g1 / cap_g1 - pred_g2 / cap_g2` and the raw G1-G2 prediction difference are permitted candidate features after OOF/test schema parity checks.
- No explicit year-month event identity is available to a forecast candidate.

## Output Artifacts

Primary analysis run: `gbdt_official_ficr_diagnostics_v5`.

Detailed outputs:

- `reports/analysis_runs/gbdt_official_ficr_diagnostics_v5.json`
- `reports/analysis_runs/gbdt_v5_official_year_month.csv`
- `reports/analysis_runs/gbdt_v5_ficr_buckets.csv`
- `reports/analysis_runs/gbdt_v5_recoverable_ficr_mass.csv`
- `reports/analysis_runs/gbdt_v5_ficr_migration.csv`
- `reports/analysis_runs/gbdt_v5_official_top_days.csv`
- `reports/analysis_runs/gbdt_v5_official_generation_decomposition.csv`
- `reports/analysis_runs/gbdt_v5_baseline_sensitivity.csv`
- `reports/analysis_runs/gbdt_v5_peak_cohort_drilldowns.csv`
- `reports/analysis_runs/gbdt_v5_high_wind_proxy.csv`
- `reports/analysis_runs/gbdt_v5_conditional_correlation.csv`
- `reports/analysis_runs/gbdt_v5_ficr_class_disagreement.csv`
- `reports/analysis_runs/gbdt_v5_family_winners.csv`
- `reports/analysis_runs/gbdt_v5_event_detectability.csv`
- `reports/analysis_runs/gbdt_v5_public_alignment.csv`
- `reports/gbdt_official_ficr_diagnostics_v5_report_ko.md`

Candidate and submission outputs use existing V4 registry patterns with V5-specific catalog versions and immutable source fingerprints.

## Dashboard Scope

Add one V5 analysis view rather than one view per model. The bounded JSON contains:

- official versus all-row peak map
- six-cohort FiCR bucket and normalized-bias table
- Recoverable FiCR Mass and tail mass
- migration summaries
- conditional residual and FiCR class-disagreement summaries
- raw/cluster/family/Core 4 consensus
- event detectability and cross-winter gates
- public alignment sample size and stable rank relationships
- candidate and submission gate status

Full row-level and pairwise detail remains in linked CSV files. `reports/dashboard.html` and `reports/results_manifest.json` remain below 4,000,000 bytes.

## Testing Strategy

Use test-first development for every production unit.

- Threshold tests cover exact `0.04`, `0.06`, `0.08`, `0.10`, `0.15`, and `0.20` boundaries.
- FiCR reconciliation tests compare V5 metrics with `official_group_metrics` for every target.
- Migration tests conserve row count and actual-generation mass and verify settlement delta.
- Duplicate-fold tests prove top-day ranking cannot double-count repeated timestamps.
- Decomposition tests reconcile under 10% bins and every baseline mode.
- Conditional-correlation tests verify cohort masks and cross-target timestamp alignment.
- Leakage tests reject SCADA, actual, residual, event label, or validation-derived columns at inference interfaces.
- Detectability tests prove outer-valid residuals never define outer-valid labels.
- Cross-winter tests enforce train/validation year separation.
- Public alignment tests preserve unmatched submissions and enforce sample-size gates.
- Integration tests reproduce all 60 compatible OOF runs and the 48,265 canonical rows.
- Dashboard tests verify the V5 route, bounded JSON, artifact links, and full `YYYY-MM` labels.
- Final verification runs strict JSON validation, source-hash preservation, the full test suite, HTTP checks, and rendered dashboard checks.

## Failure and Stop Gates

- Stop if official metrics do not reconcile with V2.
- Stop official publication if duplicate-fold handling is unresolved.
- Close a cohort branch when its official-only peak or FiCR loss is not material.
- Close a broad-regime branch if fine-bin or matched-baseline analysis retracts the within-bin claim.
- Close an event expert when detectability or cross-winter transfer fails.
- Close a shared detector when conditional cross-target evidence fails.
- Close a correction when actual-weighted class migration is not net positive.
- Close a candidate when distribution or inference-safety gates fail, even if local mean score improves.
- Do not infer public-alignment weights from an undersized or untraceable submission sample.

## Run and Submission Budget

| Phase | Forecast training runs | Diagnostic fits / compositions | Submissions |
|---|---:|---:|---:|
| 0 | 0 | metric and integrity checks | 0 |
| 1 | 0 | 60-run official diagnostics | 0 |
| 2 | 0 | detectability and transfer fits | 0 |
| 3 | 13 shared-route or 17 group-route | catalog gates | 0 |
| 4 | 0 | 16-30 compositions | 0 |
| 5 | 4-6 | confirmatory evaluation | 0 |
| 6 | 0 | submission contrasts | 3-5 |
| **Total** | **17-23** | bounded by gates | **3-5** |

## Non-goals

- No V5 model training during plan authoring.
- No hidden test-label use.
- No hard-coded January or December correction.
- No direct SCADA feature at test inference.
- No global hyperparameter sweep unrelated to a verified cohort mechanism.
- No promotion based on all-row MAE alone.
- No interpretation of proxy association as causal proof.
- No fitted public-selection objective when the traceable submission sample is too small.
