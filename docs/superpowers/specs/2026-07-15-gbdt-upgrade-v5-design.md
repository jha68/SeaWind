# GBDT Upgrade V5 Design — Revision 3

Revision date: 2026-07-15
Status: reviewed design revision; implementation not started

## Goal

Build a score-aligned GBDT V5 workflow that first replaces the V4 MAE-centered monthly diagnosis with official-row and FiCR-centered evidence, then opens only the correction, expert, weighting, and ensemble experiments justified by that evidence. V5 must improve the DACON-style objective without memorizing a specific month, using unavailable test SCADA, or treating highly correlated runs as independent confirmation.

## Decision and Alternatives

Three approaches were considered.

1. Train the V4-proposed calibration and event experts while official/FiCR diagnostics are built in parallel. This is faster but can optimize the wrong cohorts if the official-row peak order differs from the all-row MAE order.
2. Add a small FiCR threshold correction directly to the V4 ensemble. This is cheap, but it does not distinguish the broad 2024-01 regime, the event-driven G2 2023-12 failure, and the composition-driven G3 2023-11 failure.
3. Make official/FiCR diagnostics a hard gate before any V5 forecast-model training. This delays candidate training but prevents MAE-centered prioritization from conflicting with the leaderboard evidence that FiCR separates the strongest submissions.

Option 3 is selected. Phase 0 through Phase 2 produce no new forecast-model run. Their results can reorder, narrow, or close the Phase 3 candidate branches.

The Revision 1 feedback was evaluated through three alternatives:

1. Rename the ambiguous metrics and add leakage warnings while leaving the evaluation topology unchanged. This is cheap but leaves hypothesis-selection and conditional-composition bias unresolved.
2. Preserve the seven-phase structure while adding directional/cap-aware FiCR evidence, hypothesis freeze, forward-nested evaluation, lineage-aware public evidence, and equivalent deterministic confirmation. This closes the important validity gaps without reopening the frozen fold schema.
3. Create a new blind holdout and redesign the fold schema. This offers stronger independent confirmation but is not credible after 2024-01 has already influenced discovery and would invalidate V3/V4 comparability.

Revision 1 selected option 2. Revision 2 closes the remaining operational ambiguities: cap-specific binary detectability, clipping parity, frozen numerical materiality, matching nested anchor populations, explicit temporal coverage, composition-catalog freeze, and exact reconciliation tests. Revision 3 registers three target-only public contrasts and freezes their scoped actual decisions. The original Phase 3 catalog sizes remain maximum budgets, not mandatory run counts; Phase 0 through Phase 2 may close or simplify branches before training.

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

### Public actual evidence added in Revision 3

All three files contain 8,760 aligned timestamps and change only the intended
target. The maximum non-target deviation is `3.64e-12`, which is CSV
serialization noise. The score identity reconciles within `5e-11`.

| Run | Target change | Δ Total | Δ 1-nMAE | Δ FiCR | Actual decision |
|---|---|---:|---:|---:|---|
| `gbdt_v4_info_g2_no_lgb_mixed` | remove the 50% G2 LGB Mixed source and renormalize Cat/XGB | -0.0013418234 | -0.0003822388 | -0.0023014080 | reject |
| `gbdt_v4_confirm_g3_xgb_a250` | G3 XGB A2.75 → A2.50 at the current 35% component weight | +0.0000528197 | +0.0000849510 | +0.0000206883 | neutral |
| `gbdt_v4_confirm_g2_cat_a185` | G2 Cat A2.25 → A1.85 at the current 25% component weight | -0.0000308238 | -0.0000362264 | -0.0000254212 | neutral |

The G2 no-LGB loss is material and 85.76% of its total-score loss comes from
the FiCR component. This proves that the current G2 blend needs the LGB Mixed
presence; it does not identify the hidden test rows or prove that every
possible LGB down-weighting is harmful. The two alpha substitutions are well
below the frozen `+0.0003` material total-score gain. Neutrality retains the
incumbent A2.25/A2.75 settings; it does not prove that those settings are
universally optimal.

Revision 3 freezes three scoped decisions:

```text
G2_LGB_GLOBAL_REMOVAL_CURRENT_V3_BLEND
  status = CLOSED_BY_ACTUAL
  incumbent = LGB Mixed 50%
  reopen = inference-safe conditional regime weighting only

G2_CAT_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT25
  status = CLOSED_BY_ACTUAL_NO_MATERIAL
  incumbent = A2.25
  reopen = a new backbone/objective/weighting mechanism lineage only

G3_XGB_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT35
  status = CLOSED_BY_ACTUAL_NO_MATERIAL
  incumbent = A2.75
  reopen = a new regime-specific mechanism or backbone lineage only
```

These closures ban adjacent global alpha sweeps and repeated full-family
removal submissions. They do not block FiCR boundary-risk correction, event
experts, or inference-safe conditional weighting.

## Metric Contract

### Official population

For target capacity `C`, an OOF row is official when:

```text
actual >= 0.10 * C
```

For official rows:

```text
signed_error_rate = (prediction - actual) / C
error_rate = abs(signed_error_rate)
direction = overprediction when signed_error_rate > 0
            underprediction when signed_error_rate < 0
            exact when signed_error_rate = 0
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

### Directional and cap-aware FiCR recovery

Every boundary and tail mass is split by signed error direction. A positive mean bias cannot authorize a downward correction unless the overprediction mass and feasible cross-fitted gain support it.

```text
near_6_overprediction_mass  = actual-weighted share with +6% < signed_error_rate <= +7%
near_6_underprediction_mass = actual-weighted share with -7% <= signed_error_rate < -6%
near_8_overprediction_mass  = actual-weighted share with +8% < signed_error_rate <= +10%
near_8_underprediction_mass = actual-weighted share with -10% <= signed_error_rate < -8%

hard_tail_overprediction_mass  = actual-weighted share with signed_error_rate > +20%
hard_tail_underprediction_mass = actual-weighted share with signed_error_rate < -20%
hard_tail_mass = hard_tail_overprediction_mass + hard_tail_underprediction_mass
```

`hard_tail` is descriptive, not theoretically unrecoverable.

For a correction cap `c` in `{0.01, 0.02, 0.03}`, a row is recoverable under that cap when an oracle correction in the error-reducing direction, with magnitude at most `c * capacity`, can move it to a better FiCR class. V5 publishes overprediction, underprediction, actual-generation mass, settlement-value gain, and resulting best class separately for every cap.

```text
recoverable_under_cap_{1pct|2pct|3pct}_{overprediction|underprediction}_mass
oracle_gain_under_cap_{1pct|2pct|3pct}
```

The legacy local-band upper bound is retained only under the explicit name:

```text
optimistic_boundary_gain_ceiling =
  (sum(actual * 1 for 6-7% rows) + sum(actual * 3 for 8-10% rows))
  / sum(actual * 4 for all official rows)
```

This quantity assumes perfect direction knowledge and ideal recovery of the named bands. It is not the total theoretical FiCR ceiling.

For each cap, V5 distinguishes:

- `oracle_gain_under_cap`: residual direction and optimal row-level correction are known; this is an unattainable diagnostic upper bound
- `cross_fitted_feasible_gain`: the observed held-out FiCR gain from an inference-safe detector and capped correction; this is an estimate, not a ceiling
- `oracle_feasible_gap`: oracle gain minus cross-fitted feasible gain; a large gap indicates a detectable-proxy or gating problem

### Detector operating-point metrics

The three-class boundary head retains probabilities for diagnosis:

```text
p4 = P(inside_6)
p3 = P(between_6_and_8)
p0 = P(outside_8)
expected_ficr_loss = 0 * p4 + 1 * p3 + 4 * p0
```

Macro one-vs-rest ROC-AUC, weighted ROC-AUC, and per-class PR-AUC are descriptive only and never authorize correction. Operational gates use a separate cap- and direction-specific binary target:

```text
recoverable_failure_under_cap_c_direction = 1
```

The positive class contains official rows whose current class is `3` or `0` and whose class improves after an oracle correction with the same frozen cap, direction, and final clipping contract. Each cap/direction head estimates the probability of recoverable settlement gain; the applied gate score is expected recoverable settlement value, not a multiclass macro AUC.

```text
q34 = P(recoverable 3 -> 4 under cap c and direction d)
q03 = P(recoverable 0 -> 3 under cap c and direction d)
q04 = P(recoverable 0 -> 4 under cap c and direction d)
recoverable_probability = q34 + q03 + q04
expected_recoverable_value = 1 * q34 + 3 * q03 + 4 * q04
```

The three transitions are mutually exclusive training labels. Binary ROC-AUC and PR-AUC use `recoverable_probability` against any recoverable transition; correction-budget ranking uses `expected_recoverable_value`.

ROC-AUC and PR-AUC alone are not sufficient for correction selection. At gate coverage budgets of 5% and 10%, V5 reports row and actual-weighted precision, recall, correction coverage, and FiCR-loss capture.

```text
precision_at_correction_budget_5pct
precision_at_correction_budget_10pct
recall_at_correction_budget_10pct
actual_weighted_recall_at_correction_budget_10pct
recoverable_ficr_loss_capture_at_budget_10pct_cap_{1pct|2pct|3pct}
```

FiCR loss is `actual * (4 - unit_price)`. For cap `c` and direction `d`, the denominator is the sum of oracle-recoverable FiCR loss under that same cap and direction after clipping. Results use a long format with `cap`, `direction`, `coverage_budget`, `loss_capture`, and denominator mass, so detectors with different caps are never compared against different hidden denominators. A detector is operationally strong only when its cap-matched top-10% gate captures at least 25% of recoverable FiCR loss and has at least 1.5× precision lift over prevalence, in addition to the binary discrimination gates defined later.

### Final prediction clipping contract

All oracle, cheap-policy, calibration, composition, migration, OOF, and submission calculations use the same final prediction path:

```text
bounded_delta = clip(raw_delta, -cap * capacity, +cap * capacity)
corrected_prediction = clip(base_prediction + bounded_delta, 0, capacity)
```

Recoverability and oracle gain are computed from `corrected_prediction`, not the unclipped delta. No diagnostic may claim a transition that the submission inference path cannot produce.

### Actual-weighted FiCR migration

Every correction candidate produces a before/after matrix over classes `4`, `3`, and `0`. Each cell includes row count, actual-generation sum, actual-generation share, and settlement-value delta. Net migration is positive only when actual-weighted gains exceed actual-weighted regressions.

### Consensus units

V5 reports four levels separately:

- raw run consensus
- near-duplicate residual-cluster consensus
- model-family consensus
- Core 4 consensus

Raw `60/60` agreement is never described as 60 independent confirmations.

### Frozen materiality and guardrail constants

Phase 0 writes these values into the metric/hypothesis contract before any Phase 3 candidate result exists:

```text
robust_score_tolerance = -0.0005
mean_score_material_gain = +0.0003
ficr_material_gain = +0.0006
minimum_material_oracle_gain = +0.0012
worst_target_score_tolerance = -0.0010
worst_hard_cohort_score_tolerance = -0.0020
prediction_volume_warning_fraction = 0.05
prediction_volume_block_fraction = 0.10
g3_near_zero_threshold = 0.04 capacity error
```

The score/target tolerances preserve the V4 guard scale. `ficr_material_gain=0.0006` contributes `0.0003` total score when `1-nMAE` is unchanged, and the oracle floor is twice that FiCR gain so a branch has room to survive imperfect detection.

Correction magnitude is governed by the candidate's frozen 1%, 2%, or 3% capacity cap; any post-clipping path that exceeds its declared pre-clipping cap is an integrity failure.

A branch closes when `oracle_gain_under_cap < minimum_material_oracle_gain`. A cheap policy may remove the complex branch only when all guards pass, its FiCR gain is at least `ficr_material_gain`, its actual-weighted migration value is positive, and `cheap_gain / oracle_gain >= 0.80`. A complex branch opens only when its remaining oracle gap is at least `ficr_material_gain` and its detector operating gate passes.

## Architecture

V5 adds focused modules rather than extending the 1,300-line V4 diagnostics entry point.

### `metrics_gbdt_v5.py`

Owns pure, reusable official/FiCR calculations:

- official row masking
- signed and absolute error-rate bands and FiCR classes
- direction-split actual-weighted bucket summaries
- cap-aware recoverable mass, `oracle_gain_under_cap`, and `optimistic_boundary_gain_ceiling`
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
- oracle, best-constant, and simple-linear cheap-policy evaluation
- gate-coverage and correction-distribution shift summaries

### `regime_context_gbdt_v5.py`

Builds two explicitly separated feature sets.

1. Teacher-only context: SCADA wind and labels derived from actual residual behavior.
2. Inference-safe context: GFS/LDAPS wind, direction, spread, ramp, time features, base predictions, cross-family disagreement, stopped probability, cross-target prediction differences, and family-specific G1-G2 spreads.

Teacher-only columns fail validation if passed to a forecast, calibration, gate, or test-prediction interface.

### `analyze_gbdt_official_diagnostics_v5.py`

Orchestrates source discovery, canonical OOF audits, aggregation, bounded publication, and the Korean report. It reuses V4 normalization and context-loading behavior where the contracts are identical, but all official/FiCR tables are produced by the V5 metric and diagnostic modules.

### `evaluate_gbdt_regime_detectability_v5.py`

Evaluates whether a hard-event or broad-regime label can be detected from inference-safe features before an expert model is authorized.

- Boundary-risk, shared-state, and event label rules and thresholds are defined from outer-training history only.
- Outer-validation residuals may instantiate the frozen label rule for scoring, but cannot change the fitted threshold, model, features, operating point, or prediction.
- Negatives are matched on target, season, and base-predicted capacity factor.
- Outputs include ROC-AUC, PR-AUC, prevalence-normalized PR lift, Brier score, calibration, fold stability, availability-aware temporal transfer, correction-budget precision/recall, actual-weighted recall, and FiCR-loss capture.

Boundary risk is a three-class outer-fold target: `inside_6`, `between_6_and_8`, or `outside_8`. It is never an inference feature. The applied correction has the form:

```text
p_boundary_risk = f(base prediction, NWP, disagreement, direction,
                    ramp, family spread, stopped probability)
final_prediction = base_prediction + p_boundary_risk * capped_delta(X)
```

The shared hard-state label is residual-based rather than calendar-based. At a timestamp, it is positive when at least two official targets have `signed_error_rate > 0.08`, using the label rule frozen before scoring that outer fold. The detector may be audited for concentration in 2024-01, but `2024-01` is never its positive label.

### `freeze_gbdt_hypotheses_v5.py`

Writes one immutable Phase 2 hypothesis artifact before candidate training. For every open branch it freezes:

- target and intended audit cohorts
- residual-derived label rule and direction
- inference-safe feature allowlist
- correction cap candidates
- primary metric and operating budget
- class-migration, hard-cohort, and distribution guardrails
- cheap-policy result and authorized model complexity
- source evidence hashes

Outer-fold results may close a frozen hypothesis but cannot change its direction, label threshold, feature list, cap grid, or primary metric. Any post-freeze change requires a new catalog version and is exploratory.

### `analyze_gbdt_public_alignment_v5.py`

Joins only traceable submitted run IDs with local metrics and recorded public score components. It reports raw submission count, unique provenance lineage count, effective independent prediction-delta cluster count, Spearman rank correlations, and leave-one-lineage-out stability.

```text
lineage_id = hash(root ancestor submission SHA,
                  base model family,
                  changed target scope,
                  mechanism family,
                  feature lineage,
                  training-data lineage)
prediction_delta = candidate prediction - internal anchor prediction
delta clusters merge candidates when absolute Pearson correlation >= 0.995
effective_independent_count = min(unique_lineage_count, delta_cluster_count)
```

Sample-size gates use `effective_independent_count` rather than the raw submission count. It does not fit selection weights when the effective count is below 15; with 8 to 14 it provides directional ranking evidence only, and below 8 it publishes a sample-size warning without weight recommendations. For every reported Spearman relationship it also publishes a lineage-bootstrap 95% interval, rank-direction consistency, and leave-one-lineage-out sign consistency. Public evidence never changes a frozen Phase 2 hypothesis direction.

The Revision 3 registry contains 11 scored rows. The three new prediction-delta vectors have a maximum pairwise absolute correlation of `0.141193` (`<= 0.142`), so they are not duplicate delta clusters with each other. The effective count for all 11 remains unknown until every traceable submission is clustered; raw count 11 never authorizes a fitted public-selection objective.

Missing root, feature, or training-data lineage metadata makes a submission untraceable for correlation fitting; it remains visible in the audit inventory.

### Dual benchmark registry

V5 maintains two benchmarks with different roles:

1. Internal causal anchor: `gbdt_weighted_ensemble_v3`, public total `0.6291529638`; this is fully reproducible and controls local causal contrasts.
2. Recorded team leaderboard benchmark: `NEXT_SUBMIT_coordinate_spatial_gridcoords_w0p30`, public total `0.6337835672`; its prediction artifact is currently absent from the workspace, so its status is `metadata_only`.

The team benchmark cannot enter blending, correlation, or diversity selection until the exact submission file and provenance are supplied. After acquisition, V5 may compare prediction correlation, group deltas, NWP-high-wind-proxy deltas, and FiCR-sensitive prediction spread, but the internal anchor remains the causal baseline.

### Candidate modules

- `calibration_gbdt_v5.py`: cross-fitted boundary-risk detector, capped tiny correction, and broad-regime residual calibration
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
- final `[0, capacity]` clipping parity across every diagnostic and inference path
- direction-split near-boundary and hard-tail mass
- cap-aware oracle recovery for 1%, 2%, and 3% capacity corrections
- migration matrix conservation
- conditional-correlation cohort masks
- boundary-risk and shared-hard-state label contracts
- forward-nested composition isolation contract
- traceability, lineage, and effective-cluster mapping for public submissions
- reconciliation of the 11 scored registry records, including the three Revision 3 target-only contrasts and their submission SHA256 values
- scoped `CLOSED_BY_ACTUAL` status and reopening rules in the hypothesis freeze
- dual-benchmark artifact availability state
- gate-coverage and correction-distribution shift formulas
- all materiality, score, worst-target, worst-cohort, volume, correction-cap, and G3 near-zero constants
- cheap-policy and composition-selection objectives and tie-breaks

Any failure blocks Phase 1 publication.

### Phase 1 — Official/FiCR diagnosis

Forecast training runs: **0**.

Required outputs:

- all-row versus official-only peak comparison
- official monthly score, `1-nMAE`, FiCR, bucket distribution, bias, and top days
- official 10% generation-bin decomposition
- overprediction/underprediction near-6, near-8, and hard-tail mass
- 1%, 2%, and 3% cap-aware oracle mass and value gain
- daily and event-level official FiCR-loss concentration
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

The G3 residual-sign classes are frozen in Phase 0:

```text
underprediction = signed_error_rate < -0.04
near_zero = abs(signed_error_rate) <= 0.04
overprediction = signed_error_rate > +0.04
```

Phase 2 may reject this three-class mechanism but cannot retune the 4% threshold after viewing separability.

Before any complex Phase 3 branch opens, Phase 2 evaluates a cross-fitted cheap-policy ladder under the same forward temporal isolation:

1. `oracle_gain_under_cap`: exact residual direction and optimal capped correction
2. best constant signed correction selected from `{-3%, -2%, -1%, -0.5%, 0%, +0.5%, +1%, +2%, +3%}` on inner history and frozen on outer validation
3. simple linear shrinkage `clip(a + b * predicted_cf, -cap, +cap)` fit on inner history and frozen on outer validation

The cheap-policy objective is frozen before evaluation:

1. reject policies with `1-nMAE delta < -0.0005`, non-positive migration value, cap violation, or any hard guard failure
2. maximize official total score on the inner history
3. for total-score ties within `1e-6`, prefer higher FiCR gain, then higher migration value, then smaller mean absolute correction

The chosen policy is applied unchanged to the outer block. If the best constant or linear policy captures at least 80% of the corresponding oracle gain, has `FiCR gain >= 0.0006`, positive class migration, and all guards pass, the more complex detector or residual-GBDT variant for that mechanism is removed from the catalog. The branch closes when oracle gain is below `0.0012`. If oracle gain is material but both simple policies and the detector operating gate fail, the branch closes as currently unexploitable.

G2 event evidence is published at three levels: anchor top days, Core family consensus, and residual-cluster consensus. First form provisional outer-training days with at least 12 official hourly rows, then compute their 10th-percentile actual official-generation mass. A day is eligible only when it has at least 12 official rows and mass of at least `max(1.2 * capacity, that frozen 10th percentile)`. A family marks an eligible day hard when its official daily FiCR-loss contribution exceeds that family's outer-training 90th percentile. All learned percentiles come from the outer-training block and are frozen on the outer block. An event expert opens only when at least two of CatBoost/LightGBM/XGBoost mark the day hard, or at least two independent residual clusters agree under the same frozen rule. Anchor-only event days remain diagnostic.

Phase 2 ends by writing and hashing `reports/analysis_runs/gbdt_v5_hypothesis_freeze.json`. Because the existing OOF data, including 2024-01, influenced discovery, later evaluation is described as locked nested replay rather than blind confirmation.

Baseline sensitivity uses:

1. same-fold other months
2. cold-season months
3. same calendar month in another year, labeled as cross-fold sensitivity
4. matched actual CF plus matched inference-safe weather regime

The `within-bin` claim is considered strong only when it remains at least 80% under 10% generation bins and the matched-regime baseline. A result below 50% retracts the strong regime interpretation; 50% to 80% remains mixed and cannot open a broad-only correction branch by itself.

#### Winter and shared temporal blocks

Calendar windows are fixed as half-open intervals:

```text
winter_2022_23 = [2022-12-01 00:00, 2023-03-01 00:00)
winter_2023_24 = [2023-12-01 00:00, 2024-03-01 00:00)
winter_2024_25 = [2024-12-01 00:00, 2025-03-01 00:00)
```

Canonical OOF availability makes these incomplete: G1/G2 cover only January-February 2023 for `winter_2022_23`; G3 has no OOF rows there; and all groups cover only December 2024 for `winter_2024_25`. Therefore:

- G1/G2 may report one partial forward transfer from January-February 2023 to December 2023-February 2024.
- G3 cross-winter transfer is `NOT_AVAILABLE`; it uses forward seasonal-block stability instead.
- A shared three-target detector cannot claim cross-winter generalization. It uses aligned shared blocks and reports one-step forward transfer only.
- No result is described as generalization across multiple winters.

Shared OOF blocks are:

```text
S1 = [2023-07-01, 2024-01-01)  # G12-F2 with G3-F1
S2 = [2024-01-01, 2024-07-01)  # G12-F3 with G3-F2
S3 = [2024-07-01, 2025-01-01)  # G12-F3 with G3-F3
```

A shared-state label requires timestamp alignment, at least two official targets, and only OOF predictions/residuals that are in the same held-out evaluation role for that shared block. Missing or non-official targets do not count toward the two-target threshold. Shared forward evaluation is `S1 -> S2`, then `S1+S2 -> S3` with every label rule, feature, cap, and operating point frozen before its outer block.

### Phase 3 — Gated candidate generation

Maximum candidate runs: **13 on the shared-regime route, 17 on the group-specific route**. Cheap-policy and hypothesis gates may reduce the realized count.

Candidate branches:

| Branch | Runs | Open condition |
|---|---:|---|
| FiCR boundary policy | up to 3 | directional cap-aware oracle gain; either a passing cheap policy or boundary-risk operating gate; positive nested migration |
| Broad regime calibration | 2 shared or 6 group-specific | detectability and the applicable partial-winter or forward-seasonal transfer pass; shared route also requires cross-target evidence |
| G2 event expert | 2 | event detector gate passes without validation-label leakage |
| G3 sign+magnitude expert | 2 | residual sign is conditionally separable and offset correction is rejected |
| G1/G3 adaptive weighting | 4 | official fine-bin composition remains material |

No candidate uses hard-coded `2024-01`, actual generation at inference, SCADA wind at inference, or validation-fold residuals in its gate.

The G1/G3 weighting branch may introduce generation-, boundary-risk-, or regime-dependent weights, but it may not reopen the closed G2 Cat or G3 XGB global alpha sweeps. The current G2 LGB Mixed source and 50% base weight remain the Phase 3 anchor. A G2 departure is allowed only as a Phase 4 frozen inference-safe conditional composition evaluated against that anchor; Phase 3 does not add a G2 global weight sweep.

Each group receives at most one boundary slot. A detector-backed slot is named `gbdt_v5_boundary_risk_g{1|2|3}_tiny`; a cheaper selected slot is named `gbdt_v5_boundary_{constant|linear}_g{1|2|3}_tiny`. Actual error band and residual sign are training labels and validation metrics only. A detector-backed candidate uses cross-fitted boundary-risk probability and an inference-safe capped correction at inference; a constant or linear candidate uses only its inner-selected frozen policy.

#### Detectability gate

- strong: cap-specific recoverable-failure binary ROC-AUC at least 0.75, PR-AUC lift at least 1.5 times prevalence, every scored held-out block ROC-AUC at least 0.65, the applicable partial-winter or forward-seasonal direction consistent, top-10% correction-budget precision lift at least 1.5, and cap-matched recoverable FiCR-loss capture at least 25%
- exploratory only: cap-specific recoverable-failure binary ROC-AUC from 0.60 to below 0.75
- closed: binary ROC-AUC below 0.60, no PR lift, or unstable applicable temporal-transfer sign

An exploratory-only detector cannot create a submission candidate.

#### Shared-regime gate

Use a shared detector with group-specific correction coefficients only when:

- the outer-train-frozen shared label is defined by simultaneous residual state rather than calendar identity
- at least two targets exceed `+8%` signed capacity error at each positive timestamp
- 2024-01 has elevated shared-detector activation as an audit result, not as the training label
- at least two of the three target-pair residual correlations rise by at least 0.10 versus matched normal rows
- the day-block-bootstrap interval for the correlation increase excludes zero for those pairs
- a shared detector passes the detectability and `S1 -> S2`, `S1+S2 -> S3` forward-block gates

Otherwise use group-specific calibration or close the branch.

#### Gate coverage shift guard

For every inference-safe gate, publish OOF total, fold-level, and test coverage; gate-probability distribution; correction-magnitude distribution; predicted-CF distribution; group prediction volume; and upper-tail clipping frequency.

Let `m` be median OOF fold coverage, `IQR` its interquartile range, and use a 0.5-percentage-point stabilizer for low base rates:

```text
stabilized_ratio = (test_coverage + 0.005) / (m + 0.005)
```

- warning when `abs(test_coverage - m) > max(0.02, 2 * IQR)` **or** `stabilized_ratio` lies outside `[0.5, 2.0]`
- submission block when `abs(test_coverage - m) > max(0.05, 3 * IQR)` **or** `stabilized_ratio` lies outside `[1/3, 3]`

A warning candidate is aggressive-only. A blocked candidate cannot be submitted even if local score improves.

### Phase 4 — Meta-validation and conditional composition

New forecast training runs: **0**.

Evaluate 16 to 30 deterministic compositions with forward-nested OOF:

- broad-only versus event-only versus two-layer broad-plus-event correction
- G1/G2 shared gate with group coefficients versus group-specific gates
- G3 weighting plus conditional sign/magnitude correction
- conditional family blend based on inference-safe regime probabilities

Before reading F2/F3 or S2/S3 composition results, V5 writes and hashes `configs/gbdt_v5_composition_catalog.json` with the component sets, allowed weight grid, gate-threshold grid, correction caps, target scope, primary objective, tie-breaks, and evaluation keys. Any composition added after outer results is placed in a new exploratory catalog version and cannot become the confirmatory winner in that cycle.

Conditional weights, gate thresholds, correction caps, and component choices are selected on earlier inner OOF folds and applied unchanged to the next outer fold:

```text
G12: optimize on F1 -> evaluate on F2
     optimize on F1+F2 -> evaluate on F3
G3:  optimize on F1 -> evaluate on F2
     optimize on F1+F2 -> evaluate on F3
```

F1 has no earlier OOF selection block and is discovery-only for conditional composition. No outer-fold metric may change a later-reported result for that same outer fold. After the nested decision is frozen, a full-history composition may be created for test inference, but its full-OOF refit score is descriptive rather than selection evidence.

Candidate and anchor are recomputed on exactly the same outer evaluation keys. Selection tables contain separate fields:

```text
candidate_nested_F2_F3_score
anchor_nested_F2_F3_score
delta_nested_F2_F3
nested_target_robust = mean(F2, F3 target scores) - 0.3 * std(F2, F3 target scores)
candidate_full_oof_refit_score_descriptive
anchor_full_oof_score_descriptive
```

For shared compositions the equivalent evidence uses aligned `S2` and `S3` keys. Two-block nested robust metrics are not labeled or compared as the legacy three-fold robust score.

The frozen Phase 4 objective first applies all score, FiCR, migration, target, hard-cohort, and distribution guards; among eligible compositions it maximizes `delta_nested_F2_F3`, then nested FiCR gain, then migration value, then prefers the smaller component count and correction magnitude.

Selection uses official mean and robust score, FiCR migration, worst hard-cohort score, distribution guards, hard-cohort residual correlation, and FiCR class disagreement. Overall residual correlation alone cannot authorize or reject a blend.

A component-level gate is necessary but never sufficient. The G3 XGB A2.50 component passed its Phase 3 alpha-selection gate but failed after insertion into the final V3 composition; therefore every promoted component must pass the matching forward-nested final-composition gate.

### Phase 5 — Equivalent confirmatory perturbation

Confirmatory slots: **4 to 6** for two or three survivors. Additional stochastic model fits range from **0 to 6**.

- stochastic detector or residual model: frozen seeds `42` and `2026`
- deterministic calibration or policy: expanding-history versus recent-12-month temporal fit when it has fitted parameters; otherwise 1,000-replicate day-block bootstrap plus the frozen adjacent-cap sensitivity check

Every survivor receives two equivalent confirmation views. Require consistent direction across forward outer folds, available winter/seasonal slices, official score components, class migration, and distribution guards. A deterministic policy is not counted as two independent confirmations merely because it was executed twice.

### Phase 6 — Information-first submission

New forecast training runs: **0**. Planned submissions: **3 to 5**.

Submit isolated causal contrasts first:

1. G1 selected boundary-policy/broad calibration only
2. G2 event/regime correction only
3. G3 composition/sign correction only
4. safe combined V5 only after the isolated results are recorded
5. aggressive combined V5 only when it answers a remaining selection question

Every submission record states the hypothesis, changed target/factor, expected FiCR migrations, possible outcomes, and decision unlocked.

Phase 6 rejects a submission when it repeats a scoped `CLOSED_BY_ACTUAL` hypothesis or when its prediction delta belongs to an already answered mechanism lineage with absolute delta correlation at least `0.995`. A new lineage may be submitted only when it changes the inference-safe mechanism and answers a new frozen question.

## Candidate Selection Objective

The objective is a gate hierarchy, not a single overfit scalar.

1. Official robust score delta must be at least `-0.0005` on the matching nested population.
2. Official mean score must gain at least `+0.0003` or remain on the Pareto frontier with FiCR gain at least `+0.0006` and the frozen `1-nMAE` guard.
3. Actual-weighted FiCR migration must be net positive, including regressions from `4` to `3` or `0`.
4. Worst-target score delta must be at least `-0.0010` and worst hard-cohort score delta at least `-0.0020` on matching keys.
5. Gate coverage, prediction volume, capacity-factor tail, clipping, and correction magnitude must remain within the frozen safe envelope.
6. Conditional residual diversity or FiCR class disagreement must add value in the cohort where the candidate is intended to help.
7. Candidate behavior must match the hashed Phase 2 hypothesis; outer results may reject but cannot retune it.
8. A complex branch must materially outperform the cheapest authorized constant or linear policy under the same nested evaluation.

Public leaderboard alignment can choose among locally valid metrics but cannot override integrity, leakage, or distribution gates.

A target prediction-volume move above 5% versus the internal anchor is warning/aggressive-only; above 10% is a rejection. Any correction-cap or final clipping contract violation is a rejection.

Internal GBDT success and team competitiveness are reported separately. Improvement over `gbdt_weighted_ensemble_v3` establishes pipeline progress; the gap to the metadata-only team leaderboard benchmark is contextual and cannot reject a locally valid causal experiment. Diversity against the team benchmark is unavailable until its exact file is acquired.

## Inference-Safety Rules

- Actual generation and actual generation bins are allowed only in diagnostic labels, training sample weights, and validation metrics.
- SCADA wind is teacher-only. A SCADA-discovered regime must be reproduced with GFS, LDAPS, direction, spread, or ramp before opening a candidate branch.
- Boundary-risk, shared-state, and top-event label rules and thresholds are defined from outer-training history only. Held-out residuals may instantiate those frozen rules for evaluation, but never participate in fitting, threshold selection, feature selection, cap selection, or operating-point selection.
- Base predictions from another target are inference-safe only when they are produced without that target's hidden label and aligned by timestamp.
- `pred_g1 / cap_g1 - pred_g2 / cap_g2`, raw and absolute G1-G2 prediction differences, and CatBoost/LightGBM/XGBoost-specific G1-G2 spreads are permitted candidate features after OOF/test schema parity checks.
- No explicit year-month event identity is available to a forecast candidate.
- Actual error band, residual direction, and the realized 4/3/0 FiCR class are never available to a boundary-risk candidate at inference.

## Output Artifacts

Primary analysis run: `gbdt_official_ficr_diagnostics_v5`.

Detailed outputs:

- `reports/analysis_runs/gbdt_official_ficr_diagnostics_v5.json`
- `reports/analysis_runs/gbdt_v5_metric_contract.json`
- `reports/analysis_runs/gbdt_v5_official_year_month.csv`
- `reports/analysis_runs/gbdt_v5_ficr_buckets.csv`
- `reports/analysis_runs/gbdt_v5_recoverable_ficr_mass.csv`
- `reports/analysis_runs/gbdt_v5_directional_boundary_mass.csv`
- `reports/analysis_runs/gbdt_v5_cap_recovery.csv`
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
- `reports/analysis_runs/gbdt_v5_detector_operating_points.csv`
- `reports/analysis_runs/gbdt_v5_event_consensus.csv`
- `reports/analysis_runs/gbdt_v5_cheap_policy_bounds.csv`
- `reports/analysis_runs/gbdt_v5_hypothesis_freeze.json`
- `reports/analysis_runs/gbdt_v5_gate_coverage_shift.csv`
- `reports/analysis_runs/gbdt_v5_temporal_transfer.csv`
- `reports/analysis_runs/gbdt_v5_nested_composition_evaluation.csv`
- `reports/analysis_runs/gbdt_v5_public_alignment.csv`
- `reports/analysis_runs/gbdt_v5_public_lineages.csv`
- `reports/benchmarks/gbdt_v5_dual_benchmark.json`
- `configs/gbdt_v5_composition_catalog.json`
- `reports/gbdt_official_ficr_diagnostics_v5_report_ko.md`

Candidate and submission outputs use existing V4 registry patterns with V5-specific catalog versions and immutable source fingerprints.

## Dashboard Scope

Add one V5 analysis view rather than one view per model. The bounded JSON contains:

- official versus all-row peak map
- six-cohort FiCR bucket and normalized-bias table
- directional near-boundary, cap-aware recovery, oracle-feasible gap, and hard-tail mass
- migration summaries
- conditional residual and FiCR class-disagreement summaries
- raw/cluster/family/Core 4 consensus
- event detectability and availability-aware temporal-transfer gates
- detector operating-budget and gate-coverage shift status
- raw/lineage/effective public-alignment counts and stable rank relationships
- internal causal anchor and team leaderboard benchmark artifact status
- candidate and submission gate status

Full row-level and pairwise detail remains in linked CSV files. `reports/dashboard.html` and `reports/results_manifest.json` remain below 4,000,000 bytes.

## Testing Strategy

Use test-first development for every production unit.

- Threshold tests cover exact `0.04`, `0.06`, `0.08`, `0.10`, `0.15`, and `0.20` boundaries.
- Direction tests separate equal-magnitude overprediction and underprediction and verify the applied correction helps only the intended direction.
- Cap-aware recovery tests cover 1%, 2%, and 3% capacity caps, multi-boundary crossings, actual-weighted value, and oracle-feasible naming.
- Clipping tests cover lower-bound clipping, upper-bound clipping, and simultaneous correction-cap plus capacity clipping.
- Oracle monotonicity tests require `oracle_gain_cap3 >= oracle_gain_cap2 >= oracle_gain_cap1` on identical rows.
- FiCR reconciliation tests compare V5 metrics with `official_group_metrics` for every target.
- Migration tests conserve row count and actual-generation mass and require migration settlement delta to equal `FiCR_after - FiCR_before` exactly within `1e-12`.
- Duplicate-fold tests prove top-day ranking cannot double-count repeated timestamps.
- Decomposition tests reconcile under 10% bins and every baseline mode.
- Conditional-correlation tests verify cohort masks and cross-target timestamp alignment.
- Leakage tests reject SCADA, actual, residual, event label, or validation-derived columns at inference interfaces.
- Detectability isolation tests prove changing outer-valid residuals cannot change outer-train-fitted label thresholds, models, operating points, or predictions; evaluation labels are allowed to change under the frozen rule.
- Boundary-detector tests keep multiclass metrics descriptive and apply gates only to cap/direction-specific recoverable-failure binary targets.
- Shared-label tests prove calendar month is absent, timestamps are aligned, all inputs share the same outer evaluation role, and at least two official targets are required.
- G3 sign tests freeze `near_zero` at absolute 4% capacity error.
- Operating-point tests verify correction-budget coverage and cap/direction-matched actual-weighted FiCR-loss denominators.
- Event-consensus tests reject ineligible low-mass and anchor-only top days and accept eligible 2-of-3 family or multi-cluster agreement.
- Cheap-policy tests prove constant and linear parameters are selected on inner history and frozen on outer validation.
- Materiality tests freeze all numerical thresholds before candidate results and cover the oracle floor, absolute cheap gain, capture ratio, and residual-opportunity rules.
- Composition-catalog tests reject post-outer-result changes unless the catalog version becomes exploratory.
- Nested-composition tests prove no outer row participates in its own gate, cap, component, or weight selection and require candidate/anchor parity on identical F2/F3 or S2/S3 keys.
- Winter tests enforce the exact half-open dates, report target-specific coverage, and prevent G3/shared evidence from being mislabeled as multi-winter generalization.
- Hypothesis-freeze tests reject post-freeze changes to direction, label rule, feature allowlist, cap grid, metric, or guardrail.
- Public alignment tests preserve unmatched submissions, cluster enriched provenance lineages, use effective independent count, and enforce lineage-bootstrap interval plus leave-one-lineage-out sign stability.
- Dual-benchmark tests keep the missing team artifact in `metadata_only` status and prohibit diversity calculation.
- Gate-shift tests cover absolute-or-relative warning/block logic, stabilized low-base-rate ratios, correction magnitude, and clipping cases.
- Confirmation tests route stochastic candidates to two seeds and deterministic candidates to equivalent temporal/resampling checks.
- Integration tests reproduce all 60 compatible OOF runs and the 48,265 canonical rows.
- Dashboard tests verify the V5 route, bounded JSON, artifact links, and full `YYYY-MM` labels.
- Final verification runs strict JSON validation, source-hash preservation, the full test suite, HTTP checks, and rendered dashboard checks.

## Failure and Stop Gates

- Stop if official metrics do not reconcile with V2.
- Stop official publication if duplicate-fold handling is unresolved.
- Close a cohort branch when its official-only peak or FiCR loss is not material.
- Close a broad-regime branch if fine-bin or matched-baseline analysis retracts the within-bin claim.
- Close an event expert when detectability or its applicable availability-aware temporal transfer fails.
- Close an event expert when the hard days are anchor-only rather than family/cluster consensus.
- Close a shared detector when conditional cross-target evidence fails.
- Close the whole branch when cap-specific oracle gain is below `0.0012`.
- Remove the complex branch only when a cheaper frozen policy gains at least `0.0006` FiCR, captures at least 80% of cap-specific oracle gain, has positive migration, and passes all guards.
- Close a correction when actual-weighted class migration is not net positive.
- Close or simplify a boundary branch when direction-split recoverable mass contradicts its intended correction direction.
- Close a candidate when distribution or inference-safety gates fail, even if local mean score improves.
- Block a submission when severe test gate-coverage shift exceeds the frozen guard.
- Do not infer public-alignment weights from an undersized effective lineage count or untraceable submission sample.
- Do not compute team-benchmark diversity while its exact prediction artifact is missing.

## Run and Submission Budget

| Phase | Maximum new candidate/model fits | Diagnostic fits / compositions | Submissions |
|---|---:|---:|---:|
| 0 | 0 | metric, label, lineage, and integrity contracts | 0 |
| 1 | 0 | 60-run directional official diagnostics | 0 |
| 2 | 0 | cheap policies, detectability, consensus, transfer, and hypothesis freeze | 0 |
| 3 | 13 shared-route or 17 group-route | reduced by frozen gates | 0 |
| 4 | 0 | 16-30 forward-nested compositions | 0 |
| 5 | 0-6 stochastic refits | 4-6 equivalent confirmation slots | 0 |
| 6 | 0 | submission contrasts | 3-5 |
| **Maximum** | **19 shared-route / 23 group-route** | actual count may be lower | **3-5** |

## Non-goals

- No V5 model training during plan authoring.
- No hidden test-label use.
- No hard-coded January or December correction.
- No calendar-month positive label for a detector.
- No direct SCADA feature at test inference.
- No global hyperparameter sweep unrelated to a verified cohort mechanism.
- No promotion based on all-row MAE alone.
- No interpretation of proxy association as causal proof.
- No fitted public-selection objective when the traceable submission sample is too small.
- No claim that locked nested replay is a blind confirmation of hypotheses discovered from the same historical OOF.
- No team-benchmark blend or diversity claim until its exact artifact and provenance are available.
