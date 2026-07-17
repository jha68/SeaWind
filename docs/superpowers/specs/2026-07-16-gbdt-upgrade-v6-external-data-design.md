# GBDT V6 External Data Design

작성일: 2026-07-16
상태: 검토 반영 완료, 구현 계획 작성 전
상위 문서: `docs/external_data_modeling_plan.md`, `docs/gbdt_weighted_ensemble_upgrade_plan_v6.md`

## 1. Goal

Build a cutoff-safe, provenance-gated external feature pipeline for the existing V3 GBDT families, screen each source atomically, and authorize only evidence-backed direct or regime-aware candidates for nested composition and information-first submission.

Open-Meteo is excluded from every V6 input, config, artifact, model, and submission.

## 2. Why V6 is a new lineage

V5 and V5.1 found large oracle FiCR recovery but no detector or correction branch passed the matched-control and temporal gates. The V6 hypothesis is not that the same policy needs more tuning. It is that independent operational NWP, lagged public observations, MOS context, and terrain interactions provide new observable information that the V5 feature set did not contain.

V6 therefore preserves all actual-based V5 closures and changes only the feature lineage before any family, alpha, or ensemble-weight decision.

## 3. Architecture

Implementation is divided into focused units.

### `external_features_gbdt_v6.py`

Owns KST normalization, one-to-one dynamic joins, static terrain lookups, immutable standalone feature-block definitions, source-specific U/V and unit contracts, feature schema hashes, and Open-Meteo exclusion. Terrain direction source, sector boundaries, radius, interpolation, metric allowlist, and turbine-to-group aggregation are frozen inputs. It does not train models or calculate leaderboard metrics.

### `audit_external_data_v6.py`

Recalculates source cutoff, availability-evidence class, hash, coverage, null and structural product drift, join parity, physical vector consistency, historical station-NWP issue eligibility, and licence/provenance status. Provider-documented publication timestamps and release schedules are distinguished from assumed delays and issue timestamps without publication evidence. GEFS `cutoff - 1h` sensitivity reruns source selection with earlier-issue fallback rather than masking selected objects. It writes bounded aggregate evidence and cannot read target labels except when checking that external files do not contain them.

### `train_gbdt_external_candidates_v6.py`

Loads frozen anchor and candidate catalogs, reuses V3 family/objective/weight contracts, trains Phase 1~3 standalone direct candidates and required matched-row controls, and writes strict-signature OOF, model, report, and submission artifacts. It cannot construct feature blocks or target scopes dynamically from outer results.

### `evaluate_gbdt_external_candidates_v6.py`

Computes target×block component deltas, fixed-weight slot-replacement portfolio deltas, ECMWF matched-training sensitivity, fold/target/hard-cohort guards, residual correlation, FiCR class disagreement, prediction volume, and stage-specific survivor decisions. ECMWF common-validation metrics are descriptive only.

### `detect_external_regimes_v6.py`

Uses only frozen external and V5 inference-safe features. Every external detector is paired with a V5-inference-safe-only detector under identical labels, folds, matching, and operating budget. It cross-fits detector labels, operating points, incremental detectability, temporal transfer, migration, and capped residual policies. Actual values and residuals are training labels only and never inference features.

### `compose_gbdt_external_v6.py`

Loads a pre-hashed composition catalog, selects components and optimizes weights only on earlier inner folds, evaluates on outer folds, and compares candidate and composition anchor on identical keys. F2 components are selected from F1; F3 components are selected from F1+F2. Full-OOF refits are descriptive only.

### `prepare_gbdt_submissions_v6.py`

Applies provenance, availability-evidence, safety-sensitivity, schema, source-coverage, volume, lineage, raw-to-feature spot-reconstruction, and duplicate-question gates. A margin below one hour is not an automatic block when provider-grade availability evidence passes the official cutoff. It writes submission CSVs and registry records but never uploads them.

## 4. Data flow

```text
external raw/source extracts
  -> source cutoff and hash audit
  -> normalized KST feature blocks
  -> immutable block/hash contract
  -> anchor registry and target×block candidate catalog
  -> strict external-control replay
  -> standalone LGB atomic screening and ECMWF matched control
  -> F1-only selection for F2 confirmation/composition
  -> F1+F2 selection for F3 confirmation/composition
  -> optional paired base/external regime detector branch
  -> equivalent confirmation perturbation
  -> information-first submission queue
```

An upstream failure stops downstream publication. No stage silently imputes a failed source or substitutes another dataset.

## 5. Frozen data decisions

- GEFS supports G1/G2/G3 and is split into mean, spread, and cross-source blocks.
- Each GEFS block is exposed alone during Phase 2; spread/mean normalization and cumulative GEFS blocks are Phase 3 combinations.
- KMA uses a safe allowlist and excludes raw Cheoram direction-shift columns.
- ASOS/AWS and station residuals use D-2/D-3 and past-ending windows only.
- Historical station residuals use the NWP run eligible under the historical valid time's own operational cutoff, not merely a run available before the current cutoff. Current-cutoff violations are `BLOCKED_LEAKAGE`; own-cutoff-only violations are `BLOCKED_MOS_CAUSALITY`; unknown analysis/reforecast lineage is `BLOCKED_PROVENANCE`.
- ECMWF is G3-only in V6; deterministic, thermo, and ENFO are standalone Phase 2 blocks and require whole-history plus matched-training evaluation. ECMWF–GEFS and deterministic–ENFO interactions are Phase 3 only.
- Terrain Phase 2 lookup uses incumbent `gfs_local_wd100_sin_dw/cos_dw`, circular interpolation across the 16 fixed sector centers, radii 1/3/5/10 km, and the frozen 56-column cap; GEFS-direction terrain is a conditional Phase 3 combination.
- Promotion units are `target × feature_block`, even when one run trains all targets.
- Open-Meteo is rejected at config parsing even if its columns appear in an input table.
- Metadata timestamps, URLs, paths, hashes, and target-date strings are not model features.
- GEFS uses provider `geavg`/`gespr` aggregate products; individual-member roster gates are outside V6.

## 6. Validation and leakage isolation

Every external dynamic table must have unique normalized `forecast_kst_dtm`. A join must preserve row count and order. The control replay must match the exact target-level LGB atomic anchor OOF metrics at `1e-12` tolerance and raw OOF/submission predictions at `1e-9 kWh` absolute tolerance; it is not compared to the final V3 ensemble for parity. The separate prediction tolerance admits only cross-runtime floating-point noise and does not relax metric, key, schema, objective, or fingerprint parity.

Physical reconciliation uses `1e-6 m/s` absolute tolerance for speed recomputed from identical U/V values, `max(0.05 m/s, 1%)` for provider-rounded speed, and `0.1°` circular direction tolerance above `0.5 m/s`. Standalone schema tests forbid deterministic/thermo/ENFO leakage across ECMWF blocks and mean-feature leakage into GEFS spread; only join keys and frozen availability flags may overlap.

Outer-validation actuals may change diagnostics but must not change survivor lists, target scopes, family-confirmation targets, combination components, detector thresholds, correction caps, component weights, fitted artifact hashes, or predictions for that outer block. F2 uses only F1 decisions and F3 uses only F1+F2 decisions. Tests mutate held-out labels and require every fitted artifact and prediction to remain byte-identical.

Static terrain tests assert that changing actual/SCADA direction has no effect while changing a forecast-direction sector changes only the selected static lookup.

Atomic candidate fits may be produced for all frozen folds in advance, but selection APIs cannot read labels or metrics from the outer block they are selecting for. Full-OOF selection is descriptive and cannot authorize a candidate.

## 7. Missingness and source availability

- Availability evidence enums are `PROVIDER_OBJECT_TIMESTAMP`, `IMMUTABLE_HISTORICAL_LOG`, `PROVIDER_DOCUMENTED_PUBLICATION_TIME`, `PROVIDER_DOCUMENTED_RELEASE_SCHEDULE`, `UNVERIFIED_ASSUMED_DELAY`, and `ISSUE_TIME_WITHOUT_PUBLICATION_EVIDENCE`. The first four require documented versioned evidence and strict-cutoff passage; the last two are `BLOCKED_PROVENANCE`.
- GEFS: all calendar rows finite.
- KMA: source flags preserved; unsafe Cheoram raw-direction columns unavailable.
- Station: missingness and QC preserved, never converted wholesale to zero.
- ECMWF: pre-source history and exactly 48 unavailable rows stay missing; 2025 test is finite. Full-history and source-available-row matched base/candidate pairs are both trained, and availability-flag inclusion is an explicit sensitivity.
- Test coverage outside the frozen historical range is WARN or BLOCK according to the V5 OR-rule.
- GEFS safety sensitivity is `PASS_STABLE` only when earlier-issue fallback has zero unavailable rows, absolute total delta is below `0.0003`, absolute FiCR delta is below `0.0006`, prediction-volume relative delta is at most `0.05`, and feature-missingness absolute delta is at most `0.01`; otherwise a strict-cutoff-eligible source is `WARN_SENSITIVE`.

## 8. Model and selection contracts

The V3 incumbent objective, backbone, alpha, and sample-weight policy remain fixed during atomic screening. `configs/gbdt_v6_anchor_registry.json` separates target-level atomic anchors, target/family anchors, the `gbdt_weighted_ensemble_v3` composition anchor, and the metadata-only team benchmark. LGB is the screening family. CatBoost and XGBoost run only for stage-authorized survivors or at most two predeclared rescue slots.

Candidate selection is recorded per `promotion_key = target + block_id`. It uses official total as primary and FiCR as the first tie-break, subject to V5 robust, target, cohort, migration, volume, and clipping guards. Every record contains component and fixed-slot portfolio deltas. Diversity-only retention requires a predeclared nested blend role and positive outer-fold fixed-slot evidence.

Independent block promotion requires the same promotion key to be selected for both the F2 and F3 outer evaluations. Its evidence contract is `F2 = first held-out directional evidence`, `F3 = primary confirmatory estimate`, and `mean(F2, F3) = descriptive stability only`. A block first selected for F3 is `EXPLORATORY_NEXT_LINEAGE`. A stage-adaptive composition may use F2+F3 as prequential selection-policy evidence, but that policy evidence does not independently confirm a newly selected block.

Source families are frozen as GEFS, KMA, station, terrain, and ECMWF. Per target and source family, at most one `SURVIVE_DIRECT` and one `DIVERSITY_ONLY` block may continue. Ties are resolved before F3 evaluation with the frozen primary metric, FiCR, then simpler-block order.

Family confirmation is stage-specific: F2 targets come from F1 and F3 targets come from F1+F2. When the F2/F3 union exceeds the frozen budget, priority is both-stage selection, more selected targets, predeclared source priority, then the simpler block. A result-dependent qualitative rescue rule is forbidden.

## 9. Artifacts and dashboard

`configs/gbdt_v6_artifact_manifest.json` is the canonical path and role registry. Config catalogs are frozen inputs; report decision files are evaluated outputs and never reuse a catalog filename with a different meaning. Every artifact records input SHA256, feature block hash, candidate/composition catalog hash, OOF key fingerprint, code hashes, git commit, and software versions. Dashboard data is aggregate-only and does not publish row-level actuals, predictions, or residuals.

Canonical decision outputs are `reports/gbdt_v6_candidate_decisions.json` and `reports/gbdt_v6_composition_decisions.json`. Stage-resolved inputs are `configs/gbdt_v6_stage_f2_catalog.json` and `configs/gbdt_v6_stage_f3_catalog.json`. Safety sensitivity, standalone block isolation, and ECMWF matched-training results are written to `reports/analysis_runs/gbdt_v6_external_safety_sensitivity.csv`, `reports/analysis_runs/gbdt_v6_external_block_schema_audit.csv`, and `reports/analysis_runs/gbdt_v6_external_ecmwf_training_sensitivity.csv`.

`WARN_SENSITIVE` candidates are excluded from the primary/final queue. At most one may enter a later aggressive information-only queue after PASS_STABLE submissions, and public performance cannot retroactively change its safety or provenance status.

One V6 dashboard view shows compliance state, source coverage, component and fixed-slot atomic metrics, ECMWF matched-training sensitivity, stage selections, conditional diversity, paired base/external regime detectability, nested composition, confirmation, and submission questions.

## 10. Test strategy

- Unit tests for KST normalization, duplicate rejection, row-preserving join, standalone feature allowlists, target isolation, and Open-Meteo exclusion
- Source cutoff, availability-evidence class, GEFS earlier-issue reselection, static hash, and structural product drift reconciliation tests
- Source-specific U/V sign, speed parity, direction round-trip, circular boundary, calm-wind, unit, and level tests
- KMA unsafe-column and ECMWF missingness contract tests
- Control OOF key/metric parity test
- Historical station-NWP operational-issue and cutoff tests
- Atomic candidate signature, anchor-registry, target×block decision, fixed-slot replacement, and catalog-lock tests
- ECMWF full-history/matched-training and availability-flag sensitivity tests
- Held-out label mutation isolation tests covering survivor list, target scope, family target, component set, fitted hashes, and predictions
- Paired base-only/external detector reconciliation and incremental metric tests
- Paired detector uncertainty uses 1,000 fixed-seed (`20260716`) paired day-block bootstrap replicates and a percentile 95% interval; the primary incremental lower bound must exceed zero
- FiCR migration reconciliation and clipping tests
- Forward-nested candidate/anchor key parity tests
- Independent-block F3-primary and stage-adaptive prequential-policy reconciliation tests
- Source-family survivor-cap and deterministic tie-break tests
- GEFS safety-state threshold boundary tests
- Raw-to-feature spot-reconstruction tests before submission eligibility
- Submission schema, capacity bound, source provenance, lineage, and duplicate-question tests
- Dashboard bounded-payload and artifact-link tests

## 11. Non-goals

- No Open-Meteo use
- No new time-series neural model
- No global alpha sweep
- No G2 LGB family removal
- No public-score-fitted selection
- No actual or SCADA feature at inference
- No external data download or model training during plan authoring

## 12. Acceptance

The revised design is accepted when the two planning documents and canonical artifact manifest contract consistently capture the V6 scope, nested selection topology, phase budgets, data exclusions, anchors, promotion units, matched controls, gates, and information-first submission strategy. The user approved applying the review findings on 2026-07-16. Only after the three documents pass contradiction and naming review is the task-level implementation plan written and execution begun.
