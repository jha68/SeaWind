# GBDT V6 External Data Design

작성일: 2026-07-16
상태: 사용자 범위 승인, 구현 전 검토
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

Owns KST normalization, one-to-one dynamic joins, static terrain lookups, immutable feature-block definitions, feature schema hashes, and Open-Meteo exclusion. It does not train models or calculate leaderboard metrics.

### `audit_external_data_v6.py`

Recalculates source cutoff, hash, coverage, null drift, join parity, and licence/provenance status. It writes bounded aggregate evidence and cannot read target labels except when checking that external files do not contain them.

### `train_gbdt_external_candidates_v6.py`

Loads a frozen candidate catalog, reuses V3 family/objective/weight contracts, trains the Phase 1~3 direct candidates, and writes strict-signature OOF, model, report, and submission artifacts. It cannot construct feature blocks dynamically from results.

### `evaluate_gbdt_external_candidates_v6.py`

Computes paired official metrics, common-window ECMWF metrics, fold/target/hard-cohort guards, residual correlation, FiCR class disagreement, prediction volume, and survivor decisions.

### `detect_external_regimes_v6.py`

Uses only frozen external and V5 inference-safe features. It cross-fits detector labels, operating points, matched controls, temporal transfer, migration, and capped residual policies. Actual values and residuals are training labels only and never inference features.

### `compose_gbdt_external_v6.py`

Loads a pre-hashed composition catalog, optimizes only on inner folds, evaluates on outer folds, and compares candidate and anchor on identical keys. Full-OOF refits are descriptive only.

### `prepare_gbdt_submissions_v6.py`

Applies provenance, schema, source-coverage, volume, lineage, and duplicate-question gates. It writes submission CSVs and registry records but never uploads them.

## 4. Data flow

```text
external raw/source extracts
  -> source cutoff and hash audit
  -> normalized KST feature blocks
  -> immutable block/hash contract
  -> strict external-control replay
  -> LGB atomic screening
  -> survivor-only family and combination confirmation
  -> optional external-regime detector/residual branch
  -> frozen forward-nested composition
  -> equivalent confirmation perturbation
  -> information-first submission queue
```

An upstream failure stops downstream publication. No stage silently imputes a failed source or substitutes another dataset.

## 5. Frozen data decisions

- GEFS supports G1/G2/G3 and is split into mean, spread, and cross-source blocks.
- KMA uses a safe allowlist and excludes raw Cheoram direction-shift columns.
- ASOS/AWS and station residuals use D-2/D-3 and past-ending windows only.
- ECMWF is G3-only in V6 and requires whole-window plus common-window evaluation.
- Terrain sector lookup uses forecast direction only.
- Open-Meteo is rejected at config parsing even if its columns appear in an input table.
- Metadata timestamps, URLs, paths, hashes, and target-date strings are not model features.

## 6. Validation and leakage isolation

Every external dynamic table must have unique normalized `forecast_kst_dtm`. A join must preserve row count and order. The control replay must match the incumbent OOF metrics at `1e-12` tolerance.

Outer-validation actuals may change diagnostics but must not change outer-training feature selection, detector thresholds, correction caps, component weights, or outer predictions. Tests mutate held-out labels and require fitted artifacts and predictions to remain byte-identical.

Static terrain tests assert that changing actual/SCADA direction has no effect while changing a forecast-direction sector changes only the selected static lookup.

## 7. Missingness and source availability

- GEFS: all calendar rows finite.
- KMA: source flags preserved; unsafe Cheoram raw-direction columns unavailable.
- Station: missingness and QC preserved, never converted wholesale to zero.
- ECMWF: pre-source history and exactly 48 unavailable rows stay missing; 2025 test is finite.
- Test coverage outside the frozen historical range is WARN or BLOCK according to the V5 OR-rule.

## 8. Model and selection contracts

The V3 incumbent objective, backbone, alpha, and sample-weight policy remain fixed during atomic screening. LGB is the screening family. CatBoost and XGBoost run only for blocks that survive.

Candidate selection uses official total as primary and FiCR as the first tie-break, subject to V5 robust, target, cohort, migration, volume, and clipping guards. Diversity-only retention requires a predeclared nested blend role and positive outer-fold blend evidence.

## 9. Artifacts and dashboard

Every artifact records input SHA256, feature block hash, candidate catalog hash, OOF key fingerprint, code hashes, git commit, and software versions. Dashboard data is aggregate-only and does not publish row-level actuals, predictions, or residuals.

One V6 dashboard view shows compliance state, source coverage, atomic metrics, ECMWF common-window deltas, conditional diversity, regime detectability, nested composition, confirmation, and submission questions.

## 10. Test strategy

- Unit tests for KST normalization, duplicate rejection, row-preserving join, feature allowlists, and Open-Meteo exclusion
- Source cutoff and static hash reconciliation tests
- KMA unsafe-column and ECMWF missingness contract tests
- Control OOF key/metric parity test
- Atomic candidate signature and catalog-lock tests
- Held-out label mutation isolation tests
- FiCR migration reconciliation and clipping tests
- Forward-nested candidate/anchor key parity tests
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

The design is accepted when the user confirms the two planning documents correctly capture the V6 scope, phase budgets, data exclusions, gates, and information-first submission strategy. Only after that review is the task-level implementation plan written and execution may begin.
