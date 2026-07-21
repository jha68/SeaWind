# V8 Task 5 Implementation Report

## Status

`DONE_CLOSED_INSUFFICIENT_CONFIRMATORY_EVIDENCE`

The frozen four-family F2-D1 detector comparison completed, but the F2
selection-valid population contained only 26 positive rows. The committed
minimum is 50 rows and 10 distinct days. The 13-day condition passed, but the
row floor did not. The implementation therefore short-circuited before reading
any F3 matched-label outcome, and no detector was selected. No F3 refit,
prediction, metric, availability ablation, Phase 3 policy, FINAL artifact, test
prediction, or submission artifact was created.

## Pre-outcome catalog freeze

Before reading detector outcome metrics, the detector catalog, strict loader,
feature-lineage helpers, and tests were committed as:

```text
1bcddba feat: freeze V8 detector catalog
catalog SHA: af0c311dd6156eb84bd784c7b5234c74fb6ecd5d5577c3c4997290ca4163c113
```

The catalog contains only:

- `factorized_logistic`
- `factorized_shallow_lgb`
- `joint_logistic`
- `joint_shallow_lgb`

`predicted_hard_control` is frozen as
`NOT_OPENED_UNFROZEN_CONSTRUCTION`.

## TDD evidence

Catalog RED:

```text
ModuleNotFoundError: No module named 'train_gbdt_v8_detectors'
```

Catalog GREEN before its commit:

```text
15 passed
```

Subsequent RED cycles covered missing detector fitting, operating-point,
label-integrity, input-fingerprint, evidence-floor, exact-key assembly, and
calibration interfaces. Final focused Task 5 GREEN:

```text
40 passed, 1 non-blocking sklearn/scipy OptimizeWarning
```

Combined V8 Task 1-5 focused GREEN:

```text
138 passed, 1 non-blocking sklearn/scipy OptimizeWarning
```

`python -m py_compile train_gbdt_v8_detectors.py` also passed.

## Real run and budget

```text
detector artifact runs: 4 / 4
classifier/calibrator fits: 12
F2 detector train rows: 2,904
F2 detector valid rows: 1,464
F3 detector fits: 0
F3 detector row scores: 0
availability ablation fits: 0
```

All 1,464 F2-D1 inference rows were ranked. Non-official or non-hard rows were
kept in the inference population as negative rows with zero gain mass.

## Frozen evidence-floor decision

| Interval | Rows | Positive rows | Positive days | Floor |
|---|---:|---:|---:|---|
| F2-D1 valid | 1,464 | 26 | 13 | **FAIL** (`26 < 50`) |
| F3 confirmation | — | — | — | `NOT_READ_F2_EVIDENCE_FLOOR_FAILED` |

F3 matched-label outcomes were not loaded or counted. An injected loader guard
test raises immediately if the F2-fail branch attempts to access them; the test
passes. Detector selection depends only on the F2-D1 evidence floor and F2
descriptive metrics.

Final machine decision:

```text
status: INSUFFICIENT_CONFIRMATORY_EVIDENCE
selected_detector: null
phase3_opened: false
f3_prediction_state: NOT_RUN_INSUFFICIENT_CONFIRMATORY_EVIDENCE
```

## F2-D1 descriptive detector results

These results are informative but non-promotable because the frozen evidence
floor failed.

| Detector | ROC-AUC | PR lift | Top-10% precision lift | Top-10% gain-mass capture | Technical gate | Eligible |
|---|---:|---:|---:|---:|---|---|
| factorized logistic | 0.5274 | 1.4226 | 1.9152 | 0.1706 | FAIL | no |
| factorized shallow LGB | **0.8513** | **5.9413** | **5.3626** | **0.6683** | PASS | no |
| joint logistic | 0.6470 | 2.3938 | 2.6813 | 0.3350 | PASS | no |
| joint shallow LGB | **0.8555** | 4.7555 | 3.8305 | 0.5746 | PASS | no |

The strongest operational signal was the factorized shallow LightGBM: its top
10% gate captured 66.83% of positive incremental FiCR gain mass. The joint
shallow LightGBM had the highest ROC-AUC at 0.8555. This suggests external-help
conditions may be detectable, but 26 validation positives are too few to
authorize a frozen deployment detector under the precommitted contract.

## Integrity and reproducibility

- Deployment target is exactly
  `incremental_external_help_vs_base_only_ficr_any`.
- Every label has `help_label_source=matched_external_residual`.
- Direct discovery labels are rejected.
- Native gate schema is the exact 54-column external-free allowlist.
- External-aware schema is the exact 73-column ECMWF DET physical and
  forward-prediction allowlist.
- Actual, residual truth, error/FiCR class, SCADA, raw issue/availability time,
  collection timestamp, absolute calendar lead, stopped-v2, and Open-Meteo
  lineage are forbidden.
- The closed F2 path reads `train_labels.csv` with
  `usecols=["kst_dtm"]` only and replaces all target columns with dummy NaN
  values before weather-feature construction. The feature builder therefore
  cannot access F3 generation outcomes.
- Anchor/family prediction-context CSVs are read without `actual`; only keys
  and forward predictions enter the F2 inference frame.
- Base-only and external residual Parquets use a pushed-down
  `stage == F2` filter and an exact seven-column F2 projection. F3 residual
  rows and actuals are never loaded on the closed path.
- Ordered key, schema, dtype, and consumed feature-value fingerprints are
  stored in the decision artifact.
- A full second real run reproduced all six persisted artifact hashes exactly.

## Canonical artifacts

| Artifact | SHA-256 |
|---|---|
| `configs/gbdt_v8_detector_catalog.json` | `f4b368bc9d161463fcba48208d356a0fb5c7adc3156b8cf29152d4b463687024` |
| `reports/analysis_runs/gbdt_v8_detector_operating_points.csv` | `4cada173e4160fe30d79ce484ec2f7310269df2b35f4b38f0045ddad84018458` |
| `reports/analysis_runs/gbdt_v8_detector_row_scores.parquet` | `ead0daef87306a9588e65552eb58225e4196b80d827ea24a25eb59033b9cbd72` |
| `reports/analysis_runs/gbdt_v8_detector_calibration.csv` | `c5a61f1d49c1ee7bca5751783da4ed2a5d6e8688632fe93b9559f07f0305b7bf` |
| `reports/analysis_runs/gbdt_v8_common_condition_slices.csv` | `baeb8fe052a128023c9206fb10e55e274a2fb0ba6ffb0df393b6f1e313a5efd8` |
| `reports/analysis_runs/gbdt_v8_availability_ablation.csv` | `7f0ebf77692deea2d3c49c878c3ab2d2eefcaaefac225ebc53ea43ddec061508` |
| `reports/analysis_runs/gbdt_v8_detector_decision.json` | `3147473cd150ef597523d5b2e3d263b4c7683636071e76fdeac2e034bf950f20` |

The common-condition and availability files contain explicit `NOT_RUN` rows,
not fabricated evidence. No `_submit.csv` or sample-submission-shaped file was
created.

---

# V9 Task 5 — Cumulative source selection

This section supersedes the stale V8 material above for the current task.

## Implemented

- Added canonical-key/actual-parity pooled official deltas that concatenate row
  partitions and recompute the nonlinear FiCR metric instead of averaging fold
  deltas.
- Added actual-weighted FiCR class migration with a settlement numerator that
  reconciles to the pooled FiCR delta.
- Added frozen forward selection: F2 reads F1 only; F3 admits exactly the one
  F2-authorized lineage and reads pooled F1+F2 only. Ranking is total score,
  FiCR, worst target, lower feature count, then catalog order.
- Added fail-closed partition loading that checks `StageAccess` before invoking
  Parquet I/O.
- Added the standalone F2/F3 gate with the frozen total-or-FiCR materiality
  condition and mandatory fold, target, FiCR, and volume guards.
- Extended direct training from C0/C1 to C2-C5 while retaining the independently
  validated C0/C1 training-surface authorization. C1 fit-row eligibility is
  applied to source candidates only when the frozen surface decision selects C1.
- Added pooled descriptive outputs for FiCR migration, error direction × CF
  bucket, frozen hard cohorts, upper-tail frequency, volume, and external
  availability by target × fold × month.

## TDD evidence

Initial RED checkpoints failed on missing `pooled_official_delta`,
`ficr_migration`, forward-selection/gate functions, `train_v9_stage`, and
`standalone_diagnostics`. The completed focused suites passed:

```text
tests/test_train_gbdt_v9.py: 23 passed in 59.02s
tests/test_evaluate_gbdt_v9.py: 35 passed in 3.33s
```

Inherited Task 1-5 verification:

```text
163 passed in 87.45s
```

No real forecast fitting, MOS fitting, final refit, or submission output was
performed in Task 5.

## V9 Task 5 review-integrity correction

Independent review found that row partitions and caller-provided feature counts
were not sufficiently fail-closed, and that descriptive diagnostics were not
yet reachable from signed production artifacts. Strict RED tests reproduced
six integrity failures. The correction now:

- enforces exact target-aware fold IDs for every F1/F2/F3 partition before any
  metric calculation;
- requires all three targets and nonempty official rows in every required stage;
- rejects zero/nonfinite anchor official volume and every nonfinite metric;
- requires the exact C2-C5 F1 discovery catalog and derives the tie-break count
  from the self-validated final candidate schema;
- restricts F3 selection to exactly one F2-authorized candidate and pooled
  F1+F2 evidence;
- persists signed-artifact diagnostics atomically with content hashes for
  standalone rows/metrics, FiCR migration, error-direction × CF, hard cohorts,
  finite external-block availability, and gain/split importance by frozen block;
- binds diagnostics to prediction and model signatures plus hashes of the
  consumed external bundle values, and rejects persisted-output tampering.

Review-fix GREEN evidence:

```text
train + evaluate focused: 66 passed in 66.45s
Task 1-5 inherited:       171 passed in 92.98s
```

## V9 Task 5 final F3 evidence-chain binding

The final review loop binds every F3 decision and diagnostic artifact to the
actual frozen F2 selection rather than accepting a caller-supplied candidate.
The implementation now:

- requires the prior `Selection(stage="F2")` before F3 selection and admits
  only its exact candidate/run lineage;
- persists canonical hashes of the F1 discovery rows, pooled F1/F2 rows, and
  prior F2 selection;
- validates the exact C2-C5 F2 ranking, one-lineage F3 ranking, complete
  evidence-key sets, SHA-256 syntax, StageAccess, and current frozen final
  feature schema on write and load;
- exposes self-hashed `forward-selection` and `diagnostics` CLI actions that
  fail closed on missing inputs and refuse artifact overwrite;
- requires diagnostics to consume the frozen selected lineage's exact F2/F3
  signed artifacts through the Task 4 strict reader before producing finite,
  nonempty availability and importance outputs.

Final RED evidence included a rehashed forward-selection artifact whose F1/F2
evidence lists were removed. It was initially accepted:

```text
1 failed: DID NOT RAISE ValueError
```

After enforcing exact evidence sets, the regression and round-trip tests
passed:

```text
2 passed in 7.39s
```

Independent six-case review suite:

```text
6 passed, 43 deselected in 16.97s
```

Fresh final verification:

```text
train + evaluate focused: 73 passed in 80.79s
Task 1-5 inherited:       178 passed in 108.23s
py_compile:               PASS
git diff --check:         PASS
```

No real forecast fitting, final refit, test prediction, or submission artifact
was performed in this review-fix loop.

## V9 Task 5 final signed-evidence recomputation

The persistence boundary no longer trusts serialized `Selection`, ranking, or
caller-authored hash strings. The writer, loader, diagnostics path, and public
CLI now reconstruct forward evidence from the Task 4 strict signed-artifact
reader:

- exact C2-C5 F1 candidate partitions against the matched frozen surface
  control;
- exact pooled F1+F2 partitions for only the F1-selected lineage;
- current contract, catalog, final schema, code/software, fold, training-row,
  validation-key, and artifact-content evidence;
- signed artifact identities, prediction content hashes, validation-key
  fingerprints, and canonical row-value fingerprints.

F2 and F3 selections plus `StageAccess` are recomputed at write and load. The
supplied and persisted values must equal that recomputation exactly. The CLI no
longer accepts a serialized ranking input; it requires the artifact root and
frozen surface decision.

Standalone diagnostics loading now requires the exact v1 manifest field/type
contract, exact seven declared CSV filenames, exact per-file schemas and
content evidence, no missing/extra files, and finite values in every expected
numeric column.

Critical RED evidence:

```text
forged C5 writer: TypeError / strict evidence path absent
arbitrary rehashed one-file manifest: DID NOT RAISE
2 failed in 5.24s
```

Critical GREEN evidence:

```text
writer + loader + diagnostics forged-lineage blockers,
plus arbitrary one-file manifest blocker: 4 passed in 17.55s
```

Fresh final verification:

```text
evaluate module:          54 passed in 43.15s
train + evaluate focused: 77 passed in 100.74s
Task 1-5 inherited:       182 passed in 128.06s
py_compile:               PASS
git diff --check:         PASS
```

No Task 6 work, real forecast fitting, final refit, test prediction, or
submission artifact was produced.
