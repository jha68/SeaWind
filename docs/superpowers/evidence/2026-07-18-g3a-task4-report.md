# G3 Version A Task 4 report

## Implementation

- Added `evaluate_g3_external_version_a.py` with exact OOF-key validation,
  canonical/trainer artifact column support, pooled-row official metric
  recomputation, clipping checks, FiCR reconciliation, residual correlation,
  and prediction-volume diagnostics.
- Added frozen hard-cohort evaluation for G3 `2023-11` (F1 descriptive),
  confirmatory `2024-01`/F2 and `2024-12`/F3, evaluation-row anchor high
  output, and GFS-LDAPS native-gap q90 fit only on permitted history.
- Added leakage-safe ECMWF forward selection for F2, F3, and FINAL, with the
  frozen score/FiCR/feature-count/catalog-order tie-breaks.
- Added the atomic component gate, actual-anchor/native-replay comparisons,
  canonical native-gap attachment, artifact/config loading, and the atomic CLI.
- The CLI writes only the required atomic metrics and forward-selection CSVs;
  it does not create a family-transfer catalog.

## TDD evidence

The implementation followed red-green cycles. In particular, the F1 discovery
regression first failed because a poisoned `2023-11` row triggered
`FAIL_HARD_COHORT`; after the fix it remains reported as
`hard_g3_2023_11_delta` but is excluded from the confirmatory gate. A separate
red case established that high-output rows must be restricted to evaluation
folds.

## Real A1 evaluation

Replay state was `EXACT_REPLAY`, and all six candidates had complete
confirmatory hard-cohort evidence.

| Candidate block | Component gate | Pooled score delta | FiCR delta | F2 delta | F3 delta | Worst confirmatory hard delta |
|---|---|---:|---:|---:|---:|---:|
| GEFS mean | `FAIL_POOLED_SCORE` | -0.000090 | +0.000002 | +0.000932 | -0.001177 | -0.015813 |
| GEFS spread | `FAIL_POOLED_SCORE` | +0.000022 | +0.000744 | +0.001770 | -0.001819 | -0.007682 |
| KMA-safe | `FAIL_CONFIRMATORY_DIRECTION` | +0.001420 | +0.003003 | -0.003430 | +0.006468 | -0.009381 |
| ECMWF det | `FAIL_HARD_COHORT` | +0.005532 | +0.008356 | +0.001069 | +0.010162 | -0.008618 |
| ECMWF ENFO | `PASS` | +0.012269 | +0.022566 | +0.007286 | +0.017395 | +0.001714 |
| ECMWF thermo | `FAIL_CONFIRMATORY_DIRECTION` | +0.002153 | +0.003849 | -0.000260 | +0.004643 | -0.003167 |

Forward selections were ECMWF det for F2 (F1 history), ECMWF ENFO for F3
(pooled F1+F2 history), and ECMWF ENFO for FINAL (full OOF history). This is
expected forward behavior: the F2 choice does not use its later confirmatory
failure, while the overall ECMWF branch is open because ENFO passes the frozen
atomic gate.

Generated evidence:

- `reports/analysis_runs/gbdt_g3_version_a_atomic_metrics.csv`
- `reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv`

## Verification

The focused evaluator suite plus V6 and metric regressions passed: 33 tests.
The real atomic CLI completed successfully and regenerated both required CSVs.

## Concerns

- ECMWF ENFO is the only atomic survivor; downstream package work should not
  treat the other five candidates as component-gate survivors.
- The generated CSVs and concurrently produced training artifacts remain
  uncommitted so this task's commit contains only its exclusive implementation,
  tests, and this report.
