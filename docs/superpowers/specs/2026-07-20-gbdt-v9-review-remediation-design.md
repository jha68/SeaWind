# GBDT V9 Review Remediation Design

## Goal

Correct the V9 terminal lineage and budget reporting without training, refitting,
or submitting another model.

## Terminal lineage

After the native replay and source-fusion gates pass, closeout first loads the
canonical signed Task 7 portfolio evidence. When Task 7 is available, its
selected policy and recomputed `standalone_gate` are authoritative for the F3
gate. The parent C5 standalone diagnostic remains a fallback only when signed
Task 7 evidence is genuinely unavailable.

For the executed lifecycle, Task 7 selects C6, C6 passes its standalone gate,
and the portfolio fails only the frozen hard-cohort gate. Closeout therefore
binds the C6 portfolio summary, records confirmation as
`NOT_RUN_UPSTREAM_CLOSED`, and resolves `CLOSED_NO_ENSEMBLE_GAIN`. Final refit
and submission remain forbidden.

## Execution budget evidence

Add `reports/analysis_runs/gbdt_v9_execution_audit.json` as a self-hashed,
canonical input. It records only proved lower bounds:

- Retained reproducibility: 36 generation outer fits and 12 MOS fits.
- Discarded completed attempts: at least 114 generation outer fits and at
  least 24 MOS fits.
- Actual execution: at least 150 generation outer fits and at least 36 MOS
  fits.
- Partial attempts are explicitly excluded.

The V2 budget reconciliation binds the audit path, bytes, and SHA-256. It keeps
retained artifact/signature counters under `retained_reproducibility` and
exposes the separate `actual_execution_lower_bounds`. Because both proved
lower bounds exceed the frozen 72/12 caps, its overall status is
`FAIL_EXECUTION_BUDGET_OVERRUN`. Counts are never presented as exact.

## Validation and presentation

Closeout-manifest validation requires the signed audit and V2 reconciliation,
recomputes retained-plus-discarded lower bounds, confirms partial attempts are
excluded, and accepts the failure status as evidence rather than as a new
terminal-state gate. Dashboard loading performs the same structural and hash
checks and displays retained reproducibility separately from actual execution
lower bounds.

The canonical closeout Markdown, README, dashboard, results manifest, and local
Task 10 report use `CLOSED_NO_ENSEMBLE_GAIN`, state the budget overrun, and keep
the lower-bound language. No model or Parquet artifact is modified.

## Testing

Use two strict RED/GREEN cycles:

1. A Task7-first closeout-loader regression proves a passing selected C6
   standalone plus hard-cohort portfolio failure outranks the failing C5
   fallback diagnostic.
2. Budget writer, closeout-manifest, and dashboard regressions reject PASS-only
   retained counts and require the signed 150/36 lower-bound overrun evidence.

Then run focused closeout/dashboard tests, regenerate canonical reports, run
the clean-state full V9 suite, and amend the existing Task 10 commit.
