# Task 4 implementation report

## Status

DONE

## Implemented

- Added the C0/C1-only direct-forecast trainer with frozen V3 LightGBM settings, explicit F1/F2/F3 access, outer-training-only weight fitting, C1 official-row fit filtering, complete validation coverage, and no pre-promotion final refit.
- Added fail-closed validation of the `FINAL_CANDIDATE_SCHEMA` PASS gate, its canonical hash, the immutable source-manifest reference, exact selected-column order/dtypes/lineage, and bundle audit hashes before any fit.
- Added atomic fold artifacts at `gbdt_v9_<run_id>/<fold_id>/<target>/` with the required prediction, metrics, feature schema, model, and strict self-hashed signature files.
- Added replay compatibility/exact-parity diagnostics and pooled-canonical-row F1 surface selection. Replay failure emits `CLOSED_NATIVE_REPLAY_FAILED`; a failed C1 surface gate emits `RETAIN_C0_TRAINING_SURFACE`.
- Added a signed selected-surface control entry point and explicit CLI surfaces without C2+ access.

## TDD evidence

### RED

Command:

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v9.py tests/test_evaluate_gbdt_v9.py -q
```

Expected failure before implementation: pytest exited 2 during collection with `ModuleNotFoundError: No module named 'train_gbdt_v9'` and `ModuleNotFoundError: No module named 'evaluate_gbdt_v9'`.

Additional RED cycles caught and then closed: candidate-audit fixture mismatch, missing fold-schema fields in the artifact signature, accidental C2 acceptance at the Task 4 spec boundary, and missing evaluator capacity-clip rejection.

### GREEN

Focused command above: `21 passed in 15.77s`.

Relevant inherited command:

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v9.py tests/test_evaluate_gbdt_v9.py tests/test_train_gbdt_weight_sweep_v3.py tests/test_replay_gbdt_lgb_masking_v7.py tests/test_train_gbdt_source_experts_v7.py -q
```

Result: exit 0, 96 tests passed.

Additional verification: `py_compile` passed for both modules and tests; staged diff whitespace check passed; only the four Task 4 files were committed.

## Files

- `train_gbdt_v9.py`
- `evaluate_gbdt_v9.py`
- `tests/test_train_gbdt_v9.py`
- `tests/test_evaluate_gbdt_v9.py`

## Commit

- `065539e feat: train and select V9 LGB surface`

## Self-review and risks

- No real LightGBM fit or external C2+ metric was run, as required; all trainer tests use injected lightweight models while retaining real schema, weighting, metric, serialization, and signature gates.
- The production CLI has not been used to materialize the expensive C0/C1 artifact tree yet. Task 10 remains responsible for real chronological execution.
- No final refit, submission, model artifact, row-level parquet, or unrelated untracked report artifact was added to Git.

## Review hardening follow-up

Implemented all six Important review findings without running Task 5 or real training:

- Resolve `(fold_id, target)` from `rolling_fold_definitions()` and compare the full `FoldDefinition` before masks or fitting; all fold evidence now comes from that resolved definition.
- Bind prediction parquet, metrics JSON, feature-schema CSV, and every model file by exact relative path, SHA-256, and byte size. The reader verifies the signature self-hash, exact file/directory set, frozen config and fold identities, model spec/seed/objective/clip, validation-key fingerprint, parquet rows/schema, metrics, and full feature schema before returning predictions.
- Require exact replay fold schema/fingerprint, the complete three-target native feature hash map, frozen candidate/spec parity, current anchor/replay identities, integer seed evidence, and signed replay results. Artifact-derived replay config is reconciled from the validated signatures.
- Require the exact self-hashed F1 surface decision, current contract and thresholds, internally recomputed deltas/gates, consistent selected status/run, and signed passing replay evidence before any F2/F3 training. The CLI now requires `--surface-control-from`; decision writes refuse overwrites, preserving terminal closure.
- Propagate the requested V9 seed through a local LightGBM constructor and verify it from the fitted model before recording it in the signature, without changing V3 behavior.
- Compute Section 5.3 volume on exact shared official rows only and reject empty or non-finite official cohorts/metrics.

### Follow-up TDD evidence

Initial adversarial RED command:

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v9.py tests/test_evaluate_gbdt_v9.py -q
```

Result before fixes: `18 failed, 20 passed in 28.95s`.

A second focused RED isolated inconsistent signed surface evidence: `1 failed, 5 passed`; the authorization loader accepted a signed delta that contradicted its pooled metrics. After recomputing deltas and every surface/replay gate against frozen thresholds, that case passed.

Final focused GREEN: `40 passed in 52.07s`.

Final inherited regression command:

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v9.py tests/test_evaluate_gbdt_v9.py tests/test_train_gbdt_weight_sweep_v3.py tests/test_replay_gbdt_lgb_masking_v7.py tests/test_train_gbdt_source_experts_v7.py -q
```

Result: `117 passed in 66.73s`.

Final verification: `py_compile` passed for both V9 modules and tests, and `git diff --check` passed. No real LightGBM training, later candidate, final refit, or unrelated artifact mutation was performed.

## Second review hardening follow-up

- Moved non-F1 authorization enforcement to the public `train_v9_fold` boundary and threaded the decision through candidate, selected-surface, and CLI calls. Direct F2/F3 calls cannot reach schema checks, masks, or fitting without validation.
- Bound selectable decisions to exact current F1 C0/C1 artifact signatures and prediction-content identities plus the fixed incumbent/C0 replay input identities. Authorization rebuilds those references from current files, configs, labels, code, and runtime before accepting a decision; synthetic self-consistent maps without those references fail closed.
- Fixed manifest exclusion to omit only the root-relative `artifact_signature.json`, so a nested file with that basename is an unexpected signed artifact.
- Recompute exact current code hashes, nonempty exact software versions, and the training-row fingerprint from current frozen labels/fold/surface. Task 4 artifacts also require the frozen objective, verified seed 42, capacity clip, feature hashes, config references, and exact validation keys.
- Reject symbolic-link components at artifact destination/source boundaries and symbolic links created during staging.

### Second follow-up TDD evidence

Initial focused RED: `3 failed, 39 passed in 53.06s`. The evidence mutation loop was then split into independent cases as requested.

Independent RED: `7 failed in 16.35s`, covering direct F2 fold training, arbitrary rehashed code hashes, empty software versions, forged training-row fingerprint, nested signature basename, symlinked artifact target, and synthetic authorization without F1 references.

Targeted GREEN: `7 passed in 12.98s`.

Final focused GREEN: `47 passed in 60.23s`.

Final inherited GREEN: `124 passed in 74.82s` using the Task 4 plus inherited V3/V7 command above.

Fresh `py_compile` and `git diff --check` passed. No Task 5 candidate, real training, final refit, or unrelated report artifact was touched.
