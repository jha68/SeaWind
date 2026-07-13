# V2/V3 Repository Cleanup Design

## Context

Coolify fetched commit `382ce182bd78309b46a1cfa7b65400fd5d3bfb2f` correctly, but the shallow checkout failed before the Docker build with `No space left on device`. The current tracked tree is about 1,379 MiB. Tracked `open/*_models/` directories account for about 1,270 MiB, while the dashboard runtime uses the JSON and CSV extracts under `reports/` rather than the trained model files.

The repository also contains standalone V1 training scripts, reports, analysis runs, and submissions that are not required by the V2/V3 pipeline. These entries make the dashboard selector and current source tree harder to understand.

## Goals

- Make a fresh shallow checkout small enough for Coolify deployment.
- Keep all V2/V3 source code, tests, plans, run reports, analysis reports, and submissions needed for the current upgrade path.
- Keep shared modules directly imported by the V2/V3 pipeline.
- Keep general dashboard, deployment, and Colab execution infrastructure.
- Show only V2/V3 prediction and analysis runs in the dashboard selector.
- Preserve local trained model directories while removing them from the current Git tree.

## Non-goals

- Rewrite Git history or force-push `main`.
- Delete local trained model directories.
- Reproduce or improve model metrics.
- Move artifacts to Git LFS or another artifact store in this cleanup.
- Change dashboard visual design or metric definitions.

## Selected Approach

Use dependency-closure cleanup on the current `main` tree.

1. Retain V2/V3 entry points and every repository-local Python module they directly or transitively import.
2. Retain general runtime and training infrastructure: `serve_dashboard.py`, `report_results.py`, `accelerator_config.py`, `scripts/colab_train.py`, `scripts/run_training.py`, and their operational documentation.
3. Remove standalone pre-V2 training and analysis programs that are outside the retained dependency closure.
4. Retain run and analysis JSON whose `run_id` contains `_v2` or `_v3`, plus their referenced report and aggregate files.
5. Remove legacy prediction/analysis run JSON and their report CSV/Markdown artifacts.
6. Keep `open/sample_submission.csv`, `open/info.xlsx`, and V2/V3 submission CSVs. Remove pre-V2 submission CSVs from the current tree.
7. Remove every `open/*_models/` path from Git tracking and add an ignore rule so future training does not recommit model binaries, OOF rows, raw predictions, or feature schemas. The files remain in the local workspace.
8. Rebuild `reports/results_manifest.json` and `reports/dashboard.html` from the retained run JSON files.

## Retained Source Boundary

The V2/V3 dependency closure currently includes:

- `accelerator_config.py`
- `analyze_gbdt_clipping_policy_v2.py`
- `analyze_gbdt_feature_builder_v2.py`
- `analyze_scada_probability_gate_v2.py`
- `analyze_scada_regimes.py`
- `features_gbdt_v2.py`
- `report_results.py`
- `serve_dashboard.py`
- `train_gbdt_backbone_v3.py`
- `train_gbdt_candidates_v2.py`
- `train_gbdt_shared_capacity_v2.py`
- `train_gbdt_weight_sweep_v3.py`
- `train_gbdt_weighted_ensemble_v2.py`
- `train_gbdt_weighted_ensemble_v2_insight.py`
- `validation_gbdt_v2.py`
- `validation_gbdt_v3.py`
- `weights_gbdt_v3.py`

Tests and generic scripts under `tests/`, `scripts/`, and `src/` remain when they support the retained runtime, data access, or V2/V3 workflows.

## Dashboard Data Flow

`report_results.build_dashboard()` reads prediction JSON from `reports/runs/` and analysis JSON from `reports/analysis_runs/`, writes a compact manifest to `reports/results_manifest.json`, and embeds the same source-backed data into `reports/dashboard.html`. The production server returns this rebuilt manifest from `/api/results`.

Deleting legacy run JSON is therefore sufficient to remove legacy selector entries. Retained V2/V3 JSON remains the source of truth; model directories under `open/` are not required to render the dashboard.

## Safety and Rollback

- Model directories are removed with index-only Git operations so local files remain available.
- Legacy tracked source and report files are deleted from the current tree, but remain recoverable from commit `382ce18` and earlier history.
- The cleanup uses normal commits and a normal push; it does not rewrite history.
- If deployment still lacks space after the tracked tree is reduced, the remaining issue is deployment-server capacity or stale Docker/build artifacts rather than repository checkout size.

## Verification

The cleanup is accepted only when all of the following hold:

- No `open/*_models/` file is tracked.
- Only retained V2/V3 run IDs appear in `reports/results_manifest.json` and the embedded dashboard data.
- Every retained run JSON and referenced dashboard artifact exists and parses successfully.
- V2/V3 Python entry points and their local dependency closure compile/import successfully.
- Existing Phase 1 tests pass.
- V3 Phase 1 still contains 19 candidate prediction runs and the `gbdt_v3_weight_sweep` analysis run.
- The tracked working-tree payload is at most 150 MiB.
- A fresh local `git clone --depth=1 --no-local` can check out the new `main` commit and contains the dashboard.
- Local and remote `main` resolve to the same commit after the push.

## Deployment Outcome

After the cleanup commit is pushed, Coolify can create a shallow checkout without materializing the 1.27 GiB model directory set. A successful redeployment should expose `GBDT V3 Phase 1 Sample Weighting 최적화` as the first analysis run and retain the 19 Phase 1 prediction candidates.
