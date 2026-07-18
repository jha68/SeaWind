# A3 Evaluator Report

## Status

Implemented the G3 Version A family-transfer evaluator and CLI in
`evaluate_g3_external_version_a.py` with TDD coverage in
`tests/test_evaluate_g3_external_version_a.py`.

## Implemented contracts

- Recompute CatBoost/XGBoost native replay parity directly against the actual
  family incumbents on exact OOF keys.
- Classify exact, compatibility, and failed replay states from prediction,
  score, volume, clipping, schema, training-row, objective, weight, seed/thread,
  dtype/order, and library provenance.
- Block every external candidate in a family when that family's replay fails.
- Load and canonically verify the dedicated family-transfer catalog without
  depending on trainer implementation types.
- Validate frozen anchors, G3 slot weights, survivor counts, stage block maps,
  forward-only selection histories, expected schema hashes, selection hashes,
  source atomic evidence, and optional artifact signatures.
- Enforce diversity `F2=[]` as native replay rows for F1/F2; external diversity
  evidence is evaluated only where its stage map contains blocks.
- Compare each external candidate with both the actual family anchor and native
  replay on identical pooled F2+F3 keys.
- Recompose the frozen G3 ensemble at Cat/XGB/LGB weights 0.60/0.35/0.05 and
  record pooled and per-fold fixed-slot deltas against actual and replay.
- Record component deltas, FiCR and 1-nMAE deltas, F2/F3 direction, hard-cohort
  evidence, prediction-volume shifts, block/schema maps, catalog/selection
  hashes, selection histories, and source atomic evidence in
  `gbdt_g3_version_a_family_metrics.csv`.
- Preserve replay-only operation when no external transfer survivor exists.
- Treat missing external artifacts as an expected blocked branch only when the
  same-family native replay fails; emit catalog-provenance placeholder rows
  with `family_gate=BLOCKED_REPLAY` and unavailable numeric metrics as NaN.
- Continue to reject missing or incomplete artifacts for replay-passing
  families.

## Tests

- RED observed for missing family evaluator imports.
- RED observed for absent stage-native enforcement and absent family-transfer
  CLI choice.
- RED observed for missing native replay schema provenance and replay-only
  catalog support.
- GREEN: `27 passed` in `tests/test_evaluate_g3_external_version_a.py`.
- Bugfix GREEN: missing failed-family unit/CLI cases; actual A3 CLI emitted six
  rows including two XGBoost `BLOCKED_REPLAY` transfer placeholders.

## Integration concern

The CLI expects every family artifact config to contain the frozen catalog and
selection hashes, stage block map, selection history, and stage schema hashes.
Native replay configs must additionally expose replay metadata booleans under
`replay_diagnostics` or `parity_diagnostics`; numerical parity is never trusted
from config and is recomputed from actual anchor/replay OOF rows.
