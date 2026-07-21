# A3 Trainer Report

- Status: implemented native CatBoost/XGBoost replay, frozen fold-specific direct/diversity transfer catalog, at-most-two external survivors per family, staged family training, and strict reproducibility/fresh-artifact metadata.
- Frozen direct map: F2 `ecmwf_det_g3`; F3/FINAL `ecmwf_enfo_g3`.
- Frozen diversity map: F2 empty (F1 residual-correlation improvement `0.0037849965 < 0.005`); F3/FINAL full-ext (improvements `0.0094629716` and `0.0115349480`). Diversity F1/F2 rows and fold models are copied from the native replay; only F3 is externally fitted.
- Family settings corrected to actual incumbents: CatBoost `900 / 0.04`; XGBoost `1000 / 0.04`.
- Catalog: `configs/gbdt_g3_version_a_family_transfer_catalog.json`, canonical SHA256 `e388be0beba2c3bd06128e89beb9c3c08fe4573e41997b0b741a44b59c87a2ff`.
- Artifact config contract: catalog/selection hashes, stage block/schema/dtype maps, selection histories, training-row and OOF fingerprints, seed/thread/software contracts, full-config artifact signature; native config additionally records `replay_state` and `replay_diagnostics` metadata flags.
- OOF scope: G3 F1/F2/F3 for both replay and external transfer artifacts; FINAL map is used for the test refit.
- Verification: `LD_LIBRARY_PATH=/tmp/libgomp-runtime/usr/lib/aarch64-linux-gnu .venv/bin/pytest tests/test_train_g3_external_version_a.py tests/test_evaluate_g3_external_version_a.py tests/test_train_gbdt_external_family_v6.py -q` -> `45 passed in 15.87s`.
- Concern: full CatBoost/XGBoost fits were intentionally not run in this implementation turn; the runnable CLI and contracts are ready for the parent orchestration. The container lacks a system `libgomp.so.1`, so verification used a locally extracted Ubuntu `libgomp1` runtime under `/tmp`.
