from __future__ import annotations

import pandas as pd
import pytest

from seawind_portfolio.providers import (
    ProviderRequest,
    ProviderSpec,
    ProviderStatus,
    UnavailableForComparison,
    audit_provider_completeness,
    classify_runtime_failure,
    inspect_provider,
)


def keys() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "fold_id": ["G12-F1", "G12-F1"],
            "forecast_kst_dtm": pd.date_range(
                "2023-01-01",
                periods=2,
                freq="h",
                tz="Asia/Seoul",
            ),
        }
    )


def spec(tmp_path) -> ProviderSpec:
    code = tmp_path / "train.py"
    config = tmp_path / "config.json"
    code.write_text("pass\n", encoding="utf-8")
    config.write_text("{}\n", encoding="utf-8")
    return ProviderSpec(
        provider_id="provider",
        family="tabm",
        priority=1,
        required_code_paths=(code,),
        required_config_paths=(config,),
        required_python_modules=(),
        reconstruction_command=("python", "train.py"),
        exact_artifact_path=None,
        exact_manifest_path=None,
        artifact_optional=True,
    )


def test_provider_inventory_distinguishes_reconstructable_and_unavailable(
    tmp_path,
) -> None:
    evidence = inspect_provider(
        ProviderRequest(
            spec=spec(tmp_path),
            code_commit="commit",
            environment_lock_hash="env",
            feature_schema_hash="features",
            fold_schema_version="fold-v1",
        )
    )
    assert evidence.status is ProviderStatus.RECONSTRUCTABLE
    assert evidence.lineage_type == "RECONSTRUCTED_PREDICTION_PROVIDER"
    assert evidence.run_id != "provider"

    unavailable_spec = ProviderSpec(
        **{
            **spec(tmp_path).__dict__,
            "provider_id": "missing",
            "required_code_paths": (tmp_path / "missing.py",),
        }
    )
    unavailable = inspect_provider(
        ProviderRequest(
            spec=unavailable_spec,
            code_commit="commit",
            environment_lock_hash="env",
            feature_schema_hash="features",
            fold_schema_version="fold-v1",
        )
    )
    assert unavailable.status is ProviderStatus.UNAVAILABLE
    assert unavailable.execution_status == "UNAVAILABLE"


def test_optional_local_artifact_can_be_exact_without_becoming_required(
    tmp_path,
) -> None:
    base = spec(tmp_path)
    artifact = tmp_path / "oof.parquet"
    manifest = tmp_path / "candidate.json"
    keys().assign(prediction=[1.0, 2.0]).to_parquet(artifact, index=False)
    manifest.write_text("{}\n", encoding="utf-8")
    exact = ProviderSpec(
        **{
            **base.__dict__,
            "exact_artifact_path": artifact,
            "exact_manifest_path": manifest,
        }
    )

    evidence = inspect_provider(
        ProviderRequest(
            spec=exact,
            code_commit="commit",
            environment_lock_hash="env",
            feature_schema_hash="features",
            fold_schema_version="fold-v1",
        )
    )

    assert evidence.status is ProviderStatus.AVAILABLE_EXACT
    assert evidence.exact_artifact_path == str(artifact)
    assert evidence.exact_manifest_hash


def test_runtime_failure_is_not_reclassified_as_unavailable() -> None:
    failure = classify_runtime_failure(
        provider_id="provider",
        failure_category="GPU_OOM",
        log_hash="log",
    )
    assert failure.status is ProviderStatus.TECHNICAL_FAILED
    assert failure.execution_status == "TECHNICAL_FAILED"


@pytest.mark.parametrize("failure", ("missing", "extra", "duplicate", "nonfinite"))
def test_provider_completeness_fails_closed(failure: str) -> None:
    expected = keys()
    prediction = expected.copy()
    prediction["prediction"] = [1.0, 2.0]
    if failure == "missing":
        prediction = prediction.iloc[:-1]
    elif failure == "extra":
        prediction = pd.concat(
            [
                prediction,
                prediction.assign(
                    forecast_kst_dtm=pd.Timestamp(
                        "2023-01-02", tz="Asia/Seoul"
                    )
                ).iloc[[0]],
            ],
            ignore_index=True,
        )
    elif failure == "duplicate":
        prediction = pd.concat(
            [prediction, prediction.iloc[[0]]],
            ignore_index=True,
        )
    else:
        prediction.loc[0, "prediction"] = float("nan")

    with pytest.raises(UnavailableForComparison):
        audit_provider_completeness(
            prediction,
            expected,
            validation_label_blind=True,
            fold_schema_version="fold-v1",
            expected_fold_schema_version="fold-v1",
        )


def test_provider_completeness_requires_blind_training_and_fold_parity() -> None:
    prediction = keys().assign(prediction=[1.0, 2.0])
    with pytest.raises(UnavailableForComparison, match="label-blind"):
        audit_provider_completeness(
            prediction,
            keys(),
            validation_label_blind=False,
            fold_schema_version="fold-v1",
            expected_fold_schema_version="fold-v1",
        )
    with pytest.raises(UnavailableForComparison, match="fold"):
        audit_provider_completeness(
            prediction,
            keys(),
            validation_label_blind=True,
            fold_schema_version="changed",
            expected_fold_schema_version="fold-v1",
        )
