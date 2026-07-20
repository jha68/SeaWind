from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from compose_gbdt_submission_v4 import (
    OOF_KEYS,
    SUBMISSION_KEYS,
    _normalize_oof as _normalize_v4_oof,
    _normalize_submission,
)
from evaluate_gbdt_v9 import (
    _current_training_labels,
    _decision_payload,
    _normalize_oof as _normalize_metric_oof,
    evaluate_standalone_gate,
    load_forward_selection,
    load_v9_fold_artifact,
    pooled_official_delta,
)
from gbdt_v9 import (
    V9Contract,
    V9PortfolioContract,
    canonical_sha256,
    load_v9_contract,
    load_v9_portfolio_contract,
)
from train_gbdt_backbone_v3 import file_sha256
from train_gbdt_v9 import authorize_c6
from validation_gbdt_v3 import (
    CAPACITY_KWH,
    TARGET_COLS,
    fold_masks,
    rolling_fold_definitions,
)


ROOT = Path(__file__).resolve().parent
SELECTION_PARTITIONS = ("F2", "F3")
DEFAULT_PORTFOLIO_CONTRACT_PATH = ROOT / "configs/gbdt_v9_portfolio_contract.json"
DEFAULT_LEGACY_MANIFEST_PATH = (
    ROOT / "configs/gbdt_v9_legacy_portfolio_manifest.json"
)
EXPECTED_LEGACY_MANIFEST_SHA256 = (
    "4c173f76f2d2543daed578c614ca7f2d8486d59c544473ab472f5fc062b7ec0b"
)
LOCAL_PORTFOLIO_ROWS_RELATIVE = Path(
    "reports/artifacts/gbdt_v9_portfolio/portfolio_rows.parquet"
)
PORTFOLIO_SUMMARY_NAME = "gbdt_v9_portfolio_metrics.csv"
PORTFOLIO_MANIFEST_NAME = "gbdt_v9_portfolio_summary.json"
PORTFOLIO_SUMMARY_COLUMNS = (
    "scope",
    "name",
    "official_score_delta",
    "official_ficr_delta",
    "official_one_minus_nmae_delta",
    "official_nmae_delta",
    "prediction_volume_ratio",
    "prediction_volume_abs_shift",
    "official_eval_rows",
    "passed",
    "anchor_rows_sha256",
    "candidate_rows_sha256",
    "contract_sha256",
    "closure_reason",
    "portfolio_evaluated",
    "standalone_status",
    "selected_candidate_id",
    "selected_candidate_run_id",
    "selected_parent_id",
    "selected_parent_run_id",
    "candidate_policy",
    "candidate_lineage_sha256",
)
FROZEN_HARD_COHORTS = MappingProxyType(
    {
        "g1_2023_12": ("kpx_group_1", "2023-12"),
        "g1_2024_01": ("kpx_group_1", "2024-01"),
        "g2_2023_12": ("kpx_group_2", "2023-12"),
        "g2_2024_01": ("kpx_group_2", "2024-01"),
        "g3_2023_11": ("kpx_group_3", "2023-11"),
        "g3_2024_01": ("kpx_group_3", "2024-01"),
    }
)


@dataclass(frozen=True)
class LegacyArtifactIdentity:
    role: str
    logical_path: str
    resolved_repo_path: str
    sha256: str
    size_bytes: int
    frame_kind: str
    normalized_sha256: str


@dataclass(frozen=True)
class LegacyPortfolioManifest:
    version: str
    portfolio_contract_sha256: str
    artifacts: Mapping[str, LegacyArtifactIdentity]
    config_sha256: str


@dataclass(frozen=True)
class PortfolioComponents:
    anchor_oof: pd.DataFrame
    anchor_test: pd.DataFrame
    oof_by_run: Mapping[str, pd.DataFrame]
    test_by_run: Mapping[str, pd.DataFrame]
    target_weights: Mapping[str, Mapping[str, float]]
    lgb_slot_weights: Mapping[str, float]
    renormalization_allowed: bool
    contract_sha256: str
    legacy_manifest_sha256: str
    oof_identity_sha256: Mapping[str, str]
    test_identity_sha256: Mapping[str, str]
    anchor_oof_identity_sha256: str
    anchor_test_identity_sha256: str
    oof_keys: tuple[str, ...] = tuple(OOF_KEYS)
    test_keys: tuple[str, ...] = tuple(SUBMISSION_KEYS)


@dataclass(frozen=True)
class CandidateHistoryPolicy:
    rows: pd.DataFrame
    candidate_id: str
    candidate_run_id: str
    parent_candidate_id: str
    parent_run_id: str
    policy: str
    evidence: Mapping[str, Any]
    config_sha256: str


def _freeze_nested_weights(
    weights: Mapping[str, Mapping[str, float]],
) -> Mapping[str, Mapping[str, float]]:
    return MappingProxyType(
        {
            target: MappingProxyType(dict(component_weights))
            for target, component_weights in weights.items()
        }
    )


def _validate_frozen_weights(contract: V9PortfolioContract) -> None:
    if not isinstance(contract, V9PortfolioContract):
        raise TypeError("contract must be a V9PortfolioContract")
    if contract.renormalization_allowed is not False:
        raise ValueError("V9 LGB-slot renormalization is forbidden")
    if set(contract.lgb_slot_weights) != set(TARGET_COLS) or set(
        contract.target_weights
    ) != set(TARGET_COLS):
        raise ValueError("portfolio contract must contain every frozen target")
    component_ids = set(contract.components)
    incumbent = contract.incumbent_lgb_run_id
    if incumbent not in component_ids:
        raise ValueError("incumbent LGB component is absent from the portfolio")
    for target in TARGET_COLS:
        weights = contract.target_weights[target]
        if set(weights) != component_ids:
            raise ValueError("target component weights differ from the frozen set")
        values = np.asarray(list(weights.values()), dtype=float)
        if (
            not np.isfinite(values).all()
            or (values < 0.0).any()
            or not np.isclose(values.sum(), 1.0, rtol=0.0, atol=1e-15)
        ):
            raise ValueError("frozen component weights must be finite and sum to one")
        if float(weights[incumbent]) != float(contract.lgb_slot_weights[target]):
            raise ValueError("LGB slot weight differs from the frozen target weight")
        for run_id, component in contract.components.items():
            if (
                component["family"] == "lightgbm"
                and run_id != incumbent
                and float(weights[run_id]) != 0.0
            ):
                raise ValueError("only the frozen incumbent LGB slot may carry weight")


def _expected_legacy_artifacts(
    contract: V9PortfolioContract,
) -> dict[str, tuple[str, str, str]]:
    expected = {
        "anchor_oof": ("anchor_oof", contract.anchor_oof_path, "oof"),
        "anchor_test": ("anchor_test", contract.anchor_test_path, "test"),
    }
    for run_id, component in contract.components.items():
        expected[f"{run_id}_oof"] = (
            f"component_oof:{run_id}",
            component["oof_path"],
            "oof",
        )
        expected[f"{run_id}_test"] = (
            f"component_test:{run_id}",
            component["test_path"],
            "test",
        )
    return expected


def load_legacy_portfolio_manifest(
    path: Path,
    contract: V9PortfolioContract,
) -> LegacyPortfolioManifest:
    _validate_frozen_weights(contract)
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid V9 legacy portfolio manifest") from error
    if (
        not isinstance(payload, dict)
        or set(payload)
        != {
            "version",
            "portfolio_contract_sha256",
            "artifacts",
            "config_sha256",
        }
        or payload.get("version") != "gbdt_v9_legacy_portfolio_manifest_v1"
        or payload.get("portfolio_contract_sha256") != contract.config_sha256
        or payload.get("config_sha256") != canonical_sha256(payload)
        or payload.get("config_sha256") != EXPECTED_LEGACY_MANIFEST_SHA256
    ):
        raise ValueError("legacy portfolio manifest differs from the frozen identity")
    artifacts_payload = payload.get("artifacts")
    expected = _expected_legacy_artifacts(contract)
    if not isinstance(artifacts_payload, dict) or set(artifacts_payload) != set(
        expected
    ):
        raise ValueError("legacy portfolio manifest artifact set is not frozen")
    artifacts: dict[str, LegacyArtifactIdentity] = {}
    fields = {
        "role",
        "logical_path",
        "resolved_repo_path",
        "sha256",
        "size_bytes",
        "frame_kind",
        "normalized_sha256",
    }
    for identity, (role, logical_path, frame_kind) in expected.items():
        item = artifacts_payload[identity]
        if (
            not isinstance(item, dict)
            or set(item) != fields
            or item.get("role") != role
            or item.get("logical_path") != logical_path
            or item.get("resolved_repo_path") != logical_path
            or item.get("frame_kind") != frame_kind
            or not isinstance(item.get("sha256"), str)
            or len(item["sha256"]) != 64
            or not isinstance(item.get("normalized_sha256"), str)
            or len(item["normalized_sha256"]) != 64
            or type(item.get("size_bytes")) is not int
            or item["size_bytes"] <= 0
        ):
            raise ValueError(
                f"legacy portfolio manifest artifact identity is invalid: {identity}"
            )
        artifacts[identity] = LegacyArtifactIdentity(**item)
    return LegacyPortfolioManifest(
        version=payload["version"],
        portfolio_contract_sha256=payload["portfolio_contract_sha256"],
        artifacts=MappingProxyType(artifacts),
        config_sha256=payload["config_sha256"],
    )


def _common_checkout_root(root: Path) -> Path:
    marker = Path(root) / ".git"
    if marker.is_dir():
        return Path(root).absolute()
    if marker.is_file():
        line = marker.read_text(encoding="utf-8").strip()
        if not line.startswith("gitdir: "):
            raise ValueError("worktree gitdir marker is invalid")
        git_dir = Path(line.removeprefix("gitdir: "))
        if not git_dir.is_absolute():
            git_dir = marker.parent / git_dir
        if len(git_dir.parents) < 3:
            raise ValueError("worktree gitdir cannot identify the common checkout")
        return git_dir.parents[2].absolute()
    raise ValueError("repository root lacks a Git identity")


def _verified_legacy_path(
    artifact: LegacyArtifactIdentity,
    *,
    root: Path = ROOT,
) -> Path:
    root = Path(root).absolute()
    logical = Path(artifact.logical_path)
    resolved_relative = Path(artifact.resolved_repo_path)
    if (
        logical.is_absolute()
        or resolved_relative.is_absolute()
        or ".." in logical.parts
        or ".." in resolved_relative.parts
    ):
        raise ValueError("legacy artifact path is not a safe repository-relative path")
    path = (root / logical).absolute()
    if any(parent.is_symlink() for parent in path.parents if parent != path):
        raise ValueError("legacy artifact path contains a symbolic-link parent")
    common_root = _common_checkout_root(root)
    allowed = {
        (root / resolved_relative).absolute(),
        (common_root / resolved_relative).absolute(),
    }
    if path.is_symlink():
        raw_target = Path(os.readlink(path))
        target = (
            raw_target
            if raw_target.is_absolute()
            else path.parent / raw_target
        ).absolute()
        if target not in allowed or target.is_symlink():
            raise ValueError("legacy artifact symlink target is outside the allowlist")
        verified = target
    else:
        if path not in allowed:
            raise ValueError("legacy artifact resolved path is outside the allowlist")
        verified = path
    try:
        stat = verified.stat()
    except OSError as error:
        raise ValueError("legacy artifact is missing") from error
    if (
        not verified.is_file()
        or stat.st_size != artifact.size_bytes
        or file_sha256(verified) != artifact.sha256
    ):
        raise ValueError("legacy artifact size or SHA-256 identity mismatch")
    return verified


def _contract_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _read_csv(path: Path, label: str) -> pd.DataFrame:
    path = Path(path)
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"invalid frozen portfolio CSV: {path}") from error


def _normalized_frame_sha256(frame: pd.DataFrame, kind: str, label: str) -> str:
    if kind == "oof":
        normalized = _normalize_v4_oof(frame, label)
        capacity = normalized["target"].map(CAPACITY_KWH)
        if capacity.isna().any():
            raise ValueError(f"{label}: OOF contains an unknown target")
        normalized["capacity"] = capacity.astype(float)
        columns = [*OOF_KEYS, "actual", "prediction", "capacity"]
    elif kind == "test":
        normalized = _normalize_submission(frame, label)
        columns = [*SUBMISSION_KEYS, *TARGET_COLS]
    else:
        raise ValueError(f"unsupported legacy frame kind: {kind}")
    hashed = pd.util.hash_pandas_object(
        normalized.loc[:, columns], index=False, categorize=True
    ).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _read_verified_legacy_csv(
    artifact: LegacyArtifactIdentity,
    label: str,
) -> pd.DataFrame:
    verified = _verified_legacy_path(artifact)
    frame = _read_csv(verified, label)
    if _normalized_frame_sha256(frame, artifact.frame_kind, label) != (
        artifact.normalized_sha256
    ):
        raise ValueError(f"{label}: normalized legacy artifact identity mismatch")
    return frame


def _normalize_bounded_oof(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    normalized = _normalize_v4_oof(frame, label)
    capacity = normalized["target"].map(CAPACITY_KWH)
    if capacity.isna().any():
        raise ValueError(f"{label}: OOF contains an unknown target")
    if (
        normalized["prediction"].lt(0.0)
        | normalized["prediction"].gt(capacity)
    ).any():
        raise ValueError(f"{label}: OOF prediction violates the capacity clip")
    normalized["capacity"] = capacity.astype(float)
    return normalized


def _assert_oof_parity(
    anchor: pd.DataFrame, candidate: pd.DataFrame, label: str
) -> None:
    if not candidate.loc[:, OOF_KEYS].equals(anchor.loc[:, OOF_KEYS]):
        raise ValueError(f"{label}: canonical OOF keys differ from the anchor")
    if not np.array_equal(
        candidate["actual"].to_numpy(dtype=float),
        anchor["actual"].to_numpy(dtype=float),
    ):
        raise ValueError(f"{label}: OOF actual values differ from the anchor")


def _assert_test_parity(
    anchor: pd.DataFrame, candidate: pd.DataFrame, label: str
) -> None:
    if not candidate.loc[:, SUBMISSION_KEYS].equals(anchor.loc[:, SUBMISSION_KEYS]):
        raise ValueError(f"{label}: canonical test keys differ from the anchor")


def _validate_anchor_reconstruction(
    anchor_oof: pd.DataFrame,
    anchor_test: pd.DataFrame,
    oof_by_run: Mapping[str, pd.DataFrame],
    test_by_run: Mapping[str, pd.DataFrame],
    contract: V9PortfolioContract,
) -> None:
    for target in TARGET_COLS:
        target_mask = anchor_oof["target"].eq(target)
        reconstructed_oof = sum(
            oof_by_run[run_id].loc[target_mask, "prediction"].to_numpy(dtype=float)
            * float(weight)
            for run_id, weight in contract.target_weights[target].items()
        )
        reconstructed_oof = np.clip(
            reconstructed_oof, 0.0, float(CAPACITY_KWH[target])
        )
        if not np.allclose(
            reconstructed_oof,
            anchor_oof.loc[target_mask, "prediction"].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                "frozen OOF anchor does not reconcile to component weights"
            )
        reconstructed_test = sum(
            test_by_run[run_id][target].to_numpy(dtype=float) * float(weight)
            for run_id, weight in contract.target_weights[target].items()
        )
        reconstructed_test = np.clip(
            reconstructed_test, 0.0, float(CAPACITY_KWH[target])
        )
        if not np.allclose(
            reconstructed_test,
            anchor_test[target].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                "frozen test anchor does not reconcile to component weights"
            )


def load_frozen_portfolio_components(
    contract: V9PortfolioContract,
) -> PortfolioComponents:
    _validate_frozen_weights(contract)
    manifest = load_legacy_portfolio_manifest(
        DEFAULT_LEGACY_MANIFEST_PATH, contract
    )
    anchor_oof = _normalize_bounded_oof(
        _read_verified_legacy_csv(
            manifest.artifacts["anchor_oof"], "portfolio anchor OOF"
        ),
        "portfolio anchor OOF",
    )
    anchor_test = _normalize_submission(
        _read_verified_legacy_csv(
            manifest.artifacts["anchor_test"], "portfolio anchor test"
        ),
        "portfolio anchor test",
    )
    oof_by_run: dict[str, pd.DataFrame] = {}
    test_by_run: dict[str, pd.DataFrame] = {}
    for run_id, component in contract.components.items():
        component_oof = _normalize_bounded_oof(
            _read_verified_legacy_csv(
                manifest.artifacts[f"{run_id}_oof"], f"{run_id} OOF"
            ),
            f"{run_id} OOF",
        )
        component_test = _normalize_submission(
            _read_verified_legacy_csv(
                manifest.artifacts[f"{run_id}_test"], f"{run_id} test"
            ),
            f"{run_id} test",
        )
        _assert_oof_parity(anchor_oof, component_oof, run_id)
        _assert_test_parity(anchor_test, component_test, run_id)
        oof_by_run[run_id] = component_oof
        test_by_run[run_id] = component_test
    _validate_anchor_reconstruction(
        anchor_oof, anchor_test, oof_by_run, test_by_run, contract
    )
    return PortfolioComponents(
        anchor_oof=anchor_oof,
        anchor_test=anchor_test,
        oof_by_run=MappingProxyType(oof_by_run),
        test_by_run=MappingProxyType(test_by_run),
        target_weights=_freeze_nested_weights(contract.target_weights),
        lgb_slot_weights=MappingProxyType(dict(contract.lgb_slot_weights)),
        renormalization_allowed=contract.renormalization_allowed,
        contract_sha256=contract.config_sha256,
        legacy_manifest_sha256=manifest.config_sha256,
        oof_identity_sha256=MappingProxyType(
            {
                run_id: manifest.artifacts[f"{run_id}_oof"].normalized_sha256
                for run_id in contract.components
            }
        ),
        test_identity_sha256=MappingProxyType(
            {
                run_id: manifest.artifacts[f"{run_id}_test"].normalized_sha256
                for run_id in contract.components
            }
        ),
        anchor_oof_identity_sha256=manifest.artifacts[
            "anchor_oof"
        ].normalized_sha256,
        anchor_test_identity_sha256=manifest.artifacts[
            "anchor_test"
        ].normalized_sha256,
    )


def _validate_component_contract(
    components: PortfolioComponents, contract: V9PortfolioContract
) -> None:
    if not isinstance(components, PortfolioComponents):
        raise TypeError("anchor_components must be PortfolioComponents")
    _validate_frozen_weights(contract)
    manifest = load_legacy_portfolio_manifest(
        DEFAULT_LEGACY_MANIFEST_PATH, contract
    )
    if (
        components.contract_sha256 != contract.config_sha256
        or components.legacy_manifest_sha256 != manifest.config_sha256
        or components.renormalization_allowed is not False
        or dict(components.lgb_slot_weights) != dict(contract.lgb_slot_weights)
        or {
            target: dict(weights)
            for target, weights in components.target_weights.items()
        }
        != {
            target: dict(weights)
            for target, weights in contract.target_weights.items()
        }
    ):
        raise ValueError("portfolio components differ from the frozen contract")
    if set(components.oof_by_run) != set(contract.components) or set(
        components.test_by_run
    ) != set(contract.components):
        raise ValueError("portfolio component set differs from the frozen contract")
    expected_oof_identity = {
        run_id: manifest.artifacts[f"{run_id}_oof"].normalized_sha256
        for run_id in contract.components
    }
    expected_test_identity = {
        run_id: manifest.artifacts[f"{run_id}_test"].normalized_sha256
        for run_id in contract.components
    }
    if (
        dict(components.oof_identity_sha256) != expected_oof_identity
        or dict(components.test_identity_sha256) != expected_test_identity
        or components.anchor_oof_identity_sha256
        != manifest.artifacts["anchor_oof"].normalized_sha256
        or components.anchor_test_identity_sha256
        != manifest.artifacts["anchor_test"].normalized_sha256
        or _normalized_frame_sha256(
            components.anchor_oof, "oof", "portfolio anchor"
        )
        != components.anchor_oof_identity_sha256
        or _normalized_frame_sha256(
            components.anchor_test, "test", "portfolio anchor"
        )
        != components.anchor_test_identity_sha256
    ):
        raise ValueError("portfolio anchor identity differs from the frozen manifest")
    for run_id in contract.components:
        if (
            _normalized_frame_sha256(
                components.oof_by_run[run_id], "oof", run_id
            )
            != expected_oof_identity[run_id]
            or _normalized_frame_sha256(
                components.test_by_run[run_id], "test", run_id
            )
            != expected_test_identity[run_id]
        ):
            raise ValueError(
                f"portfolio component identity differs from the manifest: {run_id}"
            )
    anchor_oof = _normalize_bounded_oof(components.anchor_oof, "portfolio anchor")
    anchor_test = _normalize_submission(components.anchor_test, "portfolio anchor")
    normalized_oof: dict[str, pd.DataFrame] = {}
    normalized_test: dict[str, pd.DataFrame] = {}
    for run_id in contract.components:
        normalized_oof[run_id] = _normalize_bounded_oof(
            components.oof_by_run[run_id], run_id
        )
        normalized_test[run_id] = _normalize_submission(
            components.test_by_run[run_id], run_id
        )
        _assert_oof_parity(anchor_oof, normalized_oof[run_id], run_id)
        _assert_test_parity(anchor_test, normalized_test[run_id], run_id)
    _validate_anchor_reconstruction(
        anchor_oof, anchor_test, normalized_oof, normalized_test, contract
    )


def replace_lgb_slot_oof(
    anchor_components: PortfolioComponents,
    candidate_lgb: pd.DataFrame,
    contract: V9PortfolioContract,
) -> pd.DataFrame:
    _validate_component_contract(anchor_components, contract)
    anchor = _normalize_bounded_oof(anchor_components.anchor_oof, "portfolio anchor")
    incumbent = _normalize_bounded_oof(
        anchor_components.oof_by_run[contract.incumbent_lgb_run_id],
        "incumbent LGB",
    )
    candidate = _normalize_bounded_oof(candidate_lgb, "candidate LGB")
    _assert_oof_parity(anchor, incumbent, "incumbent LGB")
    _assert_oof_parity(anchor, candidate, "candidate LGB")
    component_frames: dict[str, pd.DataFrame] = {}
    for run_id, frame in anchor_components.oof_by_run.items():
        normalized = _normalize_bounded_oof(frame, run_id)
        _assert_oof_parity(anchor, normalized, run_id)
        component_frames[run_id] = normalized

    result = anchor.loc[:, [*OOF_KEYS, "actual", "capacity"]].copy()
    result["anchor_prediction"] = anchor["prediction"].to_numpy(dtype=float)
    for run_id, frame in component_frames.items():
        result[f"{run_id}_prediction"] = frame["prediction"].to_numpy(dtype=float)
    result["candidate_lgb_prediction"] = candidate["prediction"].to_numpy(
        dtype=float
    )
    weights = result["target"].map(contract.lgb_slot_weights).astype(float)
    result["lgb_slot_weight"] = weights
    raw = result["anchor_prediction"].to_numpy(dtype=float) + weights.to_numpy(
        dtype=float
    ) * (
        result["candidate_lgb_prediction"].to_numpy(dtype=float)
        - incumbent["prediction"].to_numpy(dtype=float)
    )
    result["prediction"] = np.clip(
        raw, 0.0, result["capacity"].to_numpy(dtype=float)
    )
    return result


def replace_lgb_slot_test(
    anchor_components: PortfolioComponents,
    candidate_lgb: pd.DataFrame,
    contract: V9PortfolioContract,
) -> pd.DataFrame:
    _validate_component_contract(anchor_components, contract)
    anchor = _normalize_submission(anchor_components.anchor_test, "portfolio anchor")
    incumbent = _normalize_submission(
        anchor_components.test_by_run[contract.incumbent_lgb_run_id],
        "incumbent LGB",
    )
    candidate = _normalize_submission(candidate_lgb, "candidate LGB")
    _assert_test_parity(anchor, incumbent, "incumbent LGB")
    _assert_test_parity(anchor, candidate, "candidate LGB")
    result = anchor.loc[:, SUBMISSION_KEYS].copy()
    for target in TARGET_COLS:
        raw = anchor[target].to_numpy(dtype=float) + float(
            contract.lgb_slot_weights[target]
        ) * (
            candidate[target].to_numpy(dtype=float)
            - incumbent[target].to_numpy(dtype=float)
        )
        result[target] = np.clip(raw, 0.0, float(CAPACITY_KWH[target]))
    return result.loc[:, [*SUBMISSION_KEYS, *TARGET_COLS]]


def _stage_values(frame: pd.DataFrame) -> pd.Series:
    return frame["fold_id"].astype(str).str.extract(r"-(F[123])$", expand=False)


def _validate_portfolio_rows(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if not frame.columns.is_unique:
        raise ValueError(f"{label}: columns must be unique")
    normalized = _normalize_metric_oof(frame, label, require_f1=False)
    stages = _stage_values(normalized)
    expected_prefix = normalized["target"].map(
        {
            "kpx_group_1": "G12",
            "kpx_group_2": "G12",
            "kpx_group_3": "G3",
        }
    )
    expected_fold = expected_prefix + "-" + stages
    if stages.isna().any() or not normalized["fold_id"].astype(str).eq(
        expected_fold
    ).all():
        raise ValueError(f"{label}: fold IDs differ from frozen target roles")
    fold_lookup = {
        (fold.target, fold.fold_id): fold for fold in rolling_fold_definitions()
    }
    for (target, fold_id), rows in normalized.groupby(
        ["target", "fold_id"], sort=False
    ):
        fold = fold_lookup.get((str(target), str(fold_id)))
        if fold is None or not (
            rows["forecast_kst_dtm"].ge(fold.valid_start)
            & rows["forecast_kst_dtm"].lt(fold.valid_end)
        ).all():
            raise ValueError(f"{label}: rows violate the frozen fold calendar")
    return normalized


def _portfolio_content_sha256(frame: pd.DataFrame) -> str:
    normalized = _validate_portfolio_rows(frame, "portfolio content signature")
    columns = sorted(map(str, normalized.columns))
    hashed = pd.util.hash_pandas_object(
        normalized.loc[:, columns], index=False, categorize=True
    ).to_numpy(dtype=np.uint64)
    schema = json.dumps(
        {
            "columns": columns,
            "dtypes": normalized.loc[:, columns].dtypes.astype(str).tolist(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(schema + hashed.tobytes()).hexdigest()


def _assert_canonical_anchor_population(anchor: pd.DataFrame) -> None:
    portfolio_contract = load_v9_portfolio_contract(
        DEFAULT_PORTFOLIO_CONTRACT_PATH
    )
    manifest = load_legacy_portfolio_manifest(
        DEFAULT_LEGACY_MANIFEST_PATH, portfolio_contract
    )
    actual = _normalized_frame_sha256(anchor, "oof", "portfolio anchor")
    if actual != manifest.artifacts["anchor_oof"].normalized_sha256:
        raise ValueError(
            "portfolio anchor keys/actuals/predictions differ from the complete "
            "canonical frozen population"
        )


def _matched_portfolio_rows(
    anchor_rows: pd.DataFrame, candidate_rows: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    anchor = _validate_portfolio_rows(anchor_rows, "portfolio anchor")
    candidate = _validate_portfolio_rows(candidate_rows, "portfolio candidate")
    _assert_canonical_anchor_population(anchor)
    if not candidate.loc[:, OOF_KEYS].equals(anchor.loc[:, OOF_KEYS]):
        raise ValueError("candidate and anchor canonical evaluation keys differ")
    if not np.array_equal(
        candidate["actual"].to_numpy(dtype=float),
        anchor["actual"].to_numpy(dtype=float),
    ):
        raise ValueError("candidate and anchor actual values differ")
    return anchor, candidate


def evaluate_portfolio_gate(
    anchor: pd.DataFrame,
    candidate: pd.DataFrame,
    contract: V9Contract,
) -> dict[str, Any]:
    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a V9Contract")
    anchor_full, candidate_full = _matched_portfolio_rows(anchor, candidate)
    anchor_stages = _stage_values(anchor_full)
    candidate_stages = _stage_values(candidate_full)
    selection_mask = anchor_stages.isin(SELECTION_PARTITIONS)
    if not selection_mask.any() or not selection_mask.equals(
        candidate_stages.isin(SELECTION_PARTITIONS)
    ):
        raise ValueError("portfolio gate requires matched F2/F3 rows")
    anchor_selection = anchor_full.loc[selection_mask].reset_index(drop=True)
    candidate_selection = candidate_full.loc[selection_mask].reset_index(drop=True)
    selection_stages = _stage_values(anchor_selection)
    for stage in SELECTION_PARTITIONS:
        stage_rows = anchor_selection.loc[selection_stages.eq(stage)]
        if set(stage_rows["target"]) != set(TARGET_COLS):
            raise ValueError(
                f"portfolio gate requires {stage} rows for every frozen target"
            )

    fold_deltas: dict[str, dict[str, float]] = {}
    for stage in SELECTION_PARTITIONS:
        mask = selection_stages.eq(stage)
        fold_deltas[stage] = pooled_official_delta(
            anchor_selection.loc[mask], candidate_selection.loc[mask]
        )
    pooled_delta = pooled_official_delta(anchor_selection, candidate_selection)
    target_metric_deltas = {
        target: pooled_official_delta(
            anchor_selection.loc[anchor_selection["target"].eq(target)],
            candidate_selection.loc[candidate_selection["target"].eq(target)],
        )
        for target in TARGET_COLS
    }
    target_deltas = {
        target: metrics["official_score_delta"]
        for target, metrics in target_metric_deltas.items()
    }

    hard_cohort_metric_deltas: dict[str, dict[str, float]] = {}
    for cohort, (target, year_month) in FROZEN_HARD_COHORTS.items():
        mask = anchor_full["target"].eq(target) & anchor_full[
            "forecast_kst_dtm"
        ].dt.strftime("%Y-%m").eq(year_month)
        if not mask.any():
            raise ValueError(f"frozen hard cohort population is missing: {cohort}")
        hard_cohort_metric_deltas[cohort] = pooled_official_delta(
            anchor_full.loc[mask], candidate_full.loc[mask]
        )
    hard_cohort_deltas = {
        cohort: metrics["official_score_delta"]
        for cohort, metrics in hard_cohort_metric_deltas.items()
    }
    gate = contract.portfolio_gate
    gates = {
        "f2_total": bool(
            fold_deltas["F2"]["official_score_delta"] >= gate["f2_total_min"]
        ),
        "f3_total": bool(
            fold_deltas["F3"]["official_score_delta"] >= gate["f3_total_min"]
        ),
        "pooled_total": bool(
            pooled_delta["official_score_delta"] >= gate["pooled_total_min"]
        ),
        "pooled_ficr": bool(
            pooled_delta["official_ficr_delta"] >= gate["pooled_ficr_min"]
        ),
        "worst_target": bool(
            min(target_deltas.values()) >= gate["worst_target_min"]
        ),
        "worst_hard_cohort": bool(
            hard_cohort_deltas
            and min(hard_cohort_deltas.values())
            >= gate["worst_hard_cohort_min"]
        ),
        "volume": bool(
            pooled_delta["prediction_volume_abs_shift"] <= gate["volume_abs_max"]
        ),
        "clipping": True,
        "evaluation_key_parity": True,
    }
    return {
        "status": (
            "PROMOTE_V9_LGB_SLOT"
            if all(gates.values())
            else "CLOSED_NO_ENSEMBLE_GAIN"
        ),
        "selection_partitions": SELECTION_PARTITIONS,
        "metric_combination": "POOLED_CANONICAL_ROWS",
        "selection_row_count": int(len(anchor_selection)),
        "history_row_count": int(len(anchor_full)),
        "gates": gates,
        "fold_deltas": fold_deltas,
        "pooled_delta": pooled_delta,
        "target_deltas": target_deltas,
        "target_metric_deltas": target_metric_deltas,
        "hard_cohort_deltas": hard_cohort_deltas,
        "hard_cohort_metric_deltas": hard_cohort_metric_deltas,
        "full_history_descriptive_delta": pooled_official_delta(
            anchor_full, candidate_full
        ),
        "portfolio_gate": dict(gate),
        "contract_sha256": contract.config_sha256,
        "anchor_rows_sha256": _normalized_frame_sha256(
            anchor_full, "oof", "portfolio anchor"
        ),
        "candidate_rows_sha256": _portfolio_content_sha256(candidate_full),
    }


def _standalone_partitions(frame: pd.DataFrame, label: str) -> dict[str, pd.DataFrame]:
    normalized = _validate_portfolio_rows(frame, label)
    stages = _stage_values(normalized)
    return {
        stage: normalized.loc[stages.eq(stage)].reset_index(drop=True)
        for stage in SELECTION_PARTITIONS
    }


def _bound_candidate_lineage(rows: pd.DataFrame) -> str | None:
    if "candidate_lineage_sha256" not in rows:
        return None
    values = tuple(dict.fromkeys(rows["candidate_lineage_sha256"].astype(str)))
    if (
        len(values) != 1
        or len(values[0]) != 64
        or any(character not in "0123456789abcdef" for character in values[0])
    ):
        raise ValueError("candidate rows lack one valid bound lineage SHA-256")
    return values[0]


def evaluate_composition_gate(
    anchor_portfolio: pd.DataFrame,
    candidate_portfolio: pd.DataFrame,
    candidate_lgb: pd.DataFrame,
    control_lgb: pd.DataFrame,
    contract: V9Contract,
) -> dict[str, Any]:
    standalone = evaluate_standalone_gate(
        _standalone_partitions(candidate_lgb, "standalone candidate"),
        _standalone_partitions(control_lgb, "standalone control"),
        contract,
    )
    if standalone["status"] == "PASS":
        decision = evaluate_portfolio_gate(
            anchor_portfolio, candidate_portfolio, contract
        )
        decision["portfolio_evaluated"] = True
        decision["closure_reason"] = (
            "NONE"
            if decision["status"] == "PROMOTE_V9_LGB_SLOT"
            else "PORTFOLIO_GATE_FAILED"
        )
    else:
        anchor, candidate = _matched_portfolio_rows(
            anchor_portfolio, candidate_portfolio
        )
        decision = {
            "status": "CLOSED_NO_ENSEMBLE_GAIN",
            "closure_reason": "STANDALONE_GATE_FAILED",
            "portfolio_evaluated": False,
            "selection_partitions": SELECTION_PARTITIONS,
            "metric_combination": "POOLED_CANONICAL_ROWS",
            "selection_row_count": int(
                _stage_values(anchor).isin(SELECTION_PARTITIONS).sum()
            ),
            "history_row_count": int(len(anchor)),
            "contract_sha256": contract.config_sha256,
            "anchor_rows_sha256": _normalized_frame_sha256(
                anchor, "oof", "portfolio anchor"
            ),
            "candidate_rows_sha256": _portfolio_content_sha256(candidate),
        }
    decision["standalone_gate"] = standalone
    lineage_sha256 = _bound_candidate_lineage(candidate_portfolio)
    if lineage_sha256 is not None:
        decision["candidate_lineage_sha256"] = lineage_sha256
    return decision


def _summary_rows(decision: Mapping[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def append(scope: str, name: str, metrics: Mapping[str, Any], passed: bool) -> None:
        rows.append(
            {
                "scope": scope,
                "name": name,
                **{
                    key: metrics[key]
                    for key in (
                        "official_score_delta",
                        "official_ficr_delta",
                        "official_one_minus_nmae_delta",
                        "official_nmae_delta",
                        "prediction_volume_ratio",
                        "prediction_volume_abs_shift",
                        "official_eval_rows",
                    )
                },
                "passed": bool(passed),
            }
        )

    def finalize(result: pd.DataFrame) -> pd.DataFrame:
        result["anchor_rows_sha256"] = decision["anchor_rows_sha256"]
        result["candidate_rows_sha256"] = decision["candidate_rows_sha256"]
        result["contract_sha256"] = decision["contract_sha256"]
        result["closure_reason"] = decision.get("closure_reason", "NONE")
        result["portfolio_evaluated"] = decision.get(
            "portfolio_evaluated", True
        )
        result["standalone_status"] = (
            decision["standalone_gate"]["status"]
            if "standalone_gate" in decision
            else "PASS"
        )
        for field in (
            "selected_candidate_id",
            "selected_candidate_run_id",
            "selected_parent_id",
            "selected_parent_run_id",
            "candidate_policy",
            "candidate_lineage_sha256",
        ):
            result[field] = decision[field]
        return result.loc[:, PORTFOLIO_SUMMARY_COLUMNS]

    if decision.get("portfolio_evaluated") is False:
        standalone = decision["standalone_gate"]
        for stage in SELECTION_PARTITIONS:
            append(
                "STANDALONE_FOLD",
                stage,
                standalone["fold_deltas"][stage],
                standalone["gates"][stage.casefold() + "_total"]
                and standalone["gates"]["per_fold_ficr"],
            )
        append(
            "STANDALONE_POOLED",
            "F2+F3",
            standalone["pooled_delta"],
            standalone["gates"]["pooled_materiality"]
            and standalone["gates"]["worst_target"]
            and standalone["gates"]["volume"],
        )
        result = pd.DataFrame(rows)
        return finalize(result)

    append(
        "FOLD",
        "F2",
        decision["fold_deltas"]["F2"],
        decision["gates"]["f2_total"],
    )
    append(
        "FOLD",
        "F3",
        decision["fold_deltas"]["F3"],
        decision["gates"]["f3_total"],
    )
    append(
        "POOLED",
        "F2+F3",
        decision["pooled_delta"],
        decision["gates"]["pooled_total"]
        and decision["gates"]["pooled_ficr"]
        and decision["gates"]["volume"],
    )
    target_minimum = float(decision["portfolio_gate"]["worst_target_min"])
    for target, metrics in decision["target_metric_deltas"].items():
        append(
            "TARGET",
            target,
            metrics,
            float(metrics["official_score_delta"]) >= target_minimum,
        )
    cohort_minimum = float(decision["portfolio_gate"]["worst_hard_cohort_min"])
    for cohort, metrics in decision["hard_cohort_metric_deltas"].items():
        append(
            "HARD_COHORT",
            cohort,
            metrics,
            float(metrics["official_score_delta"]) >= cohort_minimum,
        )
    result = pd.DataFrame(rows)
    return finalize(result)


def _reject_submission_path(path: Path) -> None:
    if any(
        "submit" in part.casefold() or "submission" in part.casefold()
        for part in path.parts
    ):
        raise ValueError(
            "submission-format output is disabled for V9 portfolio composition"
        )


def _absolute_output_path(path: Path, root: Path) -> Path:
    supplied = Path(path)
    return (
        supplied.absolute()
        if supplied.is_absolute()
        else (root / supplied).absolute()
    )


def _assert_no_destination_symlink(path: Path, root: Path) -> None:
    current = Path(path)
    root = Path(root)
    while True:
        if current.is_symlink():
            raise ValueError("portfolio destination contains a symbolic link")
        if current == root:
            return
        if current.parent == current or not current.is_relative_to(root):
            raise ValueError("portfolio destination is outside the repository root")
        current = current.parent


def _decision_anchor_rows(rows: pd.DataFrame) -> pd.DataFrame:
    if "anchor_prediction" not in rows:
        raise ValueError("portfolio evidence rows lack their bound anchor prediction")
    anchor = rows.copy(deep=True)
    anchor["prediction"] = pd.to_numeric(
        anchor["anchor_prediction"], errors="coerce"
    )
    return anchor


def _decision_lgb_rows(rows: pd.DataFrame, prediction_column: str) -> pd.DataFrame:
    if prediction_column not in rows:
        raise ValueError(
            f"portfolio evidence rows lack bound {prediction_column} values"
        )
    result = rows.loc[
        :, [*OOF_KEYS, "actual", "capacity", prediction_column]
    ].copy()
    result.rename(columns={prediction_column: "prediction"}, inplace=True)
    return result


def _assert_decision_matches_rows(
    rows: pd.DataFrame,
    decision: Mapping[str, Any],
    contract: V9Contract,
) -> None:
    lineage = decision.get("candidate_lineage")
    if lineage is not None:
        if (
            not isinstance(lineage, Mapping)
            or canonical_sha256(lineage)
            != decision.get("candidate_lineage_sha256")
        ):
            raise ValueError("portfolio candidate lineage hash is invalid")
        c6_evidence = lineage.get("c6_evidence")
        if not isinstance(c6_evidence, Mapping):
            raise ValueError("portfolio candidate lacks bound C6 policy evidence")
        for field, value in c6_evidence.items():
            column = f"lineage_{field}"
            if (
                column not in rows
                or tuple(dict.fromkeys(rows[column])) != (value,)
            ):
                raise ValueError("portfolio rows differ from bound C6 policy hashes")
    if "standalone_gate" in decision:
        recomputed = evaluate_composition_gate(
            _decision_anchor_rows(rows),
            rows,
            _decision_lgb_rows(rows, "candidate_lgb_prediction"),
            _decision_lgb_rows(rows, "selected_control_lgb_prediction"),
            contract,
        )
    else:
        recomputed = evaluate_portfolio_gate(
            _decision_anchor_rows(rows), rows, contract
        )
    missing = sorted(set(recomputed).difference(decision))
    if missing or any(decision[key] != value for key, value in recomputed.items()):
        raise ValueError(
            "portfolio decision metrics/content signatures differ from recomputed rows"
        )


def write_portfolio_evidence(
    rows: pd.DataFrame,
    decision: Mapping[str, Any],
    row_parquet_path: Path,
    summary_csv_path: Path,
    *,
    root: Path = ROOT,
    report_dir: Path = Path("reports/analysis_runs"),
) -> pd.DataFrame:
    root = Path(root).absolute()
    row_path = _absolute_output_path(Path(row_parquet_path), root)
    resolved_report_dir = _absolute_output_path(Path(report_dir), root)
    summary_path = _absolute_output_path(Path(summary_csv_path), root)
    _reject_submission_path(row_path)
    _reject_submission_path(summary_path)
    expected_row = (root / LOCAL_PORTFOLIO_ROWS_RELATIVE).absolute()
    canonical_report_dir = (root / "reports/analysis_runs").absolute()
    expected_summary = (canonical_report_dir / PORTFOLIO_SUMMARY_NAME).absolute()
    if (
        row_path != expected_row
        or summary_path != expected_summary
        or resolved_report_dir != canonical_report_dir
        or row_path.suffix != ".parquet"
        or summary_path.suffix != ".csv"
    ):
        raise ValueError(
            "portfolio evidence destinations must be the canonical local parquet "
            "and report summary CSV"
        )
    _assert_no_destination_symlink(row_path, root)
    _assert_no_destination_symlink(summary_path, root)
    if not isinstance(decision, Mapping) or decision.get("status") not in {
        "PROMOTE_V9_LGB_SLOT",
        "CLOSED_NO_ENSEMBLE_GAIN",
    }:
        raise ValueError("portfolio decision is invalid")
    identity_fields = (
        "selected_candidate_id",
        "selected_candidate_run_id",
        "selected_parent_id",
        "selected_parent_run_id",
        "candidate_policy",
        "candidate_lineage_sha256",
    )
    if any(
        not isinstance(decision.get(field), str) or not decision[field]
        for field in identity_fields
    ) or re.fullmatch(
        r"[0-9a-f]{64}", str(decision["candidate_lineage_sha256"])
    ) is None:
        raise ValueError("portfolio decision lacks canonical candidate identity")
    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json") if (
        root / "configs/gbdt_v9_contract.json"
    ).is_file() else load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
    _assert_decision_matches_rows(rows, decision, contract)
    summary = _summary_rows(decision)
    row_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(row_path, index=False)
    summary.to_csv(summary_path, index=False)
    manifest_path = resolved_report_dir / PORTFOLIO_MANIFEST_NAME
    manifest: dict[str, Any] = {
        "version": "gbdt_v9_portfolio_summary_v1",
        "status": decision["status"],
        **{field: decision[field] for field in identity_fields},
        "contract_sha256": contract.config_sha256,
        "summary": {
            "path": f"reports/analysis_runs/{PORTFOLIO_SUMMARY_NAME}",
            "sha256": file_sha256(summary_path),
            "size_bytes": summary_path.stat().st_size,
            "row_count": len(summary),
            "columns": list(PORTFOLIO_SUMMARY_COLUMNS),
        },
        "rows": {
            "path": LOCAL_PORTFOLIO_ROWS_RELATIVE.as_posix(),
            "sha256": file_sha256(row_path),
            "size_bytes": row_path.stat().st_size,
            "row_count": len(rows),
        },
    }
    manifest["config_sha256"] = canonical_sha256(manifest)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def _fold_for(target: str, stage: str):
    matches = [
        fold
        for fold in rolling_fold_definitions()
        if fold.target == target and fold.fold_id.endswith(f"-{stage}")
    ]
    if len(matches) != 1:
        raise ValueError(f"missing frozen fold definition: {target}/{stage}")
    return matches[0]


def _load_signed_history(
    artifact_root: Path,
    candidate_id: str,
    *,
    root: Path,
    surface_decision: Mapping[str, Any] | Path,
) -> pd.DataFrame:
    labels = _current_training_labels(Path(root))
    rows: list[pd.DataFrame] = []
    for stage in ("F1", "F2", "F3"):
        for target in TARGET_COLS:
            fold = _fold_for(target, stage)
            _, valid_mask = fold_masks(labels, fold)
            expected_keys = pd.DataFrame(
                {
                    "target": target,
                    "fold_id": fold.fold_id,
                    "forecast_kst_dtm": labels.loc[
                        valid_mask, "forecast_kst_dtm"
                    ].to_numpy(),
                }
            )
            rows.append(
                load_v9_fold_artifact(
                    artifact_root,
                    candidate_id,
                    target,
                    stage,
                    root=Path(root),
                    expected_keys=expected_keys,
                    surface_decision=surface_decision,
                )
            )
    history = pd.concat(rows, ignore_index=True)
    return _validate_portfolio_rows(history, f"signed {candidate_id} history")


def _candidate_history_policy(
    rows: pd.DataFrame,
    *,
    candidate_id: str,
    candidate_run_id: str,
    parent_candidate_id: str,
    parent_run_id: str,
    policy: str,
    evidence: Mapping[str, Any],
) -> CandidateHistoryPolicy:
    payload = dict(evidence)
    config_sha256 = canonical_sha256(payload)
    return CandidateHistoryPolicy(
        rows=_validate_portfolio_rows(rows, "resolved candidate history"),
        candidate_id=candidate_id,
        candidate_run_id=candidate_run_id,
        parent_candidate_id=parent_candidate_id,
        parent_run_id=parent_run_id,
        policy=policy,
        evidence=MappingProxyType(payload),
        config_sha256=config_sha256,
    )


def _path_has_entry(path: Path) -> bool:
    return os.path.lexists(Path(path))


def _assert_c6_source_path(path: Path, source_root: Path) -> None:
    current = Path(path).absolute()
    source_root = Path(source_root).absolute()
    while True:
        if current.is_symlink():
            raise ValueError("C6 evidence path contains a symbolic link")
        if current == source_root:
            return
        if current.parent == current or not current.is_relative_to(source_root):
            raise ValueError("C6 evidence path is outside its canonical artifact root")
        current = current.parent


def _read_c6_evidence(path: Path, label: str, source_root: Path) -> dict[str, Any]:
    _assert_c6_source_path(path, source_root)
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label} evidence") from error
    if (
        not isinstance(payload, dict)
        or payload.get("config_sha256") != canonical_sha256(payload)
    ):
        raise ValueError(f"{label} evidence self-hash is invalid")
    return payload


def _load_strict_actual_c6_f3(
    authorization: Any,
    *,
    root: Path,
    artifact_root: Path,
    c6_output_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    import mos_gbdt_v9 as mos
    import train_gbdt_v9 as trainer
    from features_gbdt_v2 import build_feature_bundle
    from features_gbdt_v9 import (
        build_v9_bundle,
        materialize_v9_candidate_target_schema,
    )
    from gbdt_v9 import load_v9_mos_contract

    gate = trainer._load_training_gate(root)
    parent_candidate = gate.catalog.by_id(authorization.selected_parent_id)
    native_schema = {
        target: materialize_v9_candidate_target_schema(
            gate.final_schema, "C0", target
        )
        for target in TARGET_COLS
    }
    native = trainer._prepare_native_v9_bundle(
        build_feature_bundle(root / "open"), native_schema
    )
    parent_bundle = build_v9_bundle(
        native,
        parent_candidate,
        trainer._load_external_source_frames(root),
        gate.source_manifest,
    )
    mos_contract = load_v9_mos_contract(
        root / "configs/gbdt_v9_mos_contract.json"
    )
    fitted = {
        target: mos.load_mos_artifact(
            c6_output_root / "mos_artifacts" / _fold_for(target, "F3").fold_id / target
        )
        for target in TARGET_COLS
    }
    augmented = mos.augment_with_mos(
        parent_bundle,
        fitted,
        mos_contract,
        c6_authorization=authorization,
    )
    c6 = gate.catalog.by_id("C6")
    folds = []
    for target in TARGET_COLS:
        fold = _fold_for(target, "F3")
        directory = artifact_root / f"gbdt_v9_{c6.run_id}" / fold.fold_id / target
        folds.append(
            trainer.FoldArtifact(
                candidate_id="C6",
                run_id=c6.run_id,
                fold_id=fold.fold_id,
                target=target,
                artifact_dir=directory,
                prediction_path=directory / "prediction.parquet",
                signature_path=directory / "artifact_signature.json",
            )
        )
    artifact = trainer.CandidateArtifact("C6", c6.run_id, tuple(folds))
    return trainer._load_actual_c6_f3(
        artifact, augmented, authorization, root=root
    )


def _load_strict_persisted_c6_ablation(
    c6_output_root: Path,
    *,
    root: Path,
    authorization: Any,
    parent_f3: pd.DataFrame,
    primary_f3: pd.DataFrame,
    actual_c6_identity: Mapping[str, Any],
    descriptive_ablation: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    import train_gbdt_v9 as trainer

    artifact_root = Path(c6_output_root).parent.absolute()
    directory = c6_output_root / "gbdt_v9_c6_availability_ablated"
    _assert_c6_source_path(directory, artifact_root)
    signature_path = directory / "signature.json"
    prediction_path = directory / "prediction.parquet"
    expected_files = {
        "signature.json",
        "prediction.parquet",
        *{f"model/{target}.txt" for target in TARGET_COLS},
    }
    try:
        actual_files = {
            path.relative_to(directory).as_posix()
            for path in directory.rglob("*")
            if path.is_file()
        }
    except OSError as error:
        raise ValueError("invalid persisted C6 ablation artifact") from error
    if actual_files != expected_files:
        raise ValueError("persisted C6 ablation files are missing or extra")
    for relative in expected_files:
        _assert_c6_source_path(directory / relative, artifact_root)
    signature = _read_c6_evidence(
        signature_path, "persisted C6 ablation signature", artifact_root
    )
    signature_fields = {
        "version",
        "variant",
        "authorization_sha256",
        "selected_parent_id",
        "actual_c6_identity_sha256",
        "contract_sha256",
        "catalog_sha256",
        "final_candidate_schema_sha256",
        "removed_columns",
        "selected_columns",
        "prediction_sha256",
        "model_sha256",
        "config_sha256",
    }
    gate = trainer._load_training_gate(Path(root))
    removed = signature.get("removed_columns")
    selected = signature.get("selected_columns")
    model_hashes = signature.get("model_sha256")
    if (
        set(signature) != signature_fields
        or signature.get("version") != "gbdt_v9_c6_ablation_variant_v1"
        or signature.get("variant") != "availability_ablated"
        or signature.get("authorization_sha256")
        != authorization.authorization_sha256
        or signature.get("selected_parent_id")
        != authorization.selected_parent_id
        or signature.get("actual_c6_identity_sha256")
        != actual_c6_identity.get("config_sha256")
        or signature.get("contract_sha256") != gate.contract.config_sha256
        or signature.get("catalog_sha256") != gate.catalog.config_sha256
        or signature.get("final_candidate_schema_sha256")
        != gate.final_schema["config_sha256"]
        or not isinstance(removed, Mapping)
        or set(removed) != set(TARGET_COLS)
        or {
            target: list(removed[target])
            for target in TARGET_COLS
        }
        != descriptive_ablation.get("removed_columns_by_target")
        or not isinstance(selected, Mapping)
        or set(selected) != set(TARGET_COLS)
        or any(
            not isinstance(selected[target], list)
            or not selected[target]
            or len(selected[target]) != len(set(selected[target]))
            or set(selected[target]).intersection(removed[target])
            for target in TARGET_COLS
        )
        or not isinstance(model_hashes, Mapping)
        or set(model_hashes) != set(TARGET_COLS)
    ):
        raise ValueError("persisted C6 ablation signature identity is invalid")
    if signature.get("prediction_sha256") != file_sha256(prediction_path):
        raise ValueError("persisted C6 ablation prediction hash mismatch")
    for target in TARGET_COLS:
        if model_hashes[target] != file_sha256(
            directory / "model" / f"{target}.txt"
        ):
            raise ValueError("persisted C6 ablation model hash mismatch")
    try:
        ablated = pd.read_parquet(prediction_path)
    except (OSError, ValueError) as error:
        raise ValueError("invalid persisted C6 ablation predictions") from error
    ablated = _validate_portfolio_rows(
        ablated, "persisted C6 availability ablation"
    )
    parent = _validate_portfolio_rows(parent_f3, "matched parent F3")
    primary = _validate_portfolio_rows(primary_f3, "strict actual C6 F3")
    if (
        set(_stage_values(ablated)) != {"F3"}
        or set(ablated.get("candidate_id", pd.Series(dtype=str)).astype(str))
        != {"C6"}
        or not ablated.loc[:, OOF_KEYS].equals(parent.loc[:, OOF_KEYS])
        or not primary.loc[:, OOF_KEYS].equals(parent.loc[:, OOF_KEYS])
        or not np.array_equal(
            ablated["actual"].to_numpy(dtype=float),
            parent["actual"].to_numpy(dtype=float),
        )
        or not np.array_equal(
            primary["actual"].to_numpy(dtype=float),
            parent["actual"].to_numpy(dtype=float),
        )
    ):
        raise ValueError("persisted C6 ablation keys/actuals are not canonical")
    try:
        signed_parent = trainer._load_signed_parent_f3(authorization)
        signed_parent_rows = _validate_portfolio_rows(
            signed_parent, "signed matched parent F3"
        )
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError("signed parent evidence for C6 ablation is invalid") from error
    if (
        set(
            signed_parent_rows.get(
                "candidate_id", pd.Series(dtype=str)
            ).astype(str)
        )
        != {authorization.selected_parent_id}
        or not signed_parent_rows.loc[:, OOF_KEYS].equals(parent.loc[:, OOF_KEYS])
        or not np.array_equal(
            signed_parent_rows["actual"].to_numpy(dtype=float),
            parent["actual"].to_numpy(dtype=float),
        )
        or not np.array_equal(
            signed_parent_rows["prediction"].to_numpy(dtype=float),
            parent["prediction"].to_numpy(dtype=float),
        )
    ):
        raise ValueError("signed parent evidence differs from matched C6 parent")
    recomputed = trainer.classify_mos_availability_ablation_evidence(
        signed_parent,
        primary,
        ablated,
        gate.contract,
    )
    for field, value in recomputed.items():
        if descriptive_ablation.get(field) != value:
            raise ValueError(
                "persisted C6 ablation metrics/gates differ from recomputation"
            )
    if descriptive_ablation.get("ablated_signature_sha256") != signature.get(
        "config_sha256"
    ):
        raise ValueError("C6 ablation JSON claims a different persisted signature")
    return recomputed, signature


def _validate_c6_policy_evidence(
    pipeline: Mapping[str, Any],
    ablation: Mapping[str, Any],
    identity: Mapping[str, Any],
    authorization: Any,
    selected_parent_id: str,
    recomputed_ablation: Mapping[str, Any],
    ablated_signature: Mapping[str, Any],
) -> bool:
    pipeline_fields = {
        "version",
        "candidate_id",
        "run_id",
        "fold_artifacts",
        "authorization_sha256",
        "selected_parent_id",
        "fit_ledger",
        "availability_ablation_sha256",
        "config_sha256",
    }
    ablation_fields = {
        "status",
        "promotion_eligible",
        "gates",
        "primary_vs_parent",
        "ablated_vs_parent",
        "ablated_vs_primary",
        "target_stability",
        "authorization_sha256",
        "removed_columns",
        "removed_columns_by_target",
        "primary_signature_sha256",
        "ablated_signature_sha256",
        "config_sha256",
    }
    if (
        set(pipeline) != pipeline_fields
        or pipeline.get("version") != "gbdt_v9_c6_pipeline_v1"
        or pipeline.get("candidate_id") != "C6"
        or pipeline.get("run_id") != "v9_lgb_full_mos"
        or pipeline.get("fold_artifacts") != len(TARGET_COLS)
        or pipeline.get("selected_parent_id") != selected_parent_id
        or pipeline.get("authorization_sha256")
        != authorization.authorization_sha256
        or set(ablation) != ablation_fields
        or ablation.get("authorization_sha256")
        != authorization.authorization_sha256
        or pipeline.get("availability_ablation_sha256")
        != ablation.get("config_sha256")
        or ablation.get("primary_signature_sha256")
        != identity.get("config_sha256")
        or identity.get("config_sha256") != canonical_sha256(identity)
        or identity.get("authorization_sha256")
        != authorization.authorization_sha256
        or identity.get("selected_parent_id") != selected_parent_id
        or identity.get("candidate_id") != "C6"
        or identity.get("run_id") != "v9_lgb_full_mos"
        or set(identity.get("artifacts", {})) != set(TARGET_COLS)
    ):
        raise ValueError("C6 pipeline/ablation/actual identity evidence differs")
    gates = recomputed_ablation.get("gates")
    eligible = recomputed_ablation.get("promotion_eligible")
    if (
        not isinstance(gates, Mapping)
        or set(gates) != {"score", "worst_target", "volume", "gate_behavior"}
        or any(type(value) is not bool for value in gates.values())
        or type(eligible) is not bool
        or bool(eligible) != all(gates.values())
        or recomputed_ablation.get("status")
        != ("PASS_STABLE" if eligible else "PERIOD_IDENTITY_DEPENDENT")
        or set(recomputed_ablation.get("target_stability", {})) != set(TARGET_COLS)
        or set(ablation.get("removed_columns_by_target", {})) != set(TARGET_COLS)
        or ablation.get("ablated_signature_sha256")
        != ablated_signature.get("config_sha256")
    ):
        raise ValueError("C6 availability-ablation promotion evidence is invalid")
    return bool(eligible)


def resolve_c6_candidate_history(
    parent_history: pd.DataFrame,
    *,
    selected_parent_id: str,
    selected_parent_run_id: str,
    selection_path: Path,
    surface_decision_path: Path,
    root: Path,
    artifact_root: Path,
) -> CandidateHistoryPolicy:
    root = Path(root).absolute()
    artifact_root = Path(artifact_root).absolute()
    parent = _validate_portfolio_rows(parent_history, "selected parent history")
    c6_artifact_root = artifact_root / "gbdt_v9_v9_lgb_full_mos"
    c6_output_root = artifact_root / "gbdt_v9_c6_mos"
    signals = (
        _path_has_entry(c6_artifact_root),
        _path_has_entry(c6_output_root),
    )
    if not any(signals):
        return _candidate_history_policy(
            parent,
            candidate_id=selected_parent_id,
            candidate_run_id=selected_parent_run_id,
            parent_candidate_id=selected_parent_id,
            parent_run_id=selected_parent_run_id,
            policy="MATCHED_PARENT_NO_C6_ARTIFACT",
            evidence={"c6_branch_state": "NOT_MATERIALIZED"},
        )
    if not all(signals) or selected_parent_id not in {"C4", "C5"}:
        raise ValueError("partial C6 evidence cannot authorize composition")
    _assert_c6_source_path(c6_artifact_root, artifact_root)
    _assert_c6_source_path(c6_output_root, artifact_root)
    pipeline = _read_c6_evidence(
        c6_output_root / "gbdt_v9_c6_pipeline.json",
        "C6 pipeline",
        artifact_root,
    )
    ablation = _read_c6_evidence(
        c6_output_root / "gbdt_v9_c6_availability_ablation.json",
        "C6 availability ablation",
        artifact_root,
    )
    authorization = authorize_c6(
        Path(selection_path),
        root=root,
        artifact_root=artifact_root,
        surface_decision=Path(surface_decision_path),
    )
    if authorization.selected_parent_id != selected_parent_id:
        raise ValueError("C6 authorization differs from the selected parent")
    c6_f3, identity = _load_strict_actual_c6_f3(
        authorization,
        root=root,
        artifact_root=artifact_root,
        c6_output_root=c6_output_root,
    )
    c6_f3 = _validate_portfolio_rows(c6_f3, "strict actual C6 F3")
    parent_f3 = parent.loc[_stage_values(parent).eq("F3")].reset_index(drop=True)
    if (
        set(_stage_values(c6_f3)) != {"F3"}
        or set(c6_f3["target"]) != set(TARGET_COLS)
        or not c6_f3.loc[:, OOF_KEYS].equals(parent_f3.loc[:, OOF_KEYS])
        or not np.array_equal(
            c6_f3["actual"].to_numpy(dtype=float),
            parent_f3["actual"].to_numpy(dtype=float),
        )
    ):
        raise ValueError("actual C6 F3 keys/actuals differ from the matched parent")
    recomputed_ablation, ablated_signature = (
        _load_strict_persisted_c6_ablation(
            c6_output_root,
            root=root,
            authorization=authorization,
            parent_f3=parent_f3,
            primary_f3=c6_f3,
            actual_c6_identity=identity,
            descriptive_ablation=ablation,
        )
    )
    eligible = _validate_c6_policy_evidence(
        pipeline,
        ablation,
        identity,
        authorization,
        selected_parent_id,
        recomputed_ablation,
        ablated_signature,
    )
    evidence = {
        "c6_branch_state": "PROMOTION_ELIGIBLE" if eligible else "ABLATION_INELIGIBLE",
        "c6_authorization_sha256": authorization.authorization_sha256,
        "c6_pipeline_sha256": pipeline["config_sha256"],
        "availability_ablation_sha256": ablation["config_sha256"],
        "actual_c6_f3_identity_sha256": identity["config_sha256"],
        "ablated_signature_sha256": ablated_signature["config_sha256"],
        "ablated_prediction_sha256": ablated_signature["prediction_sha256"],
        "ablated_model_hashes_sha256": canonical_sha256(
            {"model_sha256": ablated_signature["model_sha256"]}
        ),
    }
    if not eligible:
        return _candidate_history_policy(
            parent,
            candidate_id=selected_parent_id,
            candidate_run_id=selected_parent_run_id,
            parent_candidate_id=selected_parent_id,
            parent_run_id=selected_parent_run_id,
            policy="MATCHED_PARENT_C6_ABLATION_INELIGIBLE",
            evidence=evidence,
        )
    combined = pd.concat(
        [parent.loc[~_stage_values(parent).eq("F3")], c6_f3],
        ignore_index=True,
    )
    return _candidate_history_policy(
        combined,
        candidate_id="C6",
        candidate_run_id="v9_lgb_full_mos",
        parent_candidate_id=selected_parent_id,
        parent_run_id=selected_parent_run_id,
        policy="C6_F3_WITH_MATCHED_PARENT_F1_F2",
        evidence=evidence,
    )


def _path_from_root(path: Path, root: Path) -> Path:
    supplied = Path(path)
    return supplied if supplied.is_absolute() else Path(root) / supplied


def compose_signed_portfolio(
    selection_path: Path,
    report_dir: Path,
    *,
    root: Path = Path("."),
    artifact_root: Path = Path("reports/artifacts"),
) -> dict[str, Any]:
    root = Path(root).absolute()
    selection_path = _path_from_root(Path(selection_path), root)
    report_dir = _path_from_root(Path(report_dir), root)
    artifact_root = _path_from_root(Path(artifact_root), root)
    if report_dir.absolute() != (root / "reports/analysis_runs").absolute():
        raise ValueError(
            "V9 portfolio report directory must be reports/analysis_runs"
        )
    surface_decision_path = report_dir / "gbdt_v9_surface_decision.json"
    f2_selection, f3_selection, _stage_access, selection_payload = (
        load_forward_selection(
            selection_path,
            root=root,
            artifact_root=artifact_root,
            surface_decision=surface_decision_path,
        )
    )
    if (
        f2_selection.selected_candidate_id != f3_selection.selected_candidate_id
        or f2_selection.selected_run_id != f3_selection.selected_run_id
    ):
        raise ValueError("signed F2/F3 selection lineage differs")
    surface_decision = _decision_payload(surface_decision_path)
    control_candidate_id = str(surface_decision.get("selected_candidate_id", ""))
    control_run_id = str(surface_decision.get("selected_run_id", ""))
    expected_controls = {
        "C0": "v9_lgb_native_replay",
        "C1": "v9_lgb_official_only_control",
    }
    if expected_controls.get(control_candidate_id) != control_run_id:
        raise ValueError("surface control identity is not frozen")

    parent_lgb = _load_signed_history(
        artifact_root,
        f3_selection.selected_candidate_id,
        root=root,
        surface_decision=surface_decision_path,
    )
    control_lgb = _load_signed_history(
        artifact_root,
        control_candidate_id,
        root=root,
        surface_decision=surface_decision_path,
    )
    candidate_policy = resolve_c6_candidate_history(
        parent_lgb,
        selected_parent_id=f3_selection.selected_candidate_id,
        selected_parent_run_id=f3_selection.selected_run_id,
        selection_path=selection_path,
        surface_decision_path=surface_decision_path,
        root=root,
        artifact_root=artifact_root,
    )
    candidate_lgb = candidate_policy.rows
    if (
        not candidate_lgb.loc[:, OOF_KEYS].equals(control_lgb.loc[:, OOF_KEYS])
        or not np.array_equal(
            candidate_lgb["actual"].to_numpy(dtype=float),
            control_lgb["actual"].to_numpy(dtype=float),
        )
    ):
        raise ValueError("selected candidate/control signed histories do not match")

    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json")
    portfolio_contract = load_v9_portfolio_contract(
        root / "configs/gbdt_v9_portfolio_contract.json"
    )
    components = load_frozen_portfolio_components(portfolio_contract)
    incumbent = components.oof_by_run[portfolio_contract.incumbent_lgb_run_id]
    anchor = replace_lgb_slot_oof(components, incumbent, portfolio_contract)
    candidate = replace_lgb_slot_oof(
        components, candidate_lgb, portfolio_contract
    )
    control = replace_lgb_slot_oof(components, control_lgb, portfolio_contract)
    candidate_lineage = {
        "version": "gbdt_v9_composition_candidate_lineage_v1",
        "policy": candidate_policy.policy,
        "candidate_id": candidate_policy.candidate_id,
        "candidate_run_id": candidate_policy.candidate_run_id,
        "parent_candidate_id": candidate_policy.parent_candidate_id,
        "parent_run_id": candidate_policy.parent_run_id,
        "selection_config_sha256": selection_payload["config_sha256"],
        "c6_evidence": dict(candidate_policy.evidence),
        "c6_policy_sha256": candidate_policy.config_sha256,
    }
    candidate_lineage_sha256 = canonical_sha256(candidate_lineage)
    candidate["selected_candidate_id"] = candidate_policy.candidate_id
    candidate["selected_candidate_run_id"] = candidate_policy.candidate_run_id
    candidate["selected_parent_id"] = candidate_policy.parent_candidate_id
    candidate["selected_parent_run_id"] = candidate_policy.parent_run_id
    candidate["candidate_policy"] = candidate_policy.policy
    candidate["candidate_lineage_sha256"] = candidate_lineage_sha256
    for field, value in candidate_policy.evidence.items():
        candidate[f"lineage_{field}"] = value
    candidate["prediction_source_candidate_id"] = np.where(
        _stage_values(candidate).eq("F3")
        if candidate_policy.candidate_id == "C6"
        else pd.Series(False, index=candidate.index),
        "C6",
        candidate_policy.parent_candidate_id,
    )
    candidate["selected_control_id"] = control_candidate_id
    candidate["selected_control_run_id"] = control_run_id
    candidate["selected_control_lgb_prediction"] = control_lgb[
        "prediction"
    ].to_numpy(dtype=float)
    candidate["selected_control_portfolio_prediction"] = control[
        "prediction"
    ].to_numpy(dtype=float)
    decision = evaluate_composition_gate(
        anchor, candidate, candidate_lgb, control_lgb, contract
    )
    decision.update(
        {
            "selection_path": selection_path.relative_to(root).as_posix(),
            "selection_file_sha256": file_sha256(selection_path),
            "selection_config_sha256": selection_payload["config_sha256"],
            "selected_candidate_id": candidate_policy.candidate_id,
            "selected_candidate_run_id": candidate_policy.candidate_run_id,
            "selected_parent_id": candidate_policy.parent_candidate_id,
            "selected_parent_run_id": candidate_policy.parent_run_id,
            "candidate_policy": candidate_policy.policy,
            "candidate_lineage": candidate_lineage,
            "candidate_lineage_sha256": candidate_lineage_sha256,
            "selected_control_id": control_candidate_id,
            "selected_control_run_id": control_run_id,
            "legacy_manifest_sha256": components.legacy_manifest_sha256,
        }
    )
    row_path = root / LOCAL_PORTFOLIO_ROWS_RELATIVE
    summary_path = report_dir / PORTFOLIO_SUMMARY_NAME
    write_portfolio_evidence(
        candidate,
        decision,
        row_path,
        summary_path,
        root=root,
        report_dir=report_dir,
    )
    return decision


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compose the signed V9 candidate into the frozen V3 LGB slot"
    )
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--artifact-root", type=Path, default=Path("reports/artifacts")
    )
    args = parser.parse_args(argv)
    decision = compose_signed_portfolio(
        args.selection,
        args.report_dir,
        root=args.root,
        artifact_root=args.artifact_root,
    )
    print(
        json.dumps(
            {
                "status": decision["status"],
                "selected_candidate_id": decision["selected_candidate_id"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CandidateHistoryPolicy",
    "LegacyArtifactIdentity",
    "LegacyPortfolioManifest",
    "PortfolioComponents",
    "compose_signed_portfolio",
    "evaluate_composition_gate",
    "evaluate_portfolio_gate",
    "load_legacy_portfolio_manifest",
    "load_frozen_portfolio_components",
    "main",
    "replace_lgb_slot_oof",
    "replace_lgb_slot_test",
    "resolve_c6_candidate_history",
    "write_portfolio_evidence",
]
