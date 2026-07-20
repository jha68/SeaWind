from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence


RUN_ID_PATTERN = re.compile(r"^[a-z0-9_]+$")
FOLDS = ("F1", "F2", "F3")
TARGET = "kpx_group_1"
CONFIG_DIR = Path("configs")


class V92TeacherBlindViolation(PermissionError):
    pass


class V92StageAccessError(PermissionError):
    pass


@dataclass(frozen=True)
class V92Contract:
    version: str
    primary_targets: tuple[str, ...]
    fold_schema: str
    fold_schema_fingerprint: str
    baseline_seed: int
    confirm_seed: int
    lambda_grid: tuple[float, ...]
    tie_atol: float
    external_allowlist_hash: str
    external_schema_hash: str
    mos_contract_hash: str
    feature_counts: Mapping[str, int]
    chronology: Mapping[str, str]
    replay_gate: Mapping[str, float]
    f1_opening_gate: Mapping[str, Any]
    compatibility_gate: Mapping[str, float]
    bootstrap: Mapping[str, Any]
    budgets: Mapping[str, int]
    result_states: Mapping[str, tuple[str, ...]]
    submission_authorized_default: bool
    config_sha256: str

    @property
    def generation_fit_budget(self) -> int:
        return int(self.budgets["generation_outer_fits"])

    @property
    def mos_rebuild_fit_budget(self) -> int:
        return int(self.budgets["mos_auxiliary_rebuild_fits"])


@dataclass(frozen=True)
class V92Candidate:
    run_id: str
    family: str
    package: str
    seed: int
    conditional: bool
    allowed_folds: tuple[str, ...]


@dataclass(frozen=True)
class FamilySpec:
    family: str
    incumbent_run_id: str
    feature_family: str
    objective: str
    weight_kind: str
    alpha: float
    max_estimators: int
    learning_rate: float
    regularization_profile: str
    clip_policy: str
    portfolio_weight: float
    native_feature_hash: str
    native_feature_count: int
    oof_path: str
    config_path: str
    schema_path: str
    model_path: str


@dataclass(frozen=True)
class PortfolioContract:
    version: str
    anchor_run_id: str
    anchor_oof_path: str
    target: str
    family_weights: Mapping[str, float]
    lambda_grid: tuple[float, ...]
    simultaneous_replacement_allowed: bool
    renormalization_allowed: bool
    config_sha256: str


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    canonical = {key: value for key, value in payload.items() if key != "config_sha256"}
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label}: {path}") from error
    if type(payload) is not dict:
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _exact_keys(payload: Mapping[str, Any], expected: set[str], label: str) -> None:
    unknown = sorted(set(payload) - expected)
    missing = sorted(expected - set(payload))
    if unknown:
        raise ValueError(f"{label} contains unknown keys: {unknown}")
    if missing:
        raise ValueError(f"{label} is missing keys: {missing}")


def _self_hash(payload: Mapping[str, Any], label: str) -> None:
    supplied = payload.get("config_sha256")
    if type(supplied) is not str or supplied != canonical_sha256(payload):
        raise ValueError(f"{label} canonical SHA-256 mismatch")


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    frozen: dict[str, Any] = {}
    for key, item in value.items():
        if type(item) is dict:
            frozen[key] = _freeze_mapping(item)
        elif type(item) is list:
            frozen[key] = tuple(item)
        else:
            frozen[key] = item
    return MappingProxyType(frozen)


def load_v92_contract(path: Path) -> V92Contract:
    payload = _read_json(path, "V9.2 contract")
    expected = {
        "version", "primary_targets", "fold_schema", "fold_schema_fingerprint",
        "baseline_seed", "confirm_seed", "lambda_grid", "tie_atol",
        "external_allowlist_hash", "external_schema_hash", "mos_contract_hash",
        "feature_counts", "chronology", "replay_gate", "f1_opening_gate",
        "compatibility_gate", "bootstrap", "budgets", "result_states",
        "submission_authorized_default", "config_sha256",
    }
    _exact_keys(payload, expected, "V9.2 contract")
    _self_hash(payload, "V9.2 contract")
    if payload["primary_targets"] != [TARGET]:
        raise ValueError("V9.2 primary scope must be exactly G1")
    if payload["fold_schema"] != "rolling_3fold_v3_frozen":
        raise ValueError("V9.2 fold schema mismatch")
    if payload["chronology"] != {
        "F1": "freeze_family_lambda_only",
        "F2": "compare_c5_c6_with_f1_lambda",
        "F3": "accept_reject_family_package_with_f1_lambda",
    }:
        raise ValueError("V9.2 chronology is not frozen")
    if payload["lambda_grid"] != [0.25, 0.5, 1.0]:
        raise ValueError("V9.2 lambda grid mismatch")
    if payload["feature_counts"] != {"C5": 142, "C6": 148, "MOS": 6}:
        raise ValueError("V9.2 feature-count contract mismatch")
    if payload["budgets"] != {
        "executed_run_ids": 7,
        "generation_outer_fits": 17,
        "mos_auxiliary_rebuild_fits": 20,
        "seed137_unique_run_ids": 1,
        "seed137_completed_fits": 2,
    }:
        raise ValueError("V9.2 execution budgets mismatch")
    return V92Contract(
        version=str(payload["version"]),
        primary_targets=tuple(payload["primary_targets"]),
        fold_schema=str(payload["fold_schema"]),
        fold_schema_fingerprint=str(payload["fold_schema_fingerprint"]),
        baseline_seed=int(payload["baseline_seed"]),
        confirm_seed=int(payload["confirm_seed"]),
        lambda_grid=tuple(map(float, payload["lambda_grid"])),
        tie_atol=float(payload["tie_atol"]),
        external_allowlist_hash=str(payload["external_allowlist_hash"]),
        external_schema_hash=str(payload["external_schema_hash"]),
        mos_contract_hash=str(payload["mos_contract_hash"]),
        feature_counts=_freeze_mapping(payload["feature_counts"]),
        chronology=_freeze_mapping(payload["chronology"]),
        replay_gate=_freeze_mapping(payload["replay_gate"]),
        f1_opening_gate=_freeze_mapping(payload["f1_opening_gate"]),
        compatibility_gate=_freeze_mapping(payload["compatibility_gate"]),
        bootstrap=_freeze_mapping(payload["bootstrap"]),
        budgets=_freeze_mapping(payload["budgets"]),
        result_states=MappingProxyType({key: tuple(value) for key, value in payload["result_states"].items()}),
        submission_authorized_default=bool(payload["submission_authorized_default"]),
        config_sha256=str(payload["config_sha256"]),
    )


def load_v92_catalog(path: Path, contract: V92Contract) -> tuple[V92Candidate, ...]:
    if not isinstance(contract, V92Contract):
        raise TypeError("contract must be a loaded V92Contract")
    payload = _read_json(path, "V9.2 candidate catalog")
    _exact_keys(payload, {"version", "candidates", "config_sha256"}, "V9.2 candidate catalog")
    _self_hash(payload, "V9.2 candidate catalog")
    rows = payload["candidates"]
    if type(rows) is not list or len(rows) != 10:
        raise ValueError("V9.2 catalog must contain ten frozen IDs")
    candidates: list[V92Candidate] = []
    for index, row in enumerate(rows):
        if type(row) is not dict:
            raise ValueError(f"V9.2 candidate {index} must be an object")
        _exact_keys(row, {"run_id", "family", "package", "seed", "conditional", "allowed_folds"}, f"V9.2 candidate {index}")
        run_id = str(row["run_id"])
        if RUN_ID_PATTERN.fullmatch(run_id) is None:
            raise ValueError("V9.2 run ID must be path-free lowercase")
        family = str(row["family"])
        package = str(row["package"])
        seed = int(row["seed"])
        folds = tuple(map(str, row["allowed_folds"]))
        if family not in {"catboost", "xgboost"} or package not in {"Native", "C5", "C6"}:
            raise ValueError("V9.2 candidate family/package mismatch")
        if seed not in {contract.baseline_seed, contract.confirm_seed}:
            raise ValueError("V9.2 candidate seed mismatch")
        if not folds or any(fold not in FOLDS for fold in folds):
            raise ValueError("V9.2 candidate fold scope mismatch")
        candidates.append(V92Candidate(run_id, family, package, seed, bool(row["conditional"]), folds))
    if len({row.run_id for row in candidates}) != len(candidates):
        raise ValueError("V9.2 catalog run IDs must be unique")
    return tuple(candidates)


def load_family_manifest(path: Path, contract: V92Contract) -> Mapping[str, FamilySpec]:
    payload = _read_json(path, "V9.2 family manifest")
    _exact_keys(payload, {"version", "families", "config_sha256"}, "V9.2 family manifest")
    _self_hash(payload, "V9.2 family manifest")
    families = payload["families"]
    if type(families) is not dict or set(families) != {"catboost", "xgboost"}:
        raise ValueError("V9.2 family manifest scope mismatch")
    expected_keys = {
        "incumbent_run_id", "feature_family", "objective", "weight_kind", "alpha",
        "max_estimators", "learning_rate", "regularization_profile", "clip_policy",
        "portfolio_weight", "native_feature_hash", "native_feature_count", "oof_path",
        "config_path", "schema_path", "model_path",
    }
    result: dict[str, FamilySpec] = {}
    for family, row in families.items():
        if type(row) is not dict:
            raise ValueError("V9.2 family row must be an object")
        _exact_keys(row, expected_keys, f"V9.2 {family} family")
        result[family] = FamilySpec(family=family, **row)
    if result["catboost"].portfolio_weight != 0.7 or result["xgboost"].portfolio_weight != 0.1:
        raise ValueError("V9.2 family slot weights mismatch")
    if any(spec.alpha != 2.25 for spec in result.values()):
        raise ValueError("V9.2 generation alpha mismatch")
    if contract.primary_targets != (TARGET,):
        raise ValueError("V9.2 contract/manifest target mismatch")
    return MappingProxyType(result)


def load_portfolio_contract(path: Path, contract: V92Contract) -> PortfolioContract:
    payload = _read_json(path, "V9.2 portfolio contract")
    expected = {"version", "anchor_run_id", "anchor_oof_path", "target", "family_weights", "lambda_grid", "simultaneous_replacement_allowed", "renormalization_allowed", "config_sha256"}
    _exact_keys(payload, expected, "V9.2 portfolio contract")
    _self_hash(payload, "V9.2 portfolio contract")
    if payload["target"] != TARGET or payload["family_weights"] != {"catboost": 0.7, "xgboost": 0.1}:
        raise ValueError("V9.2 portfolio target/weights mismatch")
    if tuple(map(float, payload["lambda_grid"])) != contract.lambda_grid:
        raise ValueError("V9.2 portfolio lambda grid mismatch")
    if payload["simultaneous_replacement_allowed"] or payload["renormalization_allowed"]:
        raise ValueError("V9.2 portfolio mutation is forbidden")
    return PortfolioContract(
        version=str(payload["version"]),
        anchor_run_id=str(payload["anchor_run_id"]),
        anchor_oof_path=str(payload["anchor_oof_path"]),
        target=str(payload["target"]),
        family_weights=MappingProxyType({key: float(value) for key, value in payload["family_weights"].items()}),
        lambda_grid=tuple(map(float, payload["lambda_grid"])),
        simultaneous_replacement_allowed=False,
        renormalization_allowed=False,
        config_sha256=str(payload["config_sha256"]),
    )


def _artifact_manifest(checkout_root: Path) -> dict[str, Any]:
    payload = _read_json(Path(checkout_root) / CONFIG_DIR / "gbdt_v92_artifact_manifest.json", "V9.2 artifact manifest")
    _exact_keys(payload, {"version", "artifacts", "config_sha256"}, "V9.2 artifact manifest")
    _self_hash(payload, "V9.2 artifact manifest")
    return payload


def resolve_signed_artifact(checkout_root: Path, data_root: Path, logical_role: str) -> Path:
    checkout = Path(checkout_root).resolve()
    data = Path(data_root).resolve()
    manifest = _artifact_manifest(checkout)
    artifacts = manifest["artifacts"]
    if logical_role not in artifacts:
        raise KeyError(f"unknown V9.2 artifact role: {logical_role}")
    entry = artifacts[logical_role]
    if type(entry) is not dict or set(entry) != {"relative_path", "basename", "sha256"}:
        raise ValueError("V9.2 artifact manifest entry malformed")
    relative = Path(str(entry["relative_path"]))
    if relative.is_absolute() or ".." in relative.parts or relative.name != entry["basename"]:
        raise ValueError("V9.2 artifact manifest path/basename rejected")
    candidates: list[Path] = []
    for root in (data, checkout):
        candidate = root / relative
        if candidate.exists() and candidate not in candidates:
            if candidate.is_symlink() or not candidate.is_file():
                raise ValueError(f"V9.2 artifact is not a regular file: {candidate}")
            actual = file_sha256(candidate)
            if actual != entry["sha256"]:
                raise ValueError(f"V9.2 artifact hash conflict for {logical_role}: {candidate}")
            candidates.append(candidate)
    if not candidates:
        raise FileNotFoundError(f"missing signed V9.2 artifact: {logical_role}")
    data_candidate = data / relative
    return data_candidate if data_candidate in candidates else candidates[0]


def _empty_ledger() -> dict[str, Any]:
    return {
        "version": "gbdt_v92_execution_ledger_v1",
        "generation_fit_budget": 17,
        "mos_fit_budget": 20,
        "run_id_budget": 7,
        "reservations": [],
    }


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _locked_ledger(path: Path):
    lock_path = Path(f"{path}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    return handle


def reserve_fit(ledger: Path, run_id: str, fold_id: str, seed: int, *, kind: str = "generation") -> str:
    if RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ValueError("fit run ID must be path-free lowercase")
    if fold_id not in FOLDS and not fold_id.startswith("MOS-"):
        raise ValueError("fit fold ID is outside V9.2")
    if seed not in {42, 137} or kind not in {"generation", "mos"}:
        raise ValueError("fit seed/kind is outside V9.2")
    path = Path(ledger)
    lock = _locked_ledger(path)
    try:
        payload = _read_json(path, "V9.2 execution ledger") if path.exists() else _empty_ledger()
        reservations = payload["reservations"]
        identity = (run_id, fold_id, seed)
        if any((row["run_id"], row["fold_id"], row["seed"]) == identity for row in reservations):
            raise ValueError("duplicate run_id/fold_id/seed fit reservation")
        run_ids = {row["run_id"] for row in reservations if row["kind"] == "generation"}
        run_ids.add(run_id)
        if kind == "generation" and len(run_ids) > int(payload["run_id_budget"]):
            raise ValueError("V9.2 executed run-ID budget exceeded")
        if sum(row["kind"] == kind for row in reservations) + 1 > int(payload[f"{kind}_fit_budget"]):
            raise ValueError(f"V9.2 {kind} fit budget exceeded")
        if seed == 137:
            seed_run_ids = {row["run_id"] for row in reservations if row["seed"] == 137}
            seed_run_ids.add(run_id)
            if len(seed_run_ids) > 1 or sum(row["seed"] == 137 for row in reservations) + 1 > 2:
                raise ValueError("V9.2 seed-137 one-run/two-fit budget exceeded")
        reservation_id = uuid.uuid4().hex
        reservations.append({
            "reservation_id": reservation_id,
            "run_id": run_id,
            "fold_id": fold_id,
            "seed": seed,
            "kind": kind,
            "status": "RESERVED",
            "artifact_signature": None,
        })
        _atomic_json(path, payload)
        return reservation_id
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def complete_fit(ledger: Path, reservation_id: str, artifact_signature: str, *, status: str = "COMPLETED") -> None:
    if status not in {"COMPLETED", "FAILED", "DISCARDED"} or not artifact_signature:
        raise ValueError("invalid fit completion status/signature")
    path = Path(ledger)
    lock = _locked_ledger(path)
    try:
        payload = _read_json(path, "V9.2 execution ledger")
        matches = [row for row in payload["reservations"] if row["reservation_id"] == reservation_id]
        if len(matches) != 1 or matches[0]["status"] != "RESERVED":
            raise ValueError("fit reservation is missing or already completed")
        matches[0]["status"] = status
        matches[0]["artifact_signature"] = artifact_signature
        _atomic_json(path, payload)
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def audit_v92_contract(checkout_root: Path, data_root: Path) -> dict[str, Any]:
    checkout = Path(checkout_root).resolve()
    contract = load_v92_contract(checkout / CONFIG_DIR / "gbdt_v92_contract.json")
    load_v92_catalog(checkout / CONFIG_DIR / "gbdt_v92_candidate_catalog.json", contract)
    load_family_manifest(checkout / CONFIG_DIR / "gbdt_v92_family_manifest.json", contract)
    load_portfolio_contract(checkout / CONFIG_DIR / "gbdt_v92_portfolio_contract.json", contract)
    manifest = _artifact_manifest(checkout)
    resolved = {
        role: {
            "path": str(path := resolve_signed_artifact(checkout, data_root, role)),
            "sha256": file_sha256(path),
        }
        for role in sorted(manifest["artifacts"])
    }
    result: dict[str, Any] = {
        "version": "gbdt_v92_integrity_audit_v1",
        "status": "PASS",
        "teacher_blind": True,
        "primary_targets": list(contract.primary_targets),
        "checkout_root": str(checkout),
        "data_root": str(Path(data_root).resolve()),
        "contract_sha256": contract.config_sha256,
        "resolved_artifacts": resolved,
    }
    result["config_sha256"] = canonical_sha256(result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit frozen G1-only V9.2 contracts")
    parser.add_argument("command", choices=("audit",))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("/config/workspace/SeaWind"))
    parser.add_argument("--output", type=Path, default=Path("reports/analysis_runs/gbdt_v92_integrity_audit.json"))
    args = parser.parse_args(argv)
    result = audit_v92_contract(args.root, args.data_root)
    output = args.output if args.output.is_absolute() else args.root / args.output
    _atomic_json(output, result)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FamilySpec", "PortfolioContract", "V92Candidate", "V92Contract",
    "V92StageAccessError", "V92TeacherBlindViolation", "audit_v92_contract",
    "canonical_sha256", "complete_fit", "file_sha256", "load_family_manifest",
    "load_portfolio_contract", "load_v92_catalog", "load_v92_contract",
    "reserve_fit", "resolve_signed_artifact",
]
