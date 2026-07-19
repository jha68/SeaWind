from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from confirm_gbdt_v9 import CONFIRMATION_NAME, load_signed_task7_evidence
from evaluate_gbdt_v9 import load_forward_selection
from gbdt_v9 import V9Contract, canonical_sha256, load_v9_contract


ROOT = Path(__file__).resolve().parent
CLOSEOUT_NAME = "gbdt_v9_closeout.md"
PROVENANCE_REQUIRED_FIELDS = (
    "source_location",
    "collection_method",
    "collection_timestamp",
    "availability_issue_evidence",
    "license_terms_evidence",
    "preprocessing_code",
    "environment_lock",
    "raw_or_reconstructible_files",
    "deterministic_test_feature_hash",
)
_SOURCE_FIELDS = PROVENANCE_REQUIRED_FIELDS[:5]
_ARTIFACT_FIELDS = PROVENANCE_REQUIRED_FIELDS[5:]
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value) if not isinstance(value, (list, tuple, dict)) else False:
        return None
    return value.item() if hasattr(value, "item") else value


def _present(value: Any) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return bool(value) and all(_present(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return bool(value) and all(_present(item) for item in value)
    try:
        return not bool(pd.isna(value))
    except (TypeError, ValueError):
        return True


def _source_records(source_inventory: Any) -> list[dict[str, Any]]:
    if isinstance(source_inventory, pd.DataFrame):
        return [
            {str(key): _jsonable(value) for key, value in row.items()}
            for row in source_inventory.to_dict(orient="records")
        ]
    if isinstance(source_inventory, Mapping):
        if "sources" in source_inventory:
            sources = source_inventory["sources"]
            if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)):
                raise ValueError("provenance sources must be a sequence")
            return [dict(item) for item in sources if isinstance(item, Mapping)]
        return [dict(source_inventory)]
    if isinstance(source_inventory, Sequence) and not isinstance(
        source_inventory, (str, bytes)
    ):
        return [dict(item) for item in source_inventory if isinstance(item, Mapping)]
    raise TypeError("source_inventory must be a frame, mapping, or sequence")


def _valid_collection_timestamp(value: Any) -> bool:
    if not _present(value):
        return False
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError):
        return False
    return parsed.tzinfo is not None


def audit_submission_provenance(
    source_inventory: Any,
    artifact_manifest: Mapping[str, Any],
    contract: V9Contract,
) -> dict[str, Any]:
    """Audit every V9 submission-provenance evidence class, fail closed."""

    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a V9Contract")
    if not isinstance(artifact_manifest, Mapping):
        raise TypeError("artifact_manifest must be a mapping")
    sources = _source_records(source_inventory)
    missing: set[str] = set()
    missing_by_source: dict[str, list[str]] = {}
    if not sources:
        missing.update(_SOURCE_FIELDS)
    for index, source in enumerate(sources):
        source_id = str(source.get("source_id", f"source_{index}"))
        absent = [field for field in _SOURCE_FIELDS if not _present(source.get(field))]
        if "collection_timestamp" not in absent and not _valid_collection_timestamp(
            source.get("collection_timestamp")
        ):
            absent.append("collection_timestamp")
        if absent:
            missing.update(absent)
            missing_by_source[source_id] = sorted(set(absent))
    for field in _ARTIFACT_FIELDS:
        value = artifact_manifest.get(field)
        if not _present(value):
            missing.add(field)
    test_hash = artifact_manifest.get("deterministic_test_feature_hash")
    if _present(test_hash) and (
        not isinstance(test_hash, str) or _SHA256.fullmatch(test_hash) is None
    ):
        missing.add("deterministic_test_feature_hash")
    missing_fields = [
        field for field in PROVENANCE_REQUIRED_FIELDS if field in missing
    ]
    inventory_payload = {"sources": _jsonable(sources)}
    manifest_payload = _jsonable(dict(artifact_manifest))
    result: dict[str, Any] = {
        "version": "gbdt_v9_submission_provenance_v1",
        "status": "HOLD_PROVENANCE" if missing_fields else "PASS",
        "source_count": len(sources),
        "required_fields": list(PROVENANCE_REQUIRED_FIELDS),
        "evidence_fields": {
            field: "MISSING" if field in missing else "PASS"
            for field in PROVENANCE_REQUIRED_FIELDS
        },
        "missing_fields": missing_fields,
        "missing_by_source": missing_by_source,
        "source_inventory_sha256": canonical_sha256(inventory_payload),
        "artifact_manifest_sha256": canonical_sha256(manifest_payload),
        "contract_sha256": contract.config_sha256,
    }
    result["config_sha256"] = canonical_sha256(result)
    return result


def _status(value: Any) -> str:
    if isinstance(value, Mapping):
        return str(value.get("status", ""))
    return str(value) if value is not None else ""


def resolve_v9_terminal_state(
    evidence: Mapping[str, Any], contract: V9Contract
) -> str:
    """Resolve one and only one terminal state with frozen failure precedence."""

    if not isinstance(evidence, Mapping):
        raise TypeError("closeout evidence must be a mapping")
    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a V9Contract")
    if "RETAIN_C0_TRAINING_SURFACE" in contract.closure_states:
        raise ValueError("RETAIN_C0_TRAINING_SURFACE must remain nonterminal")
    declared = evidence.get("terminal_states")
    declared_state: str | None = None
    if declared is not None and (
        not isinstance(declared, Sequence)
        or isinstance(declared, (str, bytes))
        or len(declared) != 1
    ):
        raise ValueError("closeout evidence must not declare multiple terminal states")
    if declared is not None:
        declared_state = str(declared[0])
        if declared_state not in contract.closure_states:
            raise ValueError("declared terminal state is outside the frozen contract")

    native = _status(evidence.get("native_replay"))
    if native != "PASS":
        state = "CLOSED_NATIVE_REPLAY_FAILED"
    elif _status(evidence.get("source_fusion")) != "PASS":
        state = "CLOSED_NO_SOURCE_FUSION_GAIN"
    elif _status(evidence.get("f3_confirmation")) != "PASS":
        state = "CLOSED_NO_F3_CONFIRMATION"
    else:
        portfolio = _status(evidence.get("portfolio"))
        if portfolio != "PROMOTE_V9_LGB_SLOT":
            state = "CLOSED_NO_ENSEMBLE_GAIN"
        elif _status(evidence.get("confirmation")) != "PASS":
            state = "CLOSED_NO_F3_CONFIRMATION"
        elif _status(evidence.get("provenance")) != "PASS":
            state = "HOLD_PROVENANCE"
        else:
            state = "PROMOTE_V9_LGB_SLOT"
    if state not in contract.closure_states:
        raise ValueError("resolved terminal state is outside the frozen contract")
    if declared_state is not None and declared_state != state:
        raise ValueError("declared terminal state conflicts with resolved evidence")
    return state


def authorize_final_refit(evidence: Mapping[str, Any]) -> bool:
    """Authorize refit only; submission writing remains a separate invocation."""

    contract = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
    try:
        state = resolve_v9_terminal_state(evidence, contract)
    except (TypeError, ValueError):
        return False
    portfolio = evidence.get("portfolio")
    confirmation = evidence.get("confirmation")
    provenance = evidence.get("provenance")
    if not isinstance(portfolio, Mapping) or not isinstance(confirmation, Mapping):
        return False
    if not isinstance(provenance, Mapping):
        return False
    if any(
        item.get("config_sha256") != canonical_sha256(item)
        or item.get("contract_sha256") != contract.config_sha256
        for item in (confirmation, provenance)
    ):
        return False
    task7_hash = portfolio.get("task7_evidence_sha256")
    return bool(
        state == "PROMOTE_V9_LGB_SLOT"
        and _status(evidence.get("provenance")) == "PASS"
        and _status(confirmation) == "PASS"
        and isinstance(task7_hash, str)
        and _SHA256.fullmatch(task7_hash) is not None
        and confirmation.get("task7_evidence_sha256") == task7_hash
        and not bool(evidence.get("submission_written", False))
    )


def _atomic_text(text: str, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"V9 closeout already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_v9_closeout(evidence: Mapping[str, Any], output_path: Path) -> None:
    contract = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
    state = resolve_v9_terminal_state(evidence, contract)
    output = Path(output_path)
    if (
        output.suffix.casefold() != ".md"
        or any(
            "submit" in part.casefold() or "submission" in part.casefold()
            for part in output.parts
        )
    ):
        raise ValueError("V9 closeout must be a non-submission markdown path")
    if output.is_symlink() or output.parent.is_symlink():
        raise ValueError("V9 closeout destination contains a symbolic link")
    evidence_hash = canonical_sha256({"evidence": _jsonable(dict(evidence))})
    authorized = authorize_final_refit(evidence)
    text = "\n".join(
        [
            "# GBDT V9 Closeout",
            "",
            f"Terminal state: `{state}`",
            f"Final refit authorized: {'YES' if authorized else 'NO'}",
            "Submission written: NO",
            f"Provenance gate: {_status(evidence.get('provenance')) or 'MISSING'}",
            f"Confirmation gate: {_status(evidence.get('confirmation')) or 'MISSING'}",
            f"Evidence SHA-256: `{evidence_hash}`",
            "",
        ]
    )
    _atomic_text(text, output)


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label} JSON") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def load_v9_closeout_evidence(
    report_dir: Path, *, root: Path = Path(".")
) -> dict[str, Any]:
    root = Path(root).absolute()
    supplied = Path(report_dir)
    report_dir = (
        supplied.absolute() if supplied.is_absolute() else (root / supplied).absolute()
    )
    if report_dir != (root / "reports/analysis_runs").absolute():
        raise ValueError("closeout report directory must be reports/analysis_runs")
    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json")
    surface_path = report_dir / "gbdt_v9_surface_decision.json"
    confirmation_path = report_dir / CONFIRMATION_NAME
    inventory_path = report_dir / "gbdt_v9_source_inventory.csv"
    audit_path = report_dir / "gbdt_v9_integrity_audit.json"
    for path in (surface_path, confirmation_path, inventory_path, audit_path):
        if not path.is_file():
            raise FileNotFoundError(f"missing closeout evidence: {path}")
    surface = _read_json(surface_path, "surface decision")
    if surface.get("config_sha256") != canonical_sha256(surface):
        raise ValueError("surface decision hash mismatch")
    confirmation = _read_json(confirmation_path, "confirmation")
    if confirmation.get("config_sha256") != canonical_sha256(confirmation):
        raise ValueError("confirmation evidence hash mismatch")
    task7 = load_signed_task7_evidence(report_dir, root=root)
    if confirmation.get("task7_evidence_sha256") != task7["task7_evidence_sha256"]:
        raise ValueError("confirmation is not bound to current signed Task 7 evidence")
    inventory = pd.read_csv(inventory_path)
    artifact_manifest = _read_json(audit_path, "integrity audit")
    provenance = audit_submission_provenance(inventory, artifact_manifest, contract)
    portfolio = {
        "status": task7["decision"]["status"],
        "task7_evidence_sha256": task7["task7_evidence_sha256"],
    }
    native_status = (
        "FAIL"
        if surface.get("status") == "CLOSED_NATIVE_REPLAY_FAILED"
        else _status(surface.get("replay"))
    )
    forward_path = report_dir / "gbdt_v9_forward_selection.json"
    if native_status == "PASS":
        load_forward_selection(
            forward_path,
            root=root,
            artifact_root=root / "reports/artifacts",
            surface_decision=surface_path,
        )
        source_fusion = {"status": "PASS"}
        f3_confirmation = {"status": "PASS"}
    else:
        source_fusion = {"status": "NOT_RUN"}
        f3_confirmation = {"status": "NOT_RUN"}
    return {
        "surface": {"status": surface.get("status")},
        "native_replay": {"status": native_status},
        "source_fusion": source_fusion,
        "f3_confirmation": f3_confirmation,
        "portfolio": portfolio,
        "confirmation": confirmation,
        "provenance": provenance,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resolve and write the single terminal GBDT V9 closeout"
    )
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    evidence = load_v9_closeout_evidence(args.report_dir, root=args.root)
    root = Path(args.root).absolute()
    report_dir = (
        Path(args.report_dir).absolute()
        if Path(args.report_dir).is_absolute()
        else (root / args.report_dir).absolute()
    )
    output = report_dir / CLOSEOUT_NAME
    write_v9_closeout(evidence, output)
    state = resolve_v9_terminal_state(
        evidence,
        load_v9_contract(root / "configs/gbdt_v9_contract.json"),
    )
    print(
        json.dumps(
            {
                "terminal_state": state,
                "final_refit_authorized": authorize_final_refit(evidence),
                "submission_written": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PROVENANCE_REQUIRED_FIELDS",
    "audit_submission_provenance",
    "authorize_final_refit",
    "load_v9_closeout_evidence",
    "resolve_v9_terminal_state",
    "write_v9_closeout",
]
