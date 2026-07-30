"""Append-only normalized JSON registry store."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

from .contracts import (
    AttemptOutputRecord,
    AttemptRecord,
    CandidatePolicyRecord,
    CycleRecord,
    DecisionRecord,
    EvaluationBatchRecord,
    EvaluationRecord,
    ExecutionRunRecord,
    ExecutionStatus,
    HypothesisRecord,
    PredictionArtifactRecord,
    RegistryRecord,
)
from .hashing import file_sha256
from .jsonio import atomic_write_json, canonical_json_bytes, load_strict_dataclass
from .state import assert_transition

_SAFE_ID = re.compile(r"^[A-Za-z0-9_.:-]+$")

_RECORD_METADATA: dict[type[object], tuple[str, str]] = {
    CycleRecord: ("cycles", "cycle_id"),
    HypothesisRecord: ("hypotheses", "hypothesis_id"),
    ExecutionRunRecord: ("runs", "run_id"),
    AttemptRecord: ("attempts", "attempt_id"),
    PredictionArtifactRecord: ("prediction_artifacts", "artifact_id"),
    EvaluationBatchRecord: ("evaluation_batches", "evaluation_batch_id"),
    EvaluationRecord: ("evaluations", "evaluation_id"),
    CandidatePolicyRecord: ("candidate_policies", "candidate_policy_id"),
    DecisionRecord: ("decisions", "decision_id"),
}
_FOLDER_TYPES: dict[str, type[object]] = {
    folder: record_type
    for record_type, (folder, _) in _RECORD_METADATA.items()
}


def _safe_identifier(value: str) -> str:
    if not value or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"unsafe or empty registry identifier: {value!r}")
    return value


class RegistryStore:
    """Store immutable records and append-only run-state revisions."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.registry_root = self.root / "registries"

    def _metadata(self, record: RegistryRecord) -> tuple[str, str]:
        if isinstance(record, AttemptOutputRecord):
            identifier = "__".join(
                (
                    record.attempt_id,
                    record.artifact_id,
                    record.output_role.value,
                )
            )
            return "attempt_outputs", _safe_identifier(identifier)
        try:
            folder, id_field = _RECORD_METADATA[type(record)]
        except KeyError as exc:
            raise TypeError(f"unsupported registry record: {type(record)!r}") from exc
        return folder, _safe_identifier(str(getattr(record, id_field)))

    def create(self, record: RegistryRecord) -> Path:
        folder, identifier = self._metadata(record)
        if isinstance(record, ExecutionRunRecord):
            run_directory = self.registry_root / folder / identifier
            if run_directory.exists() and any(run_directory.glob("*.json")):
                raise FileExistsError(
                    f"immutable registry record already exists: {identifier}"
                )
            path = run_directory / "000000.json"
        else:
            path = self.registry_root / folder / f"{identifier}.json"
        atomic_write_json(path, asdict(record))
        return path

    def get(self, record_type: str, record_id: str) -> RegistryRecord:
        identifier = _safe_identifier(record_id)
        if record_type == "attempt_outputs":
            raise ValueError("attempt output records require their composite identifier")
        try:
            cls = _FOLDER_TYPES[record_type]
        except KeyError as exc:
            raise ValueError(f"unknown registry record type: {record_type}") from exc
        if record_type == "runs":
            revisions = sorted(
                (self.registry_root / record_type / identifier).glob("*.json")
            )
            if not revisions:
                raise FileNotFoundError(f"run registry record not found: {identifier}")
            path = revisions[-1]
        else:
            path = self.registry_root / record_type / f"{identifier}.json"
        return cast(RegistryRecord, load_strict_dataclass(path, cls))

    def transition_run(
        self,
        run_id: str,
        target: ExecutionStatus,
    ) -> ExecutionRunRecord:
        current = self.get("runs", run_id)
        if not isinstance(current, ExecutionRunRecord):
            raise TypeError(f"{run_id} is not an execution run")
        assert_transition(current.execution_status, target)
        run_directory = self.registry_root / "runs" / _safe_identifier(run_id)
        revisions = sorted(run_directory.glob("*.json"))
        next_revision = len(revisions)
        updated = replace(current, execution_status=target)
        atomic_write_json(
            run_directory / f"{next_revision:06d}.json",
            asdict(updated),
        )
        return updated

    def _manifest_entries(self) -> list[dict[str, str]]:
        entries: list[dict[str, str]] = []
        if not self.registry_root.exists():
            return entries
        for path in sorted(self.registry_root.rglob("*.json")):
            entries.append(
                {
                    "path": path.relative_to(self.root).as_posix(),
                    "file_sha256": file_sha256(path),
                }
            )
        return entries

    def root_hash(self, cycle_id: str) -> str:
        _safe_identifier(cycle_id)
        payload = {
            "cycle_id": cycle_id,
            "records": self._manifest_entries(),
        }
        return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()

    def seal_root_manifest(self, cycle_id: str) -> str:
        root_hash = self.root_hash(cycle_id)
        atomic_write_json(
            self.root / "cycle_root_manifest.json",
            {
                "cycle_id": cycle_id,
                "records": self._manifest_entries(),
                "root_hash": root_hash,
            },
        )
        return root_hash

    def validate_root_manifest(self, cycle_id: str) -> bool:
        path = self.root / "cycle_root_manifest.json"
        if not path.exists():
            raise FileNotFoundError("cycle root manifest is not sealed")
        import json

        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("cycle_id") != cycle_id:
            raise ValueError("cycle root manifest cycle_id mismatch")
        actual = self.root_hash(cycle_id)
        if manifest.get("root_hash") != actual:
            raise ValueError("cycle root manifest hash mismatch")
        return True

