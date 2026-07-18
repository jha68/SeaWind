from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load_colab_train():
    script = ROOT / "scripts" / "colab_train.py"
    spec = importlib.util.spec_from_file_location("seawind_colab_train", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_colab_launcher_makes_repository_modules_importable(monkeypatch) -> None:
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry != str(ROOT)])
    module = _load_colab_train()

    assert str(ROOT) in module.sys.path


def test_v7_source_selection_is_a_required_colab_input() -> None:
    module = _load_colab_train()

    assert Path(
        "reports/analysis_runs/gbdt_v7_external_source_selection.csv"
    ) in module.V7_REQUIRED_INPUTS


def test_g3_version_a_catalog_is_a_required_colab_input() -> None:
    module = _load_colab_train()

    assert Path("configs/gbdt_g3_version_a_catalog.json") in module.G3A_REQUIRED_INPUTS
    assert (
        Path("open/cat_g3_genw_a275_v3_models/oof_predictions.csv")
        in module.G3A_REQUIRED_INPUTS
    )
    assert (
        Path("open/xgb_g3_genw_a275_v3_models/oof_predictions.csv")
        in module.G3A_REQUIRED_INPUTS
    )


def test_g3_version_a_alias_expands_to_phase_command() -> None:
    module = _load_colab_train()

    assert module.expand_command_alias(["g3a-lgb-atomic"]) == [
        "python",
        "train_g3_external_version_a.py",
        "--phase",
        "lgb-atomic",
        "--catalog",
        "configs/gbdt_g3_version_a_catalog.json",
    ]


def test_v8_residual_alias_is_hash_pinned_and_inputs_are_explicit() -> None:
    module = _load_colab_train()

    assert module.expand_command_alias(["v8-residual-pairs"]) == [
        "python",
        "train_gbdt_v8_residual_pairs.py",
        "--root",
        ".",
        "--survivors",
        "reports/analysis_runs/gbdt_v8_integrity_audit.json",
        "--residual-contract-sha256",
        "84e716f29a90673df70386a0b2b4cc58742a60438c28fe1ccdea84534d1f5d9f",
        "--candidate-catalog-sha256",
        "2bb6a6427b88e1335db02201677d97c17f2230c60dc32d205830232f425dd98c",
    ]
    required = set(module.V8_RESIDUAL_REQUIRED_INPUTS)
    assert Path("configs/gbdt_v8_residual_contract.json") in required
    assert Path("configs/gbdt_v8_external_candidate_catalog.json") in required
    assert Path("reports/analysis_runs/gbdt_v8_integrity_audit.json") in required
    assert (
        Path("reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv")
        in required
    )
    assert (
        Path(
            "reports/artifacts/g3a_lgb_native_replay/models/"
            "feature_schema_kpx_group_3.csv"
        )
        in required
    )
    assert Path("reports/artifacts/g3a_lgb_both_ecmwf_det/feature_lineage.csv") in required
    assert (
        Path("reports/artifacts/g3a_lgb_both_ecmwf_det_enfo/feature_lineage.csv")
        in required
    )


def test_v8_residual_colab_gate_refuses_dirty_frozen_catalog(monkeypatch) -> None:
    module = _load_colab_train()
    completed = SimpleNamespace(
        returncode=0,
        stdout=" M configs/gbdt_v8_external_candidate_catalog.json\n",
        stderr="",
    )
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: completed)

    with pytest.raises(ValueError, match="dirty"):
        module.ensure_v8_residual_catalog_clean()


def test_v8_residual_colab_gate_accepts_clean_exact_frozen_paths(monkeypatch) -> None:
    module = _load_colab_train()
    captured: list[str] = []

    def fake_run(command, **kwargs):
        captured.extend(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)

    module.ensure_v8_residual_catalog_clean()

    assert captured == [
        "git",
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        "configs/gbdt_v8_residual_contract.json",
        "configs/gbdt_v8_external_candidate_catalog.json",
        "reports/analysis_runs/gbdt_v8_integrity_audit.json",
    ]


def test_v7_payload_packages_configs_external_reports_and_dereferenced_anchors(
    tmp_path, monkeypatch
) -> None:
    module = _load_colab_train()
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "COLAB_DIR", root / ".colab")

    for relative in module.REQUIRED_INPUTS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("required", encoding="utf-8")

    (root / "config").mkdir()
    (root / "config" / "legacy.json").write_text("{}", encoding="utf-8")
    (root / "configs").mkdir()
    (root / "configs" / "gbdt_v7_routing_catalog.json").write_text(
        "{}", encoding="utf-8"
    )
    (root / "reports" / "analysis_runs").mkdir(parents=True)
    (root / "reports" / "analysis_runs" / "phase0.json").write_text(
        "{}", encoding="utf-8"
    )
    (root / "reports" / "analysis_runs" / "gbdt_v7_external_source_selection.csv").write_text(
        "source_id\ngefs\n", encoding="utf-8"
    )
    for relative in module.G3A_REQUIRED_INPUTS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text("{}", encoding="utf-8")
    ensemble = root / "reports" / "artifacts" / "gbdt_weighted_ensemble_v3"
    ensemble.mkdir(parents=True)
    (ensemble / "oof_predictions.csv").write_text("ensemble", encoding="utf-8")

    external_source = tmp_path / "teacher_blind_external"
    external_source.mkdir()
    (external_source / "gefs.csv").write_text("teacher-blind", encoding="utf-8")
    forbidden = external_source / "open_meteo_history"
    forbidden.mkdir()
    (forbidden / "forbidden.csv").write_text("forbidden", encoding="utf-8")
    external_link = root / "data" / "processed" / "api_checks" / "external_data"
    external_link.parent.mkdir(parents=True)
    external_link.symlink_to(external_source, target_is_directory=True)

    anchor_source = tmp_path / "anchor"
    anchor_source.mkdir()
    anchor_dir = root / "open" / "lgb_spatial_l1_mixed_a225_b025_v3_models"
    anchor_dir.mkdir()
    for name, content in (
        ("candidate_config.json", "anchor-config"),
        ("oof_predictions.csv", "anchor-oof"),
    ):
        source = anchor_source / name
        source.write_text(content, encoding="utf-8")
        (anchor_dir / name).symlink_to(source)

    payload = module.create_payload(
        SimpleNamespace(include_existing_outputs=False, include_reports=True)
    )

    with tarfile.open(payload, "r:gz") as archive:
        members = {member.name: member for member in archive.getmembers()}
        names = set(members)
        assert "SeaWind/config/legacy.json" in names
        assert "SeaWind/configs/gbdt_v7_routing_catalog.json" in names
        assert "SeaWind/data/processed/api_checks/external_data/gefs.csv" in names
        assert "SeaWind/reports/analysis_runs/phase0.json" in names
        assert (
            "SeaWind/reports/analysis_runs/gbdt_v7_external_source_selection.csv"
            in names
        )
        assert not any("open_meteo" in name.lower() for name in names)
        for name, content in (
            (
                "SeaWind/open/lgb_spatial_l1_mixed_a225_b025_v3_models/candidate_config.json",
                b"anchor-config",
            ),
            (
                "SeaWind/open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv",
                b"anchor-oof",
            ),
        ):
            assert members[name].isfile()
            extracted = archive.extractfile(members[name])
            assert extracted is not None and extracted.read() == content


def test_remote_result_archive_includes_generated_v7_configs(tmp_path) -> None:
    module = _load_colab_train()
    config = {
        "remote_result_chunk_dir": str(tmp_path / "chunks"),
        "result_chunk_mb": 20,
        "remote_result_manifest": str(tmp_path / "manifest.json"),
    }
    code = module.remote_runner_code(config).rsplit("\nmain()", maxsplit=1)[0]
    namespace: dict[str, object] = {}
    exec(compile(code, "remote_runner.py", "exec"), namespace)

    workdir = tmp_path / "SeaWind"
    (workdir / "configs").mkdir(parents=True)
    (workdir / "configs" / "gbdt_v7_source_quality_contract.json").write_text(
        "{}", encoding="utf-8"
    )
    (workdir / "configs" / "unrelated.json").write_text("{}", encoding="utf-8")
    (workdir / "reports").mkdir()
    (workdir / "reports" / "phase.json").write_text("{}", encoding="utf-8")
    archive_path = tmp_path / "results.tar.gz"

    namespace["build_result_archive"](workdir, archive_path)

    with tarfile.open(archive_path, "r:gz") as archive:
        names = set(archive.getnames())
    assert "configs/gbdt_v7_source_quality_contract.json" in names
    assert "configs/unrelated.json" not in names
    assert "reports/phase.json" in names


def test_remote_result_archive_excludes_unchanged_payload_inputs(tmp_path) -> None:
    module = _load_colab_train()
    config = {
        "remote_result_chunk_dir": str(tmp_path / "chunks"),
        "result_chunk_mb": 20,
        "remote_result_manifest": str(tmp_path / "manifest.json"),
    }
    code = module.remote_runner_code(config).rsplit("\nmain()", maxsplit=1)[0]
    namespace: dict[str, object] = {}
    exec(compile(code, "remote_runner.py", "exec"), namespace)

    workdir = tmp_path / "SeaWind"
    anchor = workdir / "open" / "anchor_models" / "candidate_config.json"
    anchor.parent.mkdir(parents=True)
    anchor.write_text("payload-input", encoding="utf-8")
    existing_report = workdir / "reports" / "analysis_runs" / "phase0.csv"
    existing_report.parent.mkdir(parents=True)
    existing_report.write_text("payload-input", encoding="utf-8")

    baseline = namespace["snapshot_result_files"](workdir)

    new_run = workdir / "reports" / "artifacts" / "new_run" / "metrics.csv"
    new_run.parent.mkdir(parents=True)
    new_run.write_text("new-output", encoding="utf-8")
    archive_path = tmp_path / "results.tar.gz"
    namespace["build_result_archive"](workdir, archive_path, baseline)

    with tarfile.open(archive_path, "r:gz") as archive:
        names = set(archive.getnames())
    assert "reports/artifacts/new_run/metrics.csv" in names
    assert "reports/analysis_runs/phase0.csv" not in names
    assert "open/anchor_models/candidate_config.json" not in names
