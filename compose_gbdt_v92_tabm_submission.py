from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from audit_gbdt_v92_tabm_reanchor import apply_tabm_reanchor
from validation_gbdt_v2 import CAPACITY_KWH


ROOT = Path(__file__).resolve().parent
KEYS = ["forecast_id", "forecast_kst_dtm"]
TARGETS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
RUN_ID = "gbdt_v92_lb_cat_blend_basic075_c6025_tabm_g1_bounded_l030_c008_s42"
DEFAULT_V92 = (
    ROOT
    / ".worktrees/gbdt-v91-g1-mos-audit/reports/submissions/"
    "gbdt_v92_lb_cat_blend_basic075_c6025_submit.csv"
)
DEFAULT_TABM = Path(
    "/config/gpu/results/hajunseo_tabm_g1_full_refit_20260722b/"
    "outputs/tabm_test_predictions.csv"
)
DEFAULT_V3 = ROOT / "open/gbdt_weighted_ensemble_v3_submit.csv"
DEFAULT_V3_TABM = ROOT / "open/gbdt_v3_tabm_g1_bounded_l030_c008_s42_submit.csv"
DEFAULT_OUTPUT = ROOT / f"open/{RUN_ID}_submit.csv"
DEFAULT_MANIFEST = ROOT / f"reports/submissions/{RUN_ID}_manifest.json"
EXPECTED_V92_SHA256 = "ff7abf5967b40b20165bcf2257ade268f8debeccf817379af70b6c7cab6d32f0"
EXPECTED_TABM_SHA256 = "7c383fa724b3f6cc5796d50f42ff71a843bdd03e3180d45cea50023977a3ffe2"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _submission(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = [*KEYS, *TARGETS]
    if list(frame.columns) != expected or len(frame) != 8760:
        raise ValueError(f"{label}: invalid competition submission schema")
    if frame.duplicated(KEYS).any():
        raise ValueError(f"{label}: duplicate keys")
    for target in TARGETS:
        values = pd.to_numeric(frame[target], errors="raise").to_numpy(dtype=float)
        if (
            not np.isfinite(values).all()
            or np.any(values < 0.0)
            or np.any(values > float(CAPACITY_KWH[target]))
        ):
            raise ValueError(f"{label}: invalid bounds for {target}")
    return frame


def _tabm(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = [*KEYS, "target", "prediction_raw", "prediction"]
    if list(frame.columns) != expected or len(frame) != 8760:
        raise ValueError("TabM test prediction schema differs")
    if frame.duplicated(KEYS).any() or not frame["target"].eq("kpx_group_1").all():
        raise ValueError("TabM test prediction keys or target differ")
    values = pd.to_numeric(frame["prediction"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("TabM test prediction contains non-finite values")
    return frame


def compose(
    *,
    v92_path: Path,
    tabm_path: Path,
    v3_path: Path,
    v3_tabm_path: Path,
    output_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    if _sha256(v92_path) != EXPECTED_V92_SHA256:
        raise ValueError("V9.2 source hash differs from the scored submission")
    if _sha256(tabm_path) != EXPECTED_TABM_SHA256:
        raise ValueError("TabM source hash differs from the frozen seed-42 full refit")
    v92 = _submission(v92_path, "V9.2")
    v3 = _submission(v3_path, "V3")
    v3_tabm = _submission(v3_tabm_path, "V3+TabM")
    tabm = _tabm(tabm_path)
    if not (
        v92[KEYS].equals(tabm[KEYS])
        and v92[KEYS].equals(v3[KEYS])
        and v92[KEYS].equals(v3_tabm[KEYS])
    ):
        raise ValueError("submission and TabM test keys differ")
    capacity = float(CAPACITY_KWH["kpx_group_1"])
    tabm_prediction = tabm["prediction"].to_numpy(dtype=float)
    reproduced_v3_tabm, _, _ = apply_tabm_reanchor(
        v3["kpx_group_1"].to_numpy(dtype=float),
        tabm_prediction,
        capacity,
        blend_lambda=0.30,
        cap_ratio=0.08,
    )
    reproduction_max_abs_error = float(
        np.max(
            np.abs(
                reproduced_v3_tabm
                - v3_tabm["kpx_group_1"].to_numpy(dtype=float)
            )
        )
    )
    if reproduction_max_abs_error > 1e-9:
        raise ValueError("raw TabM test prediction does not reproduce V3+TabM")
    corrected, delta, raw = apply_tabm_reanchor(
        v92["kpx_group_1"].to_numpy(dtype=float),
        tabm_prediction,
        capacity,
        blend_lambda=0.30,
        cap_ratio=0.08,
    )
    candidate = v92.copy()
    candidate["kpx_group_1"] = corrected
    if not np.array_equal(
        candidate[["kpx_group_2", "kpx_group_3"]].to_numpy(dtype=float),
        v92[["kpx_group_2", "kpx_group_3"]].to_numpy(dtype=float),
    ):
        raise AssertionError("G2/G3 changed")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidate.to_csv(output_path, index=False)
    reread = _submission(output_path, "candidate")
    if not reread[KEYS].equals(v92[KEYS]):
        raise AssertionError("written submission keys changed")
    if not np.allclose(
        reread["kpx_group_1"].to_numpy(dtype=float),
        corrected,
        rtol=0.0,
        atol=1e-9,
    ):
        raise AssertionError("written G1 predictions changed")
    anchor_values = v92["kpx_group_1"].to_numpy(dtype=float)
    anchor_mass = float(anchor_values.sum())
    manifest: dict[str, Any] = {
        "version": "gbdt_v92_tabm_reanchor_submission_v1",
        "run_id": RUN_ID,
        "status": "CSV_READY_NOT_SUBMITTED",
        "user_requested_score_probe": True,
        "promotion_eligible": False,
        "promotion_hold_reason": "V9.2 Cat C6 F3 OOF is unavailable",
        "formula": (
            "clip(v92 + 0.30 * clip(clip(tabm,0,C) - v92, "
            "-0.08*C, +0.08*C), 0, C)"
        ),
        "target_scope": ["kpx_group_1"],
        "unchanged_targets": ["kpx_group_2", "kpx_group_3"],
        "rows": int(len(candidate)),
        "output_path": str(output_path),
        "output_sha256": _sha256(output_path),
        "sources": {
            "v92_submission": {
                "path": str(v92_path),
                "sha256": _sha256(v92_path),
                "actual_score": 0.6303187985,
            },
            "tabm_seed42_full_refit": {
                "path": str(tabm_path),
                "sha256": _sha256(tabm_path),
            },
            "v3_submission": {
                "path": str(v3_path),
                "sha256": _sha256(v3_path),
            },
            "v3_tabm_submission": {
                "path": str(v3_tabm_path),
                "sha256": _sha256(v3_tabm_path),
            },
        },
        "integrity": {
            "v3_tabm_reproduction_max_abs_error": reproduction_max_abs_error,
            "g2_g3_exact_parity": True,
            "finite_and_capacity_bounds": True,
            "unique_keys": True,
        },
        "correction_diagnostics": {
            "signed_mass_shift": float(
                abs(corrected.sum() - anchor_mass) / anchor_mass
            ),
            "absolute_correction_mass": float(
                np.abs(delta).sum() / anchor_mass
            ),
            "mean_absolute_correction_kwh": float(np.abs(delta).mean()),
            "max_absolute_correction_kwh": float(np.abs(delta).max()),
            "positive_correction_rate": float(np.mean(delta > 0.0)),
            "negative_correction_rate": float(np.mean(delta < 0.0)),
            "final_clipping_rate": float(
                np.mean(~np.isclose(raw, corrected, rtol=0.0, atol=1e-12))
            ),
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v92", type=Path, default=DEFAULT_V92)
    parser.add_argument("--tabm", type=Path, default=DEFAULT_TABM)
    parser.add_argument("--v3", type=Path, default=DEFAULT_V3)
    parser.add_argument("--v3-tabm", type=Path, default=DEFAULT_V3_TABM)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    manifest = compose(
        v92_path=args.v92,
        tabm_path=args.tabm,
        v3_path=args.v3,
        v3_tabm_path=args.v3_tabm,
        output_path=args.output,
        manifest_path=args.manifest,
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "output_path": manifest["output_path"],
                "output_sha256": manifest["output_sha256"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
