from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from metrics_gbdt_v5 import summarize_official_metrics
from validation_gbdt_v2 import CAPACITY_KWH


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/gbdt_v92_tabm_reanchor_audit.json"
DEFAULT_OUTPUT = ROOT / "reports/artifacts/gbdt_v92_tabm_reanchor_audit"
DEFAULT_REPORT = ROOT / "reports/gbdt_v92_tabm_reanchor_audit_ko.md"
KEYS = ["target", "fold_id", "forecast_kst_dtm"]
FOLD_IDS = {"F1": ("G12-F1", "G3-F1"), "F2": ("G12-F2", "G3-F2")}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    required = {*KEYS, "actual", "prediction"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    result = frame.loc[:, [*KEYS, "actual", "prediction"]].copy()
    result["target"] = result["target"].astype(str)
    result["fold_id"] = result["fold_id"].astype(str)
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    result[["actual", "prediction"]] = result[
        ["actual", "prediction"]
    ].astype(float)
    if result.duplicated(KEYS).any():
        raise ValueError(f"{path}: duplicate keys")
    if not np.isfinite(result[["actual", "prediction"]].to_numpy()).all():
        raise ValueError(f"{path}: non-finite values")
    return result.sort_values(KEYS, kind="stable").reset_index(drop=True)


def compose_v92_g1(
    v3: np.ndarray,
    incumbent_cat: np.ndarray,
    basic_cat: np.ndarray,
    cat_c6: np.ndarray,
    capacity: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v3_values = np.asarray(v3, dtype=float)
    incumbent_values = np.asarray(incumbent_cat, dtype=float)
    basic_values = np.asarray(basic_cat, dtype=float)
    c6_values = np.asarray(cat_c6, dtype=float)
    if not (
        v3_values.shape
        == incumbent_values.shape
        == basic_values.shape
        == c6_values.shape
    ):
        raise ValueError("V9.2 component shapes differ")
    basic_restore = np.clip(
        v3_values + 0.70 * (basic_values - incumbent_values), 0.0, capacity
    )
    cat_c6_slot = np.clip(
        v3_values + 0.70 * (c6_values - incumbent_values), 0.0, capacity
    )
    anchor = 0.75 * basic_restore + 0.25 * cat_c6_slot
    return anchor, basic_restore, cat_c6_slot


def apply_tabm_reanchor(
    anchor: np.ndarray,
    tabm: np.ndarray,
    capacity: float,
    blend_lambda: float,
    cap_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    anchor_values = np.asarray(anchor, dtype=float)
    tabm_values = np.asarray(tabm, dtype=float)
    if anchor_values.shape != tabm_values.shape:
        raise ValueError("anchor and TabM shapes differ")
    bounded_delta = blend_lambda * np.clip(
        np.clip(tabm_values, 0.0, capacity) - anchor_values,
        -cap_ratio * capacity,
        cap_ratio * capacity,
    )
    raw = anchor_values + bounded_delta
    prediction = np.clip(raw, 0.0, capacity)
    return prediction, prediction - anchor_values, raw


def _metric_delta(
    frame: pd.DataFrame, anchor: np.ndarray, candidate: np.ndarray
) -> dict[str, float]:
    base = frame.loc[:, [*KEYS, "actual"]].copy()
    anchor_frame = base.assign(prediction=np.asarray(anchor, dtype=float))
    candidate_frame = base.assign(prediction=np.asarray(candidate, dtype=float))
    before = summarize_official_metrics(anchor_frame)
    after = summarize_official_metrics(candidate_frame)
    return {
        "anchor_score": float(before["official_score"]),
        "candidate_score": float(after["official_score"]),
        "total_delta": float(after["official_score"] - before["official_score"]),
        "ficr_delta": float(after["official_ficr"] - before["official_ficr"]),
        "one_minus_nmae_delta": float(
            after["official_one_minus_nmae"]
            - before["official_one_minus_nmae"]
        ),
        "official_eval_rows": int(after["official_eval_rows"]),
    }


def _day_bootstrap(
    frame: pd.DataFrame,
    anchor: np.ndarray,
    candidate: np.ndarray,
    replicates: int,
    seed: int,
) -> dict[str, float | int]:
    rows = frame.copy()
    capacity = rows["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    actual = rows["actual"].to_numpy(dtype=float)
    official = actual >= 0.10 * capacity
    rows = rows.loc[official].reset_index(drop=True)
    actual = actual[official]
    capacity = capacity[official]
    anchor_values = np.asarray(anchor, dtype=float)[official]
    candidate_values = np.asarray(candidate, dtype=float)[official]
    anchor_rate = np.abs(anchor_values - actual) / capacity
    candidate_rate = np.abs(candidate_values - actual) / capacity
    anchor_class = np.select(
        [anchor_rate <= 0.06, anchor_rate <= 0.08], [4.0, 3.0], default=0.0
    )
    candidate_class = np.select(
        [candidate_rate <= 0.06, candidate_rate <= 0.08],
        [4.0, 3.0],
        default=0.0,
    )
    sufficient = pd.DataFrame(
        {
            "date": rows["forecast_kst_dtm"].dt.normalize(),
            "count": 1.0,
            "actual4": 4.0 * actual,
            "anchor_abs_rate": anchor_rate,
            "candidate_abs_rate": candidate_rate,
            "anchor_ficr_num": actual * anchor_class,
            "candidate_ficr_num": actual * candidate_class,
        }
    ).groupby("date", sort=True).sum()
    n_days = len(sufficient)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(
        n_days, np.full(n_days, 1.0 / n_days), size=replicates
    )
    row_count = counts @ sufficient["count"].to_numpy()
    denominator = counts @ sufficient["actual4"].to_numpy()
    anchor_score = 0.5 * (
        1.0
        - (counts @ sufficient["anchor_abs_rate"].to_numpy()) / row_count
    ) + 0.5 * (counts @ sufficient["anchor_ficr_num"].to_numpy()) / denominator
    candidate_score = 0.5 * (
        1.0
        - (counts @ sufficient["candidate_abs_rate"].to_numpy()) / row_count
    ) + 0.5 * (
        counts @ sufficient["candidate_ficr_num"].to_numpy()
    ) / denominator
    delta = candidate_score - anchor_score
    return {
        "replicates": int(replicates),
        "days": int(n_days),
        "mean": float(delta.mean()),
        "q10": float(np.quantile(delta, 0.10)),
        "q50": float(np.quantile(delta, 0.50)),
        "q90": float(np.quantile(delta, 0.90)),
        "positive_probability": float(np.mean(delta > 0.0)),
    }


def _merge_g1(
    v3: pd.DataFrame,
    incumbent: pd.DataFrame,
    basic: pd.DataFrame,
    tabm: Mapping[str, pd.DataFrame],
    cat_c6: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for fold, (g12_fold, _) in FOLD_IDS.items():
        base = v3.loc[
            v3["target"].eq("kpx_group_1") & v3["fold_id"].eq(g12_fold),
            [*KEYS, "actual", "prediction"],
        ].rename(columns={"prediction": "v3"})
        sources = {
            "incumbent_cat": incumbent,
            "basic_cat": basic,
            "tabm": tabm[fold],
            "cat_c6": cat_c6[fold],
        }
        for name, source in sources.items():
            part = source.loc[
                source["target"].eq("kpx_group_1")
                & source["fold_id"].eq(g12_fold),
                [*KEYS, "actual", "prediction"],
            ].rename(
                columns={"actual": f"actual__{name}", "prediction": name}
            )
            base = base.merge(part, on=KEYS, how="inner", validate="one_to_one")
            if not np.allclose(
                base["actual"], base[f"actual__{name}"], rtol=0.0, atol=1e-9
            ):
                raise ValueError(f"{fold}: labels differ for {name}")
            base = base.drop(columns=f"actual__{name}")
        expected = int(
            (
                v3["target"].eq("kpx_group_1")
                & v3["fold_id"].eq(g12_fold)
            ).sum()
        )
        if len(base) != expected:
            raise ValueError(f"{fold}: incomplete G1 join")
        base["fold_alias"] = fold
        parts.append(base)
    return pd.concat(parts, ignore_index=True)


def _write_report(
    path: Path,
    summary: Mapping[str, Any],
    fold_metrics: pd.DataFrame,
    monthly: pd.DataFrame,
) -> None:
    portfolio = fold_metrics.loc[fold_metrics["scope"].eq("portfolio")]
    g1 = fold_metrics.loc[fold_metrics["scope"].eq("g1")]
    lines = [
        "# V9.2 + TabM G1 재기준 보정 검증",
        "",
        "## 결론",
        "",
        (
            "**F1·F2에서는 V9.2 단독보다 일관되게 개선됐다. 다만 V9.2 Cat C6의 "
            "F3 OOF가 존재하지 않아 최종 confirmation은 아직 불가능하다.**"
        ),
        "",
        "검증식:",
        "",
        "```text",
        "clip(V9.2 + 0.30 × clip(clip(TabM, 0, C) − V9.2, −0.08C, +0.08C), 0, C)",
        "```",
        "",
        "## Fold 결과",
        "",
        "| Fold | 포트폴리오 Total Δ | G1 Total Δ | 포트폴리오 FiCR Δ | Bootstrap q10 | P(Δ>0) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for fold in ("F1", "F2"):
        p = portfolio.loc[portfolio["fold"].eq(fold)].iloc[0]
        t = g1.loc[g1["fold"].eq(fold)].iloc[0]
        lines.append(
            f"| {fold} | {p.total_delta:+.6f} | {t.total_delta:+.6f} | "
            f"{p.ficr_delta:+.6f} | {p.bootstrap_q10:+.6f} | "
            f"{p.bootstrap_positive_probability:.2%} |"
        )
    pooled = summary["pooled"]
    lines.extend(
        [
            "",
            "F1+F2 pooled 기준으로 V9.2 대비 포트폴리오 `"
            f"{pooled['portfolio']['vs_v92']['total_delta']:+.6f}`, G1 `"
            f"{pooled['g1']['vs_v92']['total_delta']:+.6f}` 개선이다.",
            "",
            "## V3와의 절대 비교",
            "",
            (
                f"보정 후보는 V3 대비 F1 포트폴리오 "
                f"`{summary['folds']['F1']['portfolio_vs_v3']['total_delta']:+.6f}`, "
                f"F2는 `{summary['folds']['F2']['portfolio_vs_v3']['total_delta']:+.6f}`다. "
                "즉 V9.2 자체보다는 두 fold 모두 좋아졌지만 F2에서는 V3보다 아주 조금 낮다."
            ),
            "",
            "## 월별 안정성",
            "",
            f"12개월 중 `{int((monthly['total_delta'] > 0).sum())}/12`개월이 양수다. "
            f"최저 월은 `{monthly.loc[monthly['total_delta'].idxmin(), 'year_month']}` "
            f"(`{monthly['total_delta'].min():+.6f}`)이다.",
            "",
            "## 판정",
            "",
            f"`{summary['decision']}`",
            "",
            (
                "이 결과는 실제 제출점수의 상승을 보장하지 않는다. 특히 V9.2는 공개 점수에서는 "
                "V3보다 높았지만 보유 OOF에서는 V3보다 낮아 validation–leaderboard 괴리가 있다."
            ),
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run(config_path: Path, output_dir: Path, report_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    inputs = config["inputs"]
    resolved: dict[str, Path] = {
        "v3_oof": ROOT / inputs["v3_oof"],
        "incumbent_cat_oof": ROOT / inputs["incumbent_cat_oof"],
        "basic_cat_oof": ROOT / inputs["basic_cat_oof"],
    }
    for family in ("tabm", "cat_c6"):
        for fold in ("F1", "F2"):
            resolved[f"{family}_{fold}"] = Path(inputs[family][fold])
    loaded = {name: _load(path) for name, path in resolved.items()}
    g1 = _merge_g1(
        loaded["v3_oof"],
        loaded["incumbent_cat_oof"],
        loaded["basic_cat_oof"],
        {fold: loaded[f"tabm_{fold}"] for fold in ("F1", "F2")},
        {fold: loaded[f"cat_c6_{fold}"] for fold in ("F1", "F2")},
    )
    capacity = float(CAPACITY_KWH[config["target"]])
    anchor, basic_restore, cat_c6_slot = compose_v92_g1(
        g1["v3"].to_numpy(),
        g1["incumbent_cat"].to_numpy(),
        g1["basic_cat"].to_numpy(),
        g1["cat_c6"].to_numpy(),
        capacity,
    )
    correction = config["tabm_correction"]
    candidate, delta, raw = apply_tabm_reanchor(
        anchor,
        g1["tabm"].to_numpy(),
        capacity,
        float(correction["lambda"]),
        float(correction["cap_ratio"]),
    )
    g1 = g1.assign(
        basic_restore=basic_restore,
        cat_c6_slot=cat_c6_slot,
        v92_anchor=anchor,
        candidate=candidate,
        delta=delta,
    )
    v3 = loaded["v3_oof"]
    fold_rows: list[dict[str, Any]] = []
    fold_summary: dict[str, Any] = {}
    monthly_rows: list[dict[str, Any]] = []
    portfolio_frames: list[pd.DataFrame] = []
    for fold_index, (fold, (g12_fold, g3_fold)) in enumerate(FOLD_IDS.items()):
        portfolio = v3.loc[
            v3["fold_id"].isin([g12_fold, g3_fold]), [*KEYS, "actual", "prediction"]
        ].copy()
        replacement = g1.loc[
            g1["fold_alias"].eq(fold),
            [*KEYS, "v92_anchor", "candidate"],
        ]
        portfolio = portfolio.merge(
            replacement, on=KEYS, how="left", validate="one_to_one"
        )
        portfolio["v92_anchor"] = portfolio["v92_anchor"].fillna(
            portfolio["prediction"]
        )
        portfolio["candidate"] = portfolio["candidate"].fillna(
            portfolio["prediction"]
        )
        portfolio_frames.append(portfolio.assign(fold_alias=fold))
        fold_summary[fold] = {}
        for scope, frame in (
            ("portfolio", portfolio),
            (
                "g1",
                portfolio.loc[
                    portfolio["target"].eq("kpx_group_1")
                ].reset_index(drop=True),
            ),
        ):
            vs_v92 = _metric_delta(
                frame,
                frame["v92_anchor"].to_numpy(),
                frame["candidate"].to_numpy(),
            )
            vs_v3 = _metric_delta(
                frame,
                frame["prediction"].to_numpy(),
                frame["candidate"].to_numpy(),
            )
            bootstrap = _day_bootstrap(
                frame,
                frame["v92_anchor"].to_numpy(),
                frame["candidate"].to_numpy(),
                int(config["bootstrap"]["replicates"]),
                int(config["bootstrap"]["seed"]) + 100 * fold_index + (10 if scope == "g1" else 0),
            )
            fold_summary[fold][f"{scope}_vs_v92"] = vs_v92
            fold_summary[fold][f"{scope}_vs_v3"] = vs_v3
            fold_summary[fold][f"{scope}_bootstrap"] = bootstrap
            fold_rows.append(
                {
                    "fold": fold,
                    "scope": scope,
                    **vs_v92,
                    "candidate_delta_vs_v3": vs_v3["total_delta"],
                    "bootstrap_mean": bootstrap["mean"],
                    "bootstrap_q10": bootstrap["q10"],
                    "bootstrap_q50": bootstrap["q50"],
                    "bootstrap_q90": bootstrap["q90"],
                    "bootstrap_positive_probability": bootstrap[
                        "positive_probability"
                    ],
                }
            )
        fold_g1 = g1.loc[g1["fold_alias"].eq(fold)].copy()
        fold_g1["year_month"] = fold_g1["forecast_kst_dtm"].dt.strftime("%Y-%m")
        for year_month, month in fold_g1.groupby("year_month", sort=True):
            metrics = _metric_delta(
                month,
                month["v92_anchor"].to_numpy(),
                month["candidate"].to_numpy(),
            )
            monthly_rows.append(
                {"fold": fold, "year_month": year_month, **metrics}
            )
    pooled_portfolio = pd.concat(portfolio_frames, ignore_index=True)
    pooled_g1 = pooled_portfolio.loc[
        pooled_portfolio["target"].eq("kpx_group_1")
    ].reset_index(drop=True)
    pooled: dict[str, Any] = {}
    for scope, frame in (("portfolio", pooled_portfolio), ("g1", pooled_g1)):
        pooled[scope] = {
            "vs_v92": _metric_delta(
                frame,
                frame["v92_anchor"].to_numpy(),
                frame["candidate"].to_numpy(),
            ),
            "vs_v3": _metric_delta(
                frame,
                frame["prediction"].to_numpy(),
                frame["candidate"].to_numpy(),
            ),
        }
    anchor_mass = float(anchor.sum())
    diagnostics = {
        "signed_mass_shift": float(abs(candidate.sum() - anchor_mass) / anchor_mass),
        "absolute_correction_mass": float(np.abs(delta).sum() / anchor_mass),
        "final_clipping_rate": float(
            np.mean(~np.isclose(raw, candidate, rtol=0.0, atol=1e-12))
        ),
        "raw_delta_cap_saturation_rate": float(
            np.mean(
                np.abs(g1["tabm"].to_numpy() - anchor)
                >= float(correction["cap_ratio"]) * capacity
            )
        ),
        "positive_correction_rate": float(np.mean(delta > 0.0)),
        "negative_correction_rate": float(np.mean(delta < 0.0)),
        "mean_absolute_correction_kwh": float(np.abs(delta).mean()),
        "max_absolute_correction_kwh": float(np.abs(delta).max()),
    }
    gates = config["diagnostic_gates"]
    fold_metrics = pd.DataFrame(fold_rows)
    diagnostic_pass = bool(
        (
            fold_metrics.loc[
                fold_metrics["scope"].eq("portfolio"), "total_delta"
            ]
            > float(gates["each_available_fold_total_delta_strictly_greater_than"])
        ).all()
        and (
            fold_metrics.loc[
                fold_metrics["scope"].eq("portfolio"), "bootstrap_q10"
            ]
            >= float(gates["each_available_fold_bootstrap_q10_min"])
        ).all()
        and diagnostics["signed_mass_shift"]
        <= float(gates["signed_mass_shift_max"])
        and diagnostics["absolute_correction_mass"]
        <= float(gates["absolute_correction_mass_max"])
    )
    decision = (
        "PROMISING_F1_F2_NO_F3_CONFIRMATION"
        if diagnostic_pass
        else "REJECT_ON_AVAILABLE_FOLDS"
    )
    summary = {
        "version": config["version"],
        "anchor_run_id": config["anchor_run_id"],
        "candidate_run_id": config["candidate_run_id"],
        "formula": correction["formula"],
        "available_folds": config["available_folds"],
        "f3_status": config["unavailable_fold"],
        "decision": decision,
        "diagnostic_gates_passed": diagnostic_pass,
        "folds": fold_summary,
        "pooled": pooled,
        "correction_diagnostics": diagnostics,
        "input_artifacts": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in resolved.items()
        },
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
    }
    monthly = pd.DataFrame(monthly_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    monthly.to_csv(output_dir / "monthly_metrics.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(report_path, summary, fold_metrics, monthly)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    summary = run(args.config, args.output_dir, args.report)
    print(json.dumps({"decision": summary["decision"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
