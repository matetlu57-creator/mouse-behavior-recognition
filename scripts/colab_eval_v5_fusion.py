"""Colab V5 Fusion Evaluation & Leakage-Free Nested-OOF Calibration.

Loads saved Route 1 (`student_kd_v5`, `ens2_v5`, plus optional `bigru_conv_v5` / `local_conformer_v5`)
and Route 2 (`convnext_tsm_v5`) sealed outer OOF probability predictions, verifies exact clip & fold alignment
and zero leakage, fits optimal fusion alpha + 4-class calibration strictly via nested out-of-fold CV
(NEVER fitting on the evaluated fold!), evaluates Fusion vs Route 1 vs Route 2 vs V4 baselines across
Unified-All, V4 Val-OOD-Clean (`20261203` bright/dark), and V4 Val-Total-OOD, and saves:
  - `summary_v5_fusion.json`
  - `v5_calibration.json` (deployment-ready calibration config consumed by `scripts/predict_v5_a100.py --calib`)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch

DEFAULT_WORK = Path(os.environ.get("V5_WORK_DIR", "/content/work_v5"))
_REPO_FALLBACK = Path(__file__).resolve().parents[1]


def _bootstrap_repo(work_dir: Path, repo_dir: Path | None) -> Path:
    cand = repo_dir if repo_dir is not None else (work_dir / "repo")
    chosen = cand if cand.is_dir() else _REPO_FALLBACK
    if str(chosen) not in sys.path:
        sys.path.insert(0, str(chosen))
    return chosen


def _load_oof_records(path: Path) -> list[dict[str, Any]]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    out: list[dict[str, Any]] = []
    for r in raw:
        item = dict(r)
        pf = item["probs_frame"]
        if torch.is_tensor(pf):
            item["probs_frame"] = pf.float().cpu().numpy()
        else:
            item["probs_frame"] = np.asarray(pf, dtype=np.float32)
        out.append(item)
    return out


def _align_oof_pair(
    r1_recs: list[dict[str, Any]],
    r2_recs: list[dict[str, Any]],
    *,
    fold_key: str = "v5_fold",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    m1 = {r["sample_uid"]: r for r in r1_recs}
    m2 = {r["sample_uid"]: r for r in r2_recs}
    if set(m1.keys()) != set(m2.keys()):
        only1 = sorted(set(m1.keys()) - set(m2.keys()))
        only2 = sorted(set(m2.keys()) - set(m1.keys()))
        raise ValueError(
            f"Route 1 and Route 2 OOF sample_uid mismatch! "
            f"r1_only={len(only1)} (e.g. {only1[:3]}), r2_only={len(only2)} (e.g. {only2[:3]})"
        )
    uids = sorted(m1.keys())
    a1, a2 = [], []
    for u in uids:
        x1, x2 = m1[u], m2[u]
        if int(x1[fold_key]) != int(x2[fold_key]):
            raise AssertionError(
                f"Fold mismatch on {u}: r1 {fold_key}={x1[fold_key]} vs r2 {fold_key}={x2[fold_key]}"
            )
        if int(x1["label_4way"]) != int(x2["label_4way"]):
            raise AssertionError(
                f"Label mismatch on {u}: r1 label={x1['label_4way']} vs r2 label={x2['label_4way']}"
            )
        a1.append(x1)
        a2.append(x2)
    return a1, a2


def _eval_single_route(recs: list[dict[str, Any]], *, fold_key: str = "v5_fold") -> tuple[dict[str, Any], dict[str, Any]]:
    from mouse_behavior.v5_splits_and_aug import (
        evaluate_v5_predictions,
        fit_nested_oof_calibration,
    )

    cal_res = fit_nested_oof_calibration(recs, fold_key=fold_key)
    per_fold_calibs = cal_res["per_fold_calibs"]
    subsets = {
        "unified_all": recs,
        "v4_val_ood_clean": [r for r in recs if r.get("in_v4_val_ood_clean")],
        "v4_val_total_ood": [r for r in recs if r.get("in_v4_val_total_ood")],
    }
    metrics = {
        name: evaluate_v5_predictions(sub, per_fold_calibs=per_fold_calibs, fold_key=fold_key)
        for name, sub in subsets.items()
    }
    return metrics, {
        "deploy_calib": cal_res["deploy_calib"],
        "per_fold_calibs": {str(k): v for k, v in per_fold_calibs.items()},
    }


def _eval_fusion_pair(
    r1_recs: list[dict[str, Any]],
    r2_recs: list[dict[str, Any]],
    *,
    fold_key: str = "v5_fold",
    alpha_grid: tuple[float, ...],
) -> tuple[dict[str, Any], dict[str, Any]]:
    from mouse_behavior.v5_splits_and_aug import (
        evaluate_v5_predictions,
        fit_nested_fusion_and_calibration,
    )

    a1, a2 = _align_oof_pair(r1_recs, r2_recs, fold_key=fold_key)
    fus = fit_nested_fusion_and_calibration(a1, a2, fold_key=fold_key, alpha_grid=alpha_grid)

    per_fold_fusion = fus["per_fold_fusion"]
    per_fold_alphas: dict[int, float] = {
        int(f): float(info["alpha"]) for f, info in per_fold_fusion.items()
    }
    per_fold_calibs: dict[int, dict[str, Any]] = {
        int(f): cal for f, cal in fus["per_fold_calibs"].items()
    }
    deploy_alpha = float(fus["deploy_fusion"]["alpha"])
    deploy_calib = dict(fus["deploy_fusion"]["calib"])
    deploy_calib["fusion_alpha"] = round(deploy_alpha, 4)

    # Strictly nested-OOF fused records (each fold f blended ONLY with alpha_f fitted on folds != f)
    fused_recs = fus["nested_oof_records"]

    subsets = {
        "unified_all": fused_recs,
        "v4_val_ood_clean": [r for r in fused_recs if r.get("in_v4_val_ood_clean")],
        "v4_val_total_ood": [r for r in fused_recs if r.get("in_v4_val_total_ood")],
    }
    metrics = {
        name: evaluate_v5_predictions(
            sub, per_fold_calibs=per_fold_calibs, fold_key=fold_key, strict_calib_isolation=True
        )
        for name, sub in subsets.items()
    }
    calib_info = {
        "deploy_alpha": round(deploy_alpha, 4),
        "deploy_calib": deploy_calib,
        "per_fold_alphas": {str(k): round(float(v), 4) for k, v in per_fold_alphas.items()},
        "per_fold_calibs": {str(k): v for k, v in per_fold_calibs.items()},
    }
    return metrics, calib_info


def _load_v4_baselines(v4_r1_path: Path | None, v4_r2_path: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if v4_r1_path is not None and v4_r1_path.is_file():
        d1 = json.loads(v4_r1_path.read_text(encoding="utf-8"))
        out["v4_route1"] = {
            "val_ood_clean_ens2": (d1.get("val_ood_clean", {}).get("ens2_v4") or {}).get("clip_level", {}).get("macro_3target"),
            "val_ood_clean_kd": (d1.get("val_ood_clean", {}).get("student_kd_v4") or {}).get("clip_level", {}).get("macro_3target"),
            "val_total_ood_ens2": (d1.get("val_total_ood_strict_oof", {}).get("ens2_v4") or {}).get("clip_level", {}).get("macro_3target"),
            "val_total_ood_kd": (d1.get("val_total_ood_strict_oof", {}).get("student_kd_v4") or {}).get("clip_level", {}).get("macro_3target"),
        }
    if v4_r2_path is not None and v4_r2_path.is_file():
        d2 = json.loads(v4_r2_path.read_text(encoding="utf-8"))
        out["v4_route2"] = {
            "val_total_ood_convnext": (d2.get("val_total_ood", {}).get("convnext_tsm_3fold") or {}).get("clip_level", {}).get("macro_3target"),
            "val_ood_clean_convnext_oof": (d2.get("val_ood_clean_strict_oof", {}).get("convnext_tsm_oof") or {}).get("clip_level", {}).get("macro_3target"),
        }
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate V5 Route 1 + Route 2 Fusion with strict nested-OOF alpha & calibration fitting."
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--r1-oof-dir", type=Path, default=None)
    parser.add_argument("--r2-oof-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--v4-r1-summary", type=Path, default=None)
    parser.add_argument("--v4-r2-summary", type=Path, default=None)
    parser.add_argument(
        "--alpha-grid",
        type=str,
        default="0.0,0.1,0.2,0.3,0.4,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,1.0",
        help="Comma-separated grid of Route 1 weights alpha (Route 2 gets 1 - alpha).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    work_dir: Path = args.work_dir
    repo_dir = _bootstrap_repo(work_dir, args.repo_dir)

    r1_oof_dir = args.r1_oof_dir if args.r1_oof_dir is not None else (work_dir / "runs" / "v5_route1_multimodal" / "oof_predictions")
    r2_oof_dir = args.r2_oof_dir if args.r2_oof_dir is not None else (work_dir / "runs" / "v5_route2_vision" / "oof_predictions")
    out_dir = args.out_dir if args.out_dir is not None else (work_dir / "runs" / "v5_fusion")
    out_dir.mkdir(parents=True, exist_ok=True)

    from mouse_behavior.v5_splits_and_aug import verify_zero_leakage

    alpha_grid = tuple(float(x.strip()) for x in args.alpha_grid.split(",") if x.strip())

    p_r2 = r2_oof_dir / "oof_convnext_tsm_v5.pt"
    p_r1_ens2 = r1_oof_dir / "oof_ens2_v5.pt"
    p_r1_kd = r1_oof_dir / "oof_student_kd_v5.pt"

    if not p_r2.is_file():
        raise FileNotFoundError(f"Missing Route 2 OOF predictions: {p_r2}")
    if not p_r1_ens2.is_file() and not p_r1_kd.is_file():
        raise FileNotFoundError(f"Missing Route 1 OOF predictions under {r1_oof_dir}")

    r2_conv = _load_oof_records(p_r2)
    r1_ens2 = _load_oof_records(p_r1_ens2) if p_r1_ens2.is_file() else None
    r1_kd = _load_oof_records(p_r1_kd) if p_r1_kd.is_file() else None

    # Verify strict zero leakage & exact fold alignment across routes
    leak_r2 = verify_zero_leakage(r2_conv, fold_key="v5_fold")
    if r1_ens2 is not None:
        _align_oof_pair(r1_ens2, r2_conv, fold_key="v5_fold")
    if r1_kd is not None:
        _align_oof_pair(r1_kd, r2_conv, fold_key="v5_fold")

    results: dict[str, Any] = {}
    calib_profiles: dict[str, Any] = {}

    r2_metrics, r2_cal = _eval_single_route(r2_conv, fold_key="v5_fold")
    results["route2_convnext_tsm_v5"] = r2_metrics
    calib_profiles["route2"] = r2_cal["deploy_calib"]

    if r1_kd is not None:
        kd_metrics, kd_cal = _eval_single_route(r1_kd, fold_key="v5_fold")
        results["route1_student_kd_v5"] = kd_metrics
        calib_profiles["route1_kd"] = kd_cal["deploy_calib"]

        fkd_metrics, fkd_cal = _eval_fusion_pair(r1_kd, r2_conv, fold_key="v5_fold", alpha_grid=alpha_grid)
        results["fusion_kd_convnext_v5"] = fkd_metrics
        calib_profiles["fusion_kd"] = fkd_cal["deploy_calib"]
    else:
        fkd_cal = None

    if r1_ens2 is not None:
        ens_metrics, ens_cal = _eval_single_route(r1_ens2, fold_key="v5_fold")
        results["route1_ens2_v5"] = ens_metrics
        calib_profiles["route1_ens2"] = ens_cal["deploy_calib"]

        fens_metrics, fens_cal = _eval_fusion_pair(r1_ens2, r2_conv, fold_key="v5_fold", alpha_grid=alpha_grid)
        results["fusion_ens2_convnext_v5"] = fens_metrics
        calib_profiles["fusion_ens2"] = fens_cal["deploy_calib"]
    else:
        fens_cal = None

    # Default V4 baseline lookup if paths not supplied
    v4_r1_p = args.v4_r1_summary or (repo_dir / "runs" / "v4_route1_multimodal" / "summary_v4_route1.json")
    v4_r2_p = args.v4_r2_summary or (repo_dir / "runs" / "v4_route2_vision" / "summary_v4_route2.json")
    v4_baselines = _load_v4_baselines(v4_r1_p, v4_r2_p)

    # Compact headline comparison table across models on Unified-All / Val-OOD-Clean / Val-Total-OOD
    headline: dict[str, Any] = {}
    for m_name, m_data in results.items():
        headline[m_name] = {}
        for sub_name in ("unified_all", "v4_val_ood_clean", "v4_val_total_ood"):
            sd = m_data.get(sub_name) or {}
            raw_m = (sd.get("raw") or {}).get("clip_level", {}).get("macro_3target")
            cal_m = (sd.get("calibrated") or {}).get("clip_level", {}).get("macro_3target")
            headline[m_name][sub_name] = {"raw_3t_clip": raw_m, "cal_3t_clip": cal_m}

    calibration_config = {
        "schema": "mouse_behavior_v5_calibration_v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_clips_oof": len(r2_conv),
        "default_profiles": {
            "route1": "route1_kd" if "route1_kd" in calib_profiles else "route1_ens2",
            "route2": "route2",
            "fusion": "fusion_kd" if "fusion_kd" in calib_profiles else "fusion_ens2",
        },
        "profiles": calib_profiles,
        "nested_fusion_diagnostics": {
            "fusion_kd": (
                {"deploy_alpha": fkd_cal["deploy_alpha"], "per_fold_alphas": fkd_cal["per_fold_alphas"]}
                if fkd_cal is not None
                else None
            ),
            "fusion_ens2": (
                {"deploy_alpha": fens_cal["deploy_alpha"], "per_fold_alphas": fens_cal["per_fold_alphas"]}
                if fens_cal is not None
                else None
            ),
        },
    }

    summary = {
        "schema": "v5_fusion_summary_v1",
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_clips_aligned": len(r2_conv),
        "alpha_grid": list(alpha_grid),
        "zero_leakage_report": leak_r2,
        "headline_comparison": headline,
        "v4_baselines": v4_baselines,
        "fusion_calibration_summary": calibration_config["nested_fusion_diagnostics"],
        "models": results,
    }

    calib_path = out_dir / "v5_calibration.json"
    summary_path = out_dir / "summary_v5_fusion.json"
    calib_path.write_text(json.dumps(calibration_config, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if work_dir.is_dir():
        shutil.copy2(calib_path, work_dir / "v5_calibration.json")
        shutil.copy2(summary_path, work_dir / "summary_v5_fusion.json")

    print("V5_FUSION_EVAL_COMPLETE", json.dumps(headline, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
