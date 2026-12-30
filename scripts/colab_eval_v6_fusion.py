"""Colab V6 Fusion Evaluation: Dual-Decoding (Clip-Mean & Context-MIL) + Linear Alpha & Nested-OOF Stacking Meta-Fusion.

Loads saved Pure-Individual V6 Route 1 (`student_kd_v6`, `ens2_v6`, optional `bigru_conv_v6` / `local_conformer_v6`)
and Route 2 (`convnext_tsm_v6`) sealed outer OOF probability predictions, verifies exact `roi_key`/`v6_fold` alignment,
zero social records, and zero leakage (`verify_v6_zero_leakage`), then evaluates across `pure_individual_all`,
`v4_val_ood_clean` (pure-individual subset), and `v4_val_total_ood` (pure-individual subset):

  1. Single-route baselines (`route2_convnext_tsm_v6`, `route1_student_kd_v6`, `route1_ens2_v6`):
       - Standard clip-mean (raw & nested-OOF calibrated) — direct apples-to-apples vs V5
       - Context-MIL clip decoding (raw & nested-OOF tuned `mil_beta`/`peak_frac`/calib on `fold != f`)
  2. Linear Alpha Fusion (`fusion_linear_kd_convnext_v6`, `fusion_linear_ens2_convnext_v6`):
       - Standard clip-mean + Context-MIL decoding, strictly fitted on `fold != f`
  3. Lightweight Nested-OOF Stacking Meta-Fusion (`fusion_stacking_kd_convnext_v6`, `fusion_stacking_ens2_convnext_v6`):
       - L2 LogisticRegression on 20 clip features `[r1_mean, r1_peak, r2_mean, r2_peak, r1_ent, r2_ent, log_dur, kp_cov]`
       - Strictly fitted on `fold != f` with hard session-disjoint assertions!

Saves:
  - `summary_v6_fusion.json`
  - `v6_calibration.json` (deployment config consumed by `scripts/predict_v6_a100.py --calib`)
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

DEFAULT_WORK = Path(os.environ.get("V6_WORK_DIR", "/content/work_v6"))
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
        if "v6_fold" not in item and "v5_fold" in item:
            item["v6_fold"] = int(item["v5_fold"])
        out.append(item)
    return out


def _make_subsets(recs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        "pure_individual_all": recs,
        "v4_val_ood_clean": [r for r in recs if r.get("in_v4_val_ood_clean")],
        "v4_val_total_ood": [r for r in recs if r.get("in_v4_val_total_ood")],
    }


def _eval_single_route_v6(
    recs: list[dict[str, Any]],
    *,
    fold_key: str = "v6_fold",
) -> tuple[dict[str, Any], dict[str, Any]]:
    from mouse_behavior.v6_pure_individual import (
        evaluate_v6_predictions,
        fit_v6_nested_oof_calibration,
    )

    cal_mean = fit_v6_nested_oof_calibration(recs, fold_key=fold_key, tune_mil=False)
    cal_mil = fit_v6_nested_oof_calibration(recs, fold_key=fold_key, tune_mil=True)
    subsets = _make_subsets(recs)

    metrics = {
        "clip_mean": {
            name: evaluate_v6_predictions(
                sub, per_fold_calibs=cal_mean["per_fold_calibs"], fold_key=fold_key, decoding_mode="mean"
            )
            for name, sub in subsets.items()
        },
        "context_mil": {
            name: evaluate_v6_predictions(
                sub, per_fold_calibs=cal_mil["per_fold_calibs"], fold_key=fold_key, decoding_mode="context_mil"
            )
            for name, sub in subsets.items()
        },
    }
    calib_info = {
        "deploy_calib_mean": cal_mean["deploy_calib"],
        "deploy_calib_context_mil": cal_mil["deploy_calib"],
        "per_fold_calibs_mean": {str(k): v for k, v in cal_mean["per_fold_calibs"].items()},
        "per_fold_calibs_context_mil": {str(k): v for k, v in cal_mil["per_fold_calibs"].items()},
    }
    return metrics, calib_info


def _eval_linear_fusion_pair_v6(
    r1_recs: list[dict[str, Any]],
    r2_recs: list[dict[str, Any]],
    *,
    fold_key: str = "v6_fold",
    alpha_grid: tuple[float, ...],
) -> tuple[dict[str, Any], dict[str, Any]]:
    from mouse_behavior.v6_pure_individual import (
        evaluate_v6_predictions,
        fit_v6_nested_linear_fusion,
    )

    fus = fit_v6_nested_linear_fusion(
        r1_recs, r2_recs, fold_key=fold_key, alpha_grid=alpha_grid, tune_mil=True
    )
    subs_mean = _make_subsets(fus["nested_oof_records_mean"])
    subs_mil = _make_subsets(fus["nested_oof_records_mil"])

    metrics = {
        "clip_mean": {
            name: evaluate_v6_predictions(
                sub,
                per_fold_calibs=fus["per_fold_calibs_mean"],
                fold_key=fold_key,
                decoding_mode="mean",
                strict_calib_isolation=True,
            )
            for name, sub in subs_mean.items()
        },
        "context_mil": {
            name: evaluate_v6_predictions(
                sub,
                per_fold_calibs=fus["per_fold_calibs_mil"],
                fold_key=fold_key,
                decoding_mode="context_mil",
                strict_calib_isolation=True,
            )
            for name, sub in subs_mil.items()
        },
    }
    calib_info = {
        "deploy_alpha_mean": fus["deploy_fusion_mean"]["alpha"],
        "deploy_alpha_context_mil": fus["deploy_fusion_mil"]["alpha"],
        "deploy_calib_mean": fus["deploy_fusion_mean"]["calib"],
        "deploy_calib_context_mil": fus["deploy_fusion_mil"]["calib"],
        "per_fold_alphas_mean": {str(k): v["alpha_mean"] for k, v in fus["per_fold_fusion"].items()},
        "per_fold_alphas_context_mil": {str(k): v["alpha_context_mil"] for k, v in fus["per_fold_fusion"].items()},
    }
    return metrics, calib_info


def _eval_stacking_fusion_pair_v6(
    r1_recs: list[dict[str, Any]],
    r2_recs: list[dict[str, Any]],
    *,
    fold_key: str = "v6_fold",
    c_grid: tuple[float, ...],
    peak_frac: float = 0.35,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from mouse_behavior.v6_pure_individual import (
        evaluate_v6_predictions,
        fit_v6_nested_stacking_fusion,
    )

    stk = fit_v6_nested_stacking_fusion(
        r1_recs, r2_recs, fold_key=fold_key, c_grid=c_grid, peak_frac=peak_frac
    )
    subs = _make_subsets(stk["nested_oof_records"])
    metrics = {
        "stacking_clip": {
            name: evaluate_v6_predictions(
                sub,
                per_fold_calibs=stk["per_fold_calibs"],
                fold_key=fold_key,
                decoding_mode="mean",
                strict_calib_isolation=True,
            )
            for name, sub in subs.items()
        }
    }
    info = {
        "feature_names": stk["feature_names"],
        "deploy_model": stk["deploy_model"],
        "deploy_calib": stk["deploy_calib"],
        "per_fold_C": {str(k): v["C"] for k, v in stk["per_fold_models"].items()},
    }
    return metrics, info


def _extract_headline_row(model_metrics: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dec_mode, sub_dict in model_metrics.items():
        out[dec_mode] = {}
        for sub_name in ("pure_individual_all", "v4_val_ood_clean", "v4_val_total_ood"):
            sd = sub_dict.get(sub_name) or {}
            raw_cl = (sd.get("raw") or {}).get("clip_level") or {}
            cal_cl = (sd.get("calibrated") or {}).get("clip_level") or {}
            out[dec_mode][sub_name] = {
                "raw_3t": raw_cl.get("macro_3target"),
                "raw_4w": raw_cl.get("macro_4way"),
                "cal_3t": cal_cl.get("macro_3target"),
                "cal_4w": cal_cl.get("macro_4way"),
            }
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate V6 Pure-Individual Route 1 + Route 2 Fusion: "
            "Clip-Mean & Context-MIL decoding, Linear Alpha Fusion & Nested-OOF Stacking Meta-Fusion."
        )
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--r1-oof-dir", type=Path, default=None)
    parser.add_argument("--r2-oof-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--alpha-grid",
        type=str,
        default="0.0,0.1,0.2,0.3,0.4,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,1.0",
        help="Comma-separated grid of Route 1 weights alpha (Route 2 gets 1 - alpha).",
    )
    parser.add_argument(
        "--stacking-c-grid",
        type=str,
        default="0.1,0.3,1.0,3.0",
        help="Comma-separated L2 LogisticRegression C grid for nested-OOF stacking meta-fusion.",
    )
    parser.add_argument("--stacking-peak-frac", type=float, default=0.35)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    work_dir: Path = args.work_dir
    _bootstrap_repo(work_dir, args.repo_dir)

    v6_base = work_dir / "runs" / "v6_pure_individual"
    r1_oof_dir = args.r1_oof_dir if args.r1_oof_dir is not None else (v6_base / "route1_multimodal" / "oof_predictions")
    r2_oof_dir = args.r2_oof_dir if args.r2_oof_dir is not None else (v6_base / "route2_vision" / "oof_predictions")
    out_dir = args.out_dir if args.out_dir is not None else (v6_base / "fusion")
    out_dir.mkdir(parents=True, exist_ok=True)

    from mouse_behavior.v6_pure_individual import align_v6_oof_pair, verify_v6_zero_leakage

    alpha_grid = tuple(float(x.strip()) for x in args.alpha_grid.split(",") if x.strip())
    c_grid = tuple(float(x.strip()) for x in args.stacking_c_grid.split(",") if x.strip())

    p_r2 = r2_oof_dir / "oof_convnext_tsm_v6.pt"
    p_r1_ens2 = r1_oof_dir / "oof_ens2_v6.pt"
    p_r1_kd = r1_oof_dir / "oof_student_kd_v6.pt"

    if not p_r2.is_file():
        raise FileNotFoundError(f"Missing V6 Route 2 OOF predictions: {p_r2}")
    if not p_r1_ens2.is_file() and not p_r1_kd.is_file():
        raise FileNotFoundError(f"Missing V6 Route 1 OOF predictions under {r1_oof_dir}")

    r2_conv = _load_oof_records(p_r2)
    r1_ens2 = _load_oof_records(p_r1_ens2) if p_r1_ens2.is_file() else None
    r1_kd = _load_oof_records(p_r1_kd) if p_r1_kd.is_file() else None

    # Verify strict V6 pure-individual purity (0 social) + zero leakage + exact fold alignment
    leak_r2 = verify_v6_zero_leakage(r2_conv, fold_key="v6_fold")
    if r1_ens2 is not None:
        verify_v6_zero_leakage(r1_ens2, fold_key="v6_fold")
        align_v6_oof_pair(r1_ens2, r2_conv, fold_key="v6_fold")
    if r1_kd is not None:
        verify_v6_zero_leakage(r1_kd, fold_key="v6_fold")
        align_v6_oof_pair(r1_kd, r2_conv, fold_key="v6_fold")

    results: dict[str, Any] = {}
    calib_profiles: dict[str, Any] = {}
    stacking_models: dict[str, Any] = {}
    nested_diag: dict[str, Any] = {}

    # 1. Route 2 standalone
    r2_m, r2_cal = _eval_single_route_v6(r2_conv, fold_key="v6_fold")
    results["route2_convnext_tsm_v6"] = r2_m
    calib_profiles["route2_mean"] = r2_cal["deploy_calib_mean"]
    calib_profiles["route2"] = r2_cal["deploy_calib_context_mil"]

    # 2. Route 1 KD + Linear Fusion + Stacking Meta-Fusion
    if r1_kd is not None:
        kd_m, kd_cal = _eval_single_route_v6(r1_kd, fold_key="v6_fold")
        results["route1_student_kd_v6"] = kd_m
        calib_profiles["route1_kd_mean"] = kd_cal["deploy_calib_mean"]
        calib_profiles["route1_kd"] = kd_cal["deploy_calib_context_mil"]

        fkd_m, fkd_cal = _eval_linear_fusion_pair_v6(r1_kd, r2_conv, fold_key="v6_fold", alpha_grid=alpha_grid)
        results["fusion_linear_kd_convnext_v6"] = fkd_m
        calib_profiles["fusion_kd_mean"] = fkd_cal["deploy_calib_mean"]
        calib_profiles["fusion_kd"] = fkd_cal["deploy_calib_context_mil"]

        skd_m, skd_info = _eval_stacking_fusion_pair_v6(
            r1_kd, r2_conv, fold_key="v6_fold", c_grid=c_grid, peak_frac=args.stacking_peak_frac
        )
        results["fusion_stacking_kd_convnext_v6"] = skd_m
        stacking_models["fusion_stacking_kd"] = {
            "model": skd_info["deploy_model"],
            "calib": skd_info["deploy_calib"],
        }
        nested_diag["fusion_kd"] = {
            "linear_deploy_alpha_mean": fkd_cal["deploy_alpha_mean"],
            "linear_deploy_alpha_context_mil": fkd_cal["deploy_alpha_context_mil"],
            "linear_per_fold_alphas_mean": fkd_cal["per_fold_alphas_mean"],
            "linear_per_fold_alphas_context_mil": fkd_cal["per_fold_alphas_context_mil"],
            "stacking_per_fold_C": skd_info["per_fold_C"],
            "stacking_deploy_C": skd_info["deploy_model"]["C"],
        }

    # 3. Route 1 Ens2 + Linear Fusion + Stacking Meta-Fusion
    if r1_ens2 is not None:
        ens_m, ens_cal = _eval_single_route_v6(r1_ens2, fold_key="v6_fold")
        results["route1_ens2_v6"] = ens_m
        calib_profiles["route1_ens2_mean"] = ens_cal["deploy_calib_mean"]
        calib_profiles["route1_ens2"] = ens_cal["deploy_calib_context_mil"]

        fens_m, fens_cal = _eval_linear_fusion_pair_v6(r1_ens2, r2_conv, fold_key="v6_fold", alpha_grid=alpha_grid)
        results["fusion_linear_ens2_convnext_v6"] = fens_m
        calib_profiles["fusion_ens2_mean"] = fens_cal["deploy_calib_mean"]
        calib_profiles["fusion_ens2"] = fens_cal["deploy_calib_context_mil"]

        sens_m, sens_info = _eval_stacking_fusion_pair_v6(
            r1_ens2, r2_conv, fold_key="v6_fold", c_grid=c_grid, peak_frac=args.stacking_peak_frac
        )
        results["fusion_stacking_ens2_convnext_v6"] = sens_m
        stacking_models["fusion_stacking_ens2"] = {
            "model": sens_info["deploy_model"],
            "calib": sens_info["deploy_calib"],
        }
        nested_diag["fusion_ens2"] = {
            "linear_deploy_alpha_mean": fens_cal["deploy_alpha_mean"],
            "linear_deploy_alpha_context_mil": fens_cal["deploy_alpha_context_mil"],
            "linear_per_fold_alphas_mean": fens_cal["per_fold_alphas_mean"],
            "linear_per_fold_alphas_context_mil": fens_cal["per_fold_alphas_context_mil"],
            "stacking_per_fold_C": sens_info["per_fold_C"],
            "stacking_deploy_C": sens_info["deploy_model"]["C"],
        }

    headline = {m_name: _extract_headline_row(m_data) for m_name, m_data in results.items()}

    calibration_config = {
        "schema": "mouse_behavior_v6_calibration_v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "classes_4way": ["grooming", "rear_climb", "static", "moving"],
        "n_clips_oof": len(r2_conv),
        "default_profiles": {
            "route1": "route1_kd" if "route1_kd" in calib_profiles else "route1_ens2",
            "route2": "route2",
            "fusion": "fusion_kd" if "fusion_kd" in calib_profiles else "fusion_ens2",
        },
        "profiles": calib_profiles,
        "stacking_meta_models": stacking_models,
        "nested_fusion_diagnostics": nested_diag,
    }

    summary = {
        "schema": "v6_fusion_summary_v1",
        "wall_s": round(time.perf_counter() - t0, 2),
        "classes_4way": ["grooming", "rear_climb", "static", "moving"],
        "n_clips_aligned": len(r2_conv),
        "alpha_grid": list(alpha_grid),
        "stacking_c_grid": list(c_grid),
        "stacking_peak_frac": args.stacking_peak_frac,
        "zero_leakage_report": leak_r2,
        "headline_comparison": headline,
        "nested_fusion_diagnostics": nested_diag,
        "models": results,
    }

    calib_path = out_dir / "v6_calibration.json"
    summary_path = out_dir / "summary_v6_fusion.json"
    calib_path.write_text(json.dumps(calibration_config, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    v6_base.mkdir(parents=True, exist_ok=True)
    if out_dir.resolve() != v6_base.resolve():
        shutil.copy2(calib_path, v6_base / "v6_calibration.json")
        shutil.copy2(summary_path, v6_base / "summary_v6_fusion.json")
    if work_dir.is_dir() and work_dir.resolve() != out_dir.resolve():
        shutil.copy2(calib_path, work_dir / "v6_calibration.json")
        shutil.copy2(summary_path, work_dir / "summary_v6_fusion.json")

    print("V6_FUSION_EVAL_COMPLETE", json.dumps(headline, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
