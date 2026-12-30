"""Benchmark training on F:\\人工数据集 (4-Fold Session CV + Full) and Val on F:\\启发式数据集."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mouse_behavior.group_data import GROUP_LABEL_NAMES
from mouse_behavior.group_features import EDGE_FEAT_DIM, HYPER_FEAT_DIM, NODE_FEAT_DIM
from mouse_behavior.group_train import (
    apply_logit_calibration,
    assign_session_fold,
    compute_classification_metrics,
    fit_temperature_and_prior_calibration,
    predict_logits,
    train_one_model,
    tune_thresholds_on_oof,
)


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "st_hypergraph_transformer": {"dim": 64, "num_heads": 4, "num_graph_layers": 2, "dropout": 0.2},
    "mstcn_hyperpool": {"dim": 64, "dropout": 0.2},
    "skeletr_long_window": {"dim": 64, "num_heads": 4, "num_layers": 2, "dropout": 0.2},
}


def run_4fold_cv(
    model_name: str,
    train_samples: list[dict[str, Any]],
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], list[float], dict[str, Any]]:
    fold_ids = [assign_session_fold(s["session_id"]) for s in train_samples]
    oof_logits = np.zeros((len(train_samples), len(GROUP_LABEL_NAMES)), dtype=np.float32)
    y_true = np.array([int(s["label_id"]) for s in train_samples], dtype=np.int64)

    for fold in range(4):
        tr = [s for s, f in zip(train_samples, fold_ids) if f != fold]
        va_idx = [i for i, f in enumerate(fold_ids) if f == fold]
        va = [train_samples[i] for i in va_idx]
        mdl, _ = train_one_model(
            model_name,
            tr,
            va,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed + fold,
            model_kwargs=MODEL_SPECS[model_name],
        )
        oof_logits[va_idx] = predict_logits(mdl, va, device, batch_size=batch_size)

    raw_probs = apply_logit_calibration(oof_logits, None)
    raw_metrics = compute_classification_metrics(y_true, raw_probs)
    oof_calib = fit_temperature_and_prior_calibration(oof_logits, y_true)
    oof_probs = apply_logit_calibration(oof_logits, oof_calib)
    cal_argmax_metrics = compute_classification_metrics(y_true, oof_probs)
    oof_thr = tune_thresholds_on_oof(oof_probs, y_true)
    tuned_metrics = compute_classification_metrics(y_true, oof_probs, thresholds=oof_thr)
    return (
        oof_logits,
        oof_probs,
        oof_calib,
        oof_thr,
        {
            "raw_argmax": raw_metrics,
            "calibrated_argmax": cal_argmax_metrics,
            "oof_tuned": tuned_metrics,
        },
    )


def _load_cached_samples(cache_dir: Path, stem: str) -> list[dict[str, Any]]:
    pkl_path = cache_dir / f"{stem}.pkl"
    if pkl_path.is_file():
        with pkl_path.open("rb") as f:
            return pickle.load(f)
    pt_path = cache_dir / f"{stem}.pt"
    if pt_path.is_file():
        return torch.load(pt_path, map_location="cpu", weights_only=False)
    raise FileNotFoundError(f"Missing {pkl_path} or {pt_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and benchmark group models.")
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "runs" / "group_v2" / "cache"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "group_v2"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of models to run.")
    parser.add_argument("--finalize-ensemble", action="store_true", help="Compute ensemble from saved OOF/Val probs.")
    args = parser.parse_args()

    device = torch.device(args.device)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_samples = _load_cached_samples(cache_dir, "train_samples")
    val_samples = _load_cached_samples(cache_dir, "val_samples")

    y_train = np.array([int(s["label_id"]) for s in train_samples], dtype=np.int64)
    y_val = np.array([int(s["label_id"]) for s in val_samples], dtype=np.int64)

    summary_path = out_dir / "benchmark_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["updated_at"] = datetime.now(timezone.utc).isoformat()
    else:
        summary = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "feature_dims": {"node": NODE_FEAT_DIM, "edge": EDGE_FEAT_DIM, "hyper": HYPER_FEAT_DIM},
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "models": {},
        }

    selected_models = args.models if args.models else list(MODEL_SPECS.keys())
    for model_name in selected_models:
        if model_name not in MODEL_SPECS:
            raise ValueError(f"Unknown model {model_name!r}")
        m_kwargs = {
            **MODEL_SPECS[model_name],
            "node_dim": NODE_FEAT_DIM,
            "edge_dim": EDGE_FEAT_DIM,
            "hyper_dim": HYPER_FEAT_DIM,
        }
        print(f"\n=== Benchmarking {model_name} (dim={m_kwargs['dim']}, epochs={args.epochs}) ===", flush=True)
        oof_logits, oof_probs, oof_calib, oof_thr, cv_report = run_4fold_cv(
            model_name,
            train_samples,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        print(
            f"  [4-Fold CV OOF] raw_macro_f1_4={cv_report['raw_argmax']['macro_f1_4']:.4f} | "
            f"cal_macro_f1_4={cv_report['calibrated_argmax']['macro_f1_4']:.4f} | "
            f"tuned_macro_f1_4={cv_report['oof_tuned']['macro_f1_4']:.4f} | "
            f"pr_auc_4={cv_report['oof_tuned']['macro_pr_auc_4']:.4f} | "
            f"calib={oof_calib} | thr={oof_thr}",
            flush=True,
        )

        ckpt_dir = out_dir / model_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        seed_logits = []
        seed_probs = []
        ckpt_paths = []
        for s_off in range(3):
            print(f"  Training full seed {s_off+1}/3...", flush=True)
            mdl, train_info = train_one_model(
                model_name,
                train_samples,
                None,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seed=args.seed + 100 + s_off,
                model_kwargs=m_kwargs,
            )
            ckpt_path = ckpt_dir / f"seed_{s_off}.pt"
            torch.save(
                {
                    "model_name": model_name,
                    "model_kwargs": m_kwargs,
                    "state_dict": mdl.state_dict(),
                    "oof_calibration": oof_calib,
                    "oof_thresholds": oof_thr,
                    "label_names": GROUP_LABEL_NAMES,
                    "train_info": train_info,
                },
                ckpt_path,
            )
            ckpt_paths.append(str(ckpt_path))
            lg = predict_logits(mdl, val_samples, device, batch_size=args.batch_size)
            seed_logits.append(lg)
            seed_probs.append(apply_logit_calibration(lg, oof_calib))

        val_logits = np.mean(seed_logits, axis=0)
        val_probs = np.mean(seed_probs, axis=0)
        np.save(ckpt_dir / "oof_logits.npy", oof_logits)
        np.save(ckpt_dir / "oof_probs.npy", oof_probs)
        np.save(ckpt_dir / "val_logits.npy", val_logits)
        np.save(ckpt_dir / "val_probs.npy", val_probs)

        val_raw = compute_classification_metrics(y_val, apply_logit_calibration(val_logits, None))
        val_cal = compute_classification_metrics(y_val, val_probs)
        val_tuned = compute_classification_metrics(y_val, val_probs, thresholds=oof_thr)
        print(
            f"  [External Val F:\\启发式数据集] raw_macro_f1_4={val_raw['macro_f1_4']:.4f} | "
            f"cal_macro_f1_4={val_cal['macro_f1_4']:.4f} | "
            f"oof_thr_macro_f1_4={val_tuned['macro_f1_4']:.4f} | pr_auc_4={val_tuned['macro_pr_auc_4']:.4f}",
            flush=True,
        )
        for cname in GROUP_LABEL_NAMES:
            pc = val_tuned["per_class"][cname]
            print(f"    {cname:12s}: P={pc['precision']:.3f} R={pc['recall']:.3f} F1={pc['f1']:.3f} AP={pc['pr_auc']:.3f} (n={pc['support']})", flush=True)

        summary["models"][model_name] = {
            "params": int(sum(p.numel() for p in mdl.parameters())),
            "checkpoints": ckpt_paths,
            "oof_calibration": oof_calib,
            "oof_thresholds": oof_thr,
            "cv_4fold": cv_report,
            "external_val_raw_argmax": val_raw,
            "external_val_calibrated_argmax": val_cal,
            "external_val_oof_thresholds": val_tuned,
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    st_dir = out_dir / "st_hypergraph_transformer"
    ms_dir = out_dir / "mstcn_hyperpool"
    if (args.finalize_ensemble or args.models is None) and (st_dir / "oof_probs.npy").is_file() and (ms_dir / "oof_probs.npy").is_file():
        ens_oof = 0.65 * np.load(st_dir / "oof_probs.npy") + 0.35 * np.load(ms_dir / "oof_probs.npy")
        ens_thr = tune_thresholds_on_oof(ens_oof, y_train)
        ens_val = 0.65 * np.load(st_dir / "val_probs.npy") + 0.35 * np.load(ms_dir / "val_probs.npy")
        ens_cv_tuned = compute_classification_metrics(y_train, ens_oof, thresholds=ens_thr)
        ens_val_raw = compute_classification_metrics(y_val, ens_val)
        ens_val_tuned = compute_classification_metrics(y_val, ens_val, thresholds=ens_thr)
        summary["ensemble_hypergraph_mstcn"] = {
            "weights": {"st_hypergraph_transformer": 0.65, "mstcn_hyperpool": 0.35},
            "oof_thresholds": ens_thr,
            "cv_4fold_tuned": ens_cv_tuned,
            "external_val_raw_argmax": ens_val_raw,
            "external_val_oof_thresholds": ens_val_tuned,
        }
        print("\n=== Ensemble (0.65*STHyperGraphTransformer + 0.35*MSTCNHyperPool) ===", flush=True)
        print(f"  CV 4-Fold tuned macro_f1_4={ens_cv_tuned['macro_f1_4']:.4f} | thr={ens_thr}", flush=True)
        print(f"  External Val raw_macro_f1_4={ens_val_raw['macro_f1_4']:.4f} | oof_thr_macro_f1_4={ens_val_tuned['macro_f1_4']:.4f} | pr_auc_4={ens_val_raw['macro_pr_auc_4']:.4f}", flush=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nSaved benchmark summary to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
