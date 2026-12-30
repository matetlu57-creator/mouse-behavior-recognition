"""Train Group v3 dual deep models, MonotonicPhysicsGBDT, and PerBehaviorFusion (4-fold CV + 3-seed full)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mouse_behavior.group_data import DATASET_BEHAVIOR_NAMES
from mouse_behavior.group_features_v3 import extract_physics_tabular_v3
from mouse_behavior.group_models_v3 import (
    DEFAULT_SYNTH_MULTIPLIERS,
    MonotonicPhysicsGBDTEnsemble,
    PerBehaviorFusionModel,
    build_group_v3_model,
    load_or_refit_gbdt_v3,
)
from mouse_behavior.group_train import assign_session_fold
from mouse_behavior.group_train_v3 import compute_v3_metrics, predict_v3_ovr_probs, train_one_v3_model


def _decode_ovr_argmax(ovr_probs: np.ndarray, threshold: float = 0.50) -> np.ndarray:
    best_cls = np.argmax(ovr_probs, axis=1) + 1
    best_val = np.max(ovr_probs, axis=1)
    return np.where(best_val >= threshold, best_cls, 0).astype(np.int64)


def _sample_lower_bound_mask(sample: dict[str, Any]) -> np.ndarray:
    """Return [4] bool mask enforcing biological lower bounds for the 4 positive behaviors."""
    dur = float(sample.get("duration_s", 0.0))
    c = sample["center_xy"].astype(np.float32)
    m = sample["valid_mask"].astype(bool)
    k_cnt, t_len = c.shape[:2]

    diff = c[:, None, :, :] - c[None, :, :, :]
    dist = np.linalg.norm(diff, axis=-1) * 4.75
    tri = np.triu(np.ones((k_cnt, k_cnt), dtype=bool), k=1)[..., None]
    pm = (m[:, None, :] & m[None, :, :]) & tri
    q = max(2, t_len // 4)
    sv = dist[:, :, :q][pm[:, :, :q]]
    ev = dist[:, :, -q:][pm[:, :, -q:]]
    if len(sv) > 0 and len(ev) > 0:
        d_start, d_end = float(np.mean(sv)), float(np.mean(ev))
        delta_cm = d_end - d_start
        sep_ratio = d_end / max(d_start, 1e-4)
    else:
        delta_cm, sep_ratio = 0.0, 1.0

    k_obs = m.sum(axis=0)
    vt = np.flatnonzero(k_obs >= 1)
    if len(vt) >= 2:
        cent = (c * m[..., None]).sum(axis=0) / np.maximum(k_obs[:, None], 1)
        seq = cent[vt]
        net_d = float(np.linalg.norm(seq[-1] - seq[0]))
        path_d = float(np.linalg.norm(np.diff(seq, axis=0), axis=-1).sum())
        c_straight = float(np.clip(net_d / max(path_d, 1e-5), 0.0, 1.0)) if path_d > 1e-3 else 0.0
    else:
        c_straight = 0.0

    ok_sc = dur >= 2.95
    ok_hu = dur >= 4.85
    ok_gl = (dur >= 2.95) and (c_straight >= 0.55) and (delta_cm <= 4.0) and (sep_ratio <= 1.30)
    ok_di = dur >= 4.85
    return np.array([ok_sc, ok_hu, ok_gl, ok_di], dtype=bool)


def _decode_with_lower_bound_gates(
    fusion_model: PerBehaviorFusionModel,
    ovr_probs: np.ndarray,
    samples: list[dict[str, Any]],
) -> np.ndarray:
    gate_mask = np.stack([_sample_lower_bound_mask(s) for s in samples], axis=0)
    masked_probs = np.where(gate_mask, ovr_probs, 0.0).astype(np.float32)
    preds, _ = fusion_model.decode_5class(masked_probs)
    return preds


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Group v3 models and per-behavior fusion.")
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "runs" / "group_v3" / "cache"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "group_v3"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--ssl-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.22)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-val", action="store_true", help="Skip loading/evaluating val_samples.pkl during cloud training.")
    parser.add_argument("--eval-val-only", action="store_true", help="Run pure inference on val_samples.pkl using saved weights.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    if args.eval_val_only:
        with (cache_dir / "val_samples.pkl").open("rb") as f:
            val_samples: list[dict[str, Any]] = pickle.load(f)
        y_val = np.asarray([int(s["label_id"]) for s in val_samples], dtype=np.int64)
        x_tab_val = np.stack([extract_physics_tabular_v3(s) for s in val_samples], axis=0)

        def _predict_backbone_ensemble(sub_dir: Path) -> np.ndarray:
            ckpts = sorted(sub_dir.glob("seed_*.pt"))
            if not ckpts:
                raise FileNotFoundError(f"No checkpoints found in {sub_dir}")
            probs_list = []
            for cp in ckpts:
                ckpt = torch.load(cp, map_location="cpu", weights_only=False)
                m = build_group_v3_model(
                    ckpt["model_name"],
                    dim=int(ckpt.get("dim", args.dim)),
                    dropout=float(ckpt.get("dropout", args.dropout)),
                ).to(dev).eval()
                m.load_state_dict(ckpt["state_dict"])
                p_ovr, _, _ = predict_v3_ovr_probs(m, val_samples, device=dev, batch_size=64)
                probs_list.append(p_ovr)
            return np.mean(probs_list, axis=0).astype(np.float32)

        p_hg_val = _predict_backbone_ensemble(out_dir / "st_hypergraph_v3")
        p_ms_val = _predict_backbone_ensemble(out_dir / "mstcn_hyperpool_v3")
        fusion_cfg = json.loads((out_dir / "fusion_config_v3.json").read_text(encoding="utf-8"))
        fusion_model = PerBehaviorFusionModel(fusion_cfg)
        gbdt_full = load_or_refit_gbdt_v3(
            out_dir / "gbdt_v3.pkl",
            cache_dir / "train_samples.pkl",
            out_dir / "gbdt_config_v3.json",
        )
        p_gbdt_val = gbdt_full.predict_ovr_probs(x_tab_val)
        p_fused_val = fusion_model.fuse_ovr_probs(p_hg_val, p_ms_val, p_gbdt_val)
        preds_fused_val, _ = fusion_model.decode_5class(p_fused_val)
        preds_fused_gated = _decode_with_lower_bound_gates(fusion_model, p_fused_val, val_samples)

        val_metrics = {
            "st_hypergraph_v3": compute_v3_metrics(p_hg_val, y_val, _decode_ovr_argmax(p_hg_val)),
            "mstcn_hyperpool_v3": compute_v3_metrics(p_ms_val, y_val, _decode_ovr_argmax(p_ms_val)),
            "monotonic_physics_gbdt": compute_v3_metrics(p_gbdt_val, y_val, _decode_ovr_argmax(p_gbdt_val)),
            "per_behavior_fusion": compute_v3_metrics(p_fused_val, y_val, preds_fused_val),
            "per_behavior_fusion_gated": compute_v3_metrics(p_fused_val, y_val, preds_fused_gated),
        }
        np.save(out_dir / "val_hg_probs.npy", p_hg_val)
        np.save(out_dir / "val_mstcn_probs.npy", p_ms_val)
        np.save(out_dir / "val_gbdt_probs.npy", p_gbdt_val)
        np.save(out_dir / "val_fused_probs.npy", p_fused_val)

        summary_path = out_dir / "benchmark_v3_summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            summary = {"schema": "group_v3_benchmark_summary_v1", "behavior_names": list(DATASET_BEHAVIOR_NAMES)}
        summary["val_metrics"] = val_metrics
        summary["val_eval_at"] = datetime.now(timezone.utc).isoformat()
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"External Val Macro F1: HG={val_metrics['st_hypergraph_v3']['macro_f1_4pos']} | "
            f"MSTCN={val_metrics['mstcn_hyperpool_v3']['macro_f1_4pos']} | "
            f"GBDT={val_metrics['monotonic_physics_gbdt']['macro_f1_4pos']} | "
            f"FUSION={val_metrics['per_behavior_fusion']['macro_f1_4pos']} "
            f"(PR-AUC={val_metrics['per_behavior_fusion']['macro_pr_auc_4pos']})",
            flush=True,
        )
        return 0

    with (cache_dir / "train_samples.pkl").open("rb") as f:
        train_samples: list[dict[str, Any]] = pickle.load(f)
    with (cache_dir / "ssl_samples.pkl").open("rb") as f:
        ssl_samples: list[dict[str, Any]] = pickle.load(f)
    val_samples = None
    if not args.skip_val:
        with (cache_dir / "val_samples.pkl").open("rb") as f:
            val_samples = pickle.load(f)

    n_tr = len(train_samples)
    y_train = np.asarray([int(s["label_id"]) for s in train_samples], dtype=np.int64)
    y_val = np.asarray([int(s["label_id"]) for s in val_samples], dtype=np.int64) if val_samples is not None else None
    folds = np.asarray([assign_session_fold(s["session_id"]) for s in train_samples], dtype=np.int64)
    ssl_folds = np.asarray([assign_session_fold(s["session_id"]) for s in ssl_samples], dtype=np.int64)

    x_tab_train = np.stack([extract_physics_tabular_v3(s) for s in train_samples], axis=0)
    x_tab_val = np.stack([extract_physics_tabular_v3(s) for s in val_samples], axis=0) if val_samples is not None else None

    print(
        f"Loaded v3 cache: train={n_tr}, ssl={len(ssl_samples)}, val={len(val_samples) if val_samples is not None else 'skipped'}, device={dev}",
        flush=True,
    )

    p_hg_oof = np.zeros((n_tr, 4), dtype=np.float32)
    p_ms_oof = np.zeros((n_tr, 4), dtype=np.float32)
    p_gbdt_oof = np.zeros((n_tr, 4), dtype=np.float32)

    # 1) Strict 4-Fold Session-Grouped CV (Train-only, zero Val leakage)
    for fold_idx in range(4):
        tr_idx = np.flatnonzero(folds != fold_idx)
        va_idx = np.flatnonzero(folds == fold_idx)
        tr_sub = [train_samples[i] for i in tr_idx]
        va_sub = [train_samples[i] for i in va_idx]
        ssl_sub = [ssl_samples[i] for i in np.flatnonzero(ssl_folds != fold_idx)]

        print(f"--- Fold {fold_idx} | tr={len(tr_sub)}, va={len(va_sub)}, ssl={len(ssl_sub)} ---", flush=True)
        res_hg = train_one_v3_model(
            "st_hypergraph_v3",
            build_group_v3_model,
            tr_sub,
            ssl_sub,
            val_samples=va_sub,
            device=dev,
            epochs=args.epochs,
            ssl_epochs=args.ssl_epochs,
            batch_size=args.batch_size,
            seed=args.seed + fold_idx * 10,
            dim=args.dim,
            dropout=args.dropout,
        )
        p_hg_oof[va_idx] = res_hg["val_ovr_probs"]

        res_ms = train_one_v3_model(
            "mstcn_hyperpool_v3",
            build_group_v3_model,
            tr_sub,
            ssl_sub,
            val_samples=va_sub,
            device=dev,
            epochs=args.epochs,
            ssl_epochs=args.ssl_epochs,
            batch_size=args.batch_size,
            seed=args.seed + 100 + fold_idx * 10,
            dim=args.dim,
            dropout=args.dropout,
        )
        p_ms_oof[va_idx] = res_ms["val_ovr_probs"]

        gbdt_fold = MonotonicPhysicsGBDTEnsemble(seed=args.seed + 200 + fold_idx * 10).fit_from_samples(
            tr_sub,
            synth_multipliers=DEFAULT_SYNTH_MULTIPLIERS,
            seed=args.seed + 200 + fold_idx * 10,
            n_seeds=3,
        )
        p_gbdt_oof[va_idx] = gbdt_fold.predict_ovr_probs(x_tab_train[va_idx])

    # 2) Fit PerBehaviorFusion strictly on Train OOF
    fusion_model, fusion_cfg = PerBehaviorFusionModel.fit_from_oof(
        y_train, p_hg_oof, p_ms_oof, p_gbdt_oof
    )
    p_fused_oof = fusion_model.fuse_ovr_probs(p_hg_oof, p_ms_oof, p_gbdt_oof)
    preds_fused_oof, _ = fusion_model.decode_5class(p_fused_oof)
    preds_fused_oof_gated = _decode_with_lower_bound_gates(fusion_model, p_fused_oof, train_samples)

    oof_metrics = {
        "st_hypergraph_v3": compute_v3_metrics(p_hg_oof, y_train, _decode_ovr_argmax(p_hg_oof)),
        "mstcn_hyperpool_v3": compute_v3_metrics(p_ms_oof, y_train, _decode_ovr_argmax(p_ms_oof)),
        "monotonic_physics_gbdt": compute_v3_metrics(p_gbdt_oof, y_train, _decode_ovr_argmax(p_gbdt_oof)),
        "per_behavior_fusion": compute_v3_metrics(p_fused_oof, y_train, preds_fused_oof),
        "per_behavior_fusion_gated": compute_v3_metrics(p_fused_oof, y_train, preds_fused_oof_gated),
    }
    print(
        f"Train 4-Fold OOF Macro F1: HG={oof_metrics['st_hypergraph_v3']['macro_f1_4pos']} | "
        f"MSTCN={oof_metrics['mstcn_hyperpool_v3']['macro_f1_4pos']} | "
        f"GBDT={oof_metrics['monotonic_physics_gbdt']['macro_f1_4pos']} | "
        f"FUSION={oof_metrics['per_behavior_fusion']['macro_f1_4pos']} "
        f"(PR-AUC={oof_metrics['per_behavior_fusion']['macro_pr_auc_4pos']})",
        flush=True,
    )

    # 3) Full Train 3-seed ensemble for both neural backbones + 5-seed bagged GBDT
    hg_dir = out_dir / "st_hypergraph_v3"
    ms_dir = out_dir / "mstcn_hyperpool_v3"
    hg_dir.mkdir(parents=True, exist_ok=True)
    ms_dir.mkdir(parents=True, exist_ok=True)

    p_hg_val_seeds = []
    p_ms_val_seeds = []
    for s_idx in range(args.n_seeds):
        cur_seed = args.seed + s_idx
        print(f"--- Full Train Seed {s_idx} (seed={cur_seed}) ---", flush=True)
        res_hg_f = train_one_v3_model(
            "st_hypergraph_v3",
            build_group_v3_model,
            train_samples,
            ssl_samples,
            val_samples=val_samples,
            device=dev,
            epochs=args.epochs,
            ssl_epochs=args.ssl_epochs,
            batch_size=args.batch_size,
            seed=cur_seed,
            dim=args.dim,
            dropout=args.dropout,
            save_path=str(hg_dir / f"seed_{s_idx}.pt"),
        )
        if val_samples is not None:
            p_hg_val_seeds.append(res_hg_f["val_ovr_probs"])

        res_ms_f = train_one_v3_model(
            "mstcn_hyperpool_v3",
            build_group_v3_model,
            train_samples,
            ssl_samples,
            val_samples=val_samples,
            device=dev,
            epochs=args.epochs,
            ssl_epochs=args.ssl_epochs,
            batch_size=args.batch_size,
            seed=cur_seed + 1000,
            dim=args.dim,
            dropout=args.dropout,
            save_path=str(ms_dir / f"seed_{s_idx}.pt"),
        )
        if val_samples is not None:
            p_ms_val_seeds.append(res_ms_f["val_ovr_probs"])

    gbdt_cfg = {
        "max_iter": 200,
        "learning_rate": 0.04,
        "max_leaf_nodes": 12,
        "min_samples_leaf": 4,
        "l2_regularization": 2.5,
        "seed": args.seed,
        "n_seeds": 5,
        "synth_multipliers": {str(k): v for k, v in DEFAULT_SYNTH_MULTIPLIERS.items()},
    }
    gbdt_full = MonotonicPhysicsGBDTEnsemble(
        max_iter=gbdt_cfg["max_iter"],
        learning_rate=gbdt_cfg["learning_rate"],
        max_leaf_nodes=gbdt_cfg["max_leaf_nodes"],
        min_samples_leaf=gbdt_cfg["min_samples_leaf"],
        l2_regularization=gbdt_cfg["l2_regularization"],
        seed=gbdt_cfg["seed"],
    ).fit_from_samples(
        train_samples,
        synth_multipliers=DEFAULT_SYNTH_MULTIPLIERS,
        seed=args.seed,
        n_seeds=5,
    )

    with (out_dir / "gbdt_v3.pkl").open("wb") as f:
        pickle.dump(gbdt_full, f, protocol=pickle.HIGHEST_PROTOCOL)
    (out_dir / "gbdt_config_v3.json").write_text(
        json.dumps(gbdt_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "fusion_config_v3.json").write_text(
        json.dumps(fusion_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    np.save(out_dir / "oof_hg_probs.npy", p_hg_oof)
    np.save(out_dir / "oof_mstcn_probs.npy", p_ms_oof)
    np.save(out_dir / "oof_gbdt_probs.npy", p_gbdt_oof)
    np.save(out_dir / "oof_fused_probs.npy", p_fused_oof)

    val_metrics: dict[str, Any] | None = None
    if val_samples is not None and y_val is not None and x_tab_val is not None:
        p_hg_val = np.mean(p_hg_val_seeds, axis=0).astype(np.float32)
        p_ms_val = np.mean(p_ms_val_seeds, axis=0).astype(np.float32)
        p_gbdt_val = gbdt_full.predict_ovr_probs(x_tab_val)
        p_fused_val = fusion_model.fuse_ovr_probs(p_hg_val, p_ms_val, p_gbdt_val)
        preds_fused_val, _ = fusion_model.decode_5class(p_fused_val)
        preds_fused_gated = _decode_with_lower_bound_gates(fusion_model, p_fused_val, val_samples)

        val_metrics = {
            "st_hypergraph_v3": compute_v3_metrics(p_hg_val, y_val, _decode_ovr_argmax(p_hg_val)),
            "mstcn_hyperpool_v3": compute_v3_metrics(p_ms_val, y_val, _decode_ovr_argmax(p_ms_val)),
            "monotonic_physics_gbdt": compute_v3_metrics(p_gbdt_val, y_val, _decode_ovr_argmax(p_gbdt_val)),
            "per_behavior_fusion": compute_v3_metrics(p_fused_val, y_val, preds_fused_val),
            "per_behavior_fusion_gated": compute_v3_metrics(p_fused_val, y_val, preds_fused_gated),
        }
        np.save(out_dir / "val_hg_probs.npy", p_hg_val)
        np.save(out_dir / "val_mstcn_probs.npy", p_ms_val)
        np.save(out_dir / "val_gbdt_probs.npy", p_gbdt_val)
        np.save(out_dir / "val_fused_probs.npy", p_fused_val)

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary = {
        "schema": "group_v3_benchmark_summary_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed_s,
        "behavior_names": list(DATASET_BEHAVIOR_NAMES),
        "config": vars(args),
        "fusion_config": fusion_cfg,
        "oof_metrics": oof_metrics,
        "val_metrics": val_metrics,
    }
    (out_dir / "benchmark_v3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if val_metrics is not None:
        print(
            f"External Val Macro F1: HG={val_metrics['st_hypergraph_v3']['macro_f1_4pos']} | "
            f"MSTCN={val_metrics['mstcn_hyperpool_v3']['macro_f1_4pos']} | "
            f"GBDT={val_metrics['monotonic_physics_gbdt']['macro_f1_4pos']} | "
            f"FUSION={val_metrics['per_behavior_fusion']['macro_f1_4pos']} "
            f"(PR-AUC={val_metrics['per_behavior_fusion']['macro_pr_auc_4pos']}) | elapsed={elapsed_s}s",
            flush=True,
        )
    else:
        print(f"Val skipped (--skip-val) | elapsed={elapsed_s}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
