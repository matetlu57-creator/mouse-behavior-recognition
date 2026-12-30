"""Comprehensive validation benchmark across all 4 models on Colab GPU."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.utils.data import DataLoader


WORK_DIR = Path("/content/work")
REPO_DIR = WORK_DIR / "repo"
CACHE_PATH = WORK_DIR / "dataset_cache_80_20.pt"
RUNS_ROOT = WORK_DIR / "runs" / "individual_total_2745"
MODELS = ("tcn", "multiscale_tcn", "bilstm", "transformer")


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return p, r, f1


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_true = y_true.astype(np.int32)
    y_pred = y_prob >= threshold
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    p, r, f1 = _prf(tp, fp, fn)
    has_both = len(np.unique(y_true)) == 2
    return {
        "threshold": float(threshold),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if y_true.sum() > 0 else None,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "support_pos": int(y_true.sum()),
        "support_neg": int((1 - y_true).sum()),
        "known_count": int(len(y_true)),
    }


def _macro(per_class: dict[str, dict], classes: tuple[str, ...]) -> dict:
    keys = ("precision", "recall", "f1", "pr_auc", "roc_auc")
    out = {}
    for k in keys:
        vals = [per_class[c][k] for c in classes if per_class[c][k] is not None]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def _best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 181):
        m = _binary_metrics(y_true, y_prob, float(thr))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = float(round(thr, 4))
    return best_t


def main() -> int:
    sys.path.insert(0, str(REPO_DIR))
    from mouse_behavior.data import INDIVIDUAL_CLASSES, collate_clips, read_json
    from mouse_behavior.engine import load_checkpoint, move_batch, run_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = torch.load(CACHE_PATH, weights_only=False)
    val_entries = cache["val_entries"]
    val_samples = cache["val_samples"]
    for sample in val_samples:
        if "xy" not in sample:
            n, t = sample["features"].shape[:2]
            sample["xy"] = torch.zeros((n, t, 7, 2), dtype=torch.float32)
            sample["confidence"] = torch.zeros((n, t, 7), dtype=torch.float32)
            sample["point_mask"] = torch.zeros((n, t, 7), dtype=torch.bool)

    class CachedValDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(val_samples)

        def __getitem__(self, idx: int) -> dict:
            return val_samples[idx]

    entry_by_id = {e["sample_id"]: e for e in val_entries}
    summary: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "val_clips": len(val_entries),
        "models": {},
    }

    best_model_name = None
    best_model_f1 = -1.0

    for model_name in MODELS:
        run_dir = RUNS_ROOT / model_name
        ckpt_path = run_dir / "best.pt"
        model, ckpt = load_checkpoint(ckpt_path, device)
        config = ckpt["config"]
        eval_official = read_json(run_dir / "eval_val.json")
        timing = read_json(run_dir / "timing.json")
        history = [json.loads(line) for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

        loader = DataLoader(CachedValDataset(), batch_size=int(config.get("batch_size", 16)), shuffle=False, num_workers=0, collate_fn=collate_clips)

        with torch.no_grad():
            for raw_batch in loader:
                _ = run_model(model, move_batch(raw_batch, device), config)
                break
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        all_frame_y: list[list[np.ndarray]] = [[], []]
        all_frame_p: list[list[np.ndarray]] = [[], []]
        sess_fy: dict[str, list[list[np.ndarray]]] = defaultdict(lambda: [[], []])
        sess_fp: dict[str, list[list[np.ndarray]]] = defaultdict(lambda: [[], []])
        clip_rows: list[dict] = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for raw_batch in loader:
                batch = move_batch(raw_batch, device)
                probs = run_model(model, batch, config).sigmoid().cpu().numpy()
                fk = batch["frame_known"].cpu().numpy()
                ft = (batch["frame_targets"].cpu().numpy() > 0.5).astype(np.int32)
                for i, sid in enumerate(batch["sample_id"]):
                    e = entry_by_id[sid]
                    sess = e["session_id"]
                    ids = batch["ids"][i]
                    for m_idx, tid in enumerate(ids):
                        if not fk[i, m_idx].any():
                            continue
                        obs_k0 = fk[i, m_idx, :, 0]
                        obs_k1 = fk[i, m_idx, :, 1]
                        for k, mask_k in ((0, obs_k0), (1, obs_k1)):
                            if mask_k.any():
                                y_k = ft[i, m_idx, mask_k, k]
                                p_k = probs[i, m_idx, mask_k, k]
                                all_frame_y[k].append(y_k)
                                all_frame_p[k].append(p_k)
                                sess_fy[sess][k].append(y_k)
                                sess_fp[sess][k].append(p_k)
                        if obs_k0.any() and obs_k1.any():
                            p0 = probs[i, m_idx, obs_k0, 0]
                            p1 = probs[i, m_idx, obs_k1, 1]
                            y0 = int(ft[i, m_idx, obs_k0, 0].max())
                            y1 = int(ft[i, m_idx, obs_k1, 1].max())
                            clip_rows.append(
                                {
                                    "sample_id": sid,
                                    "mouse_id": int(tid),
                                    "source_behavior": e["source_behavior"],
                                    "session_id": sess,
                                    "resolution": e["resolution"],
                                    "n_frames": int(obs_k0.sum()),
                                    "y": [y0, y1],
                                    "mean_prob": [float(p0.mean()), float(p1.mean())],
                                    "max_prob": [float(p0.max()), float(p1.max())],
                                    "fp_frames_at_05": [int((p0 >= 0.5).sum()) if y0 == 0 else 0, int((p1 >= 0.5).sum()) if y1 == 0 else 0],
                                    "fn_frames_at_05": [int((p0 < 0.5).sum()) if y0 == 1 else 0, int((p1 < 0.5).sum()) if y1 == 1 else 0],
                                    "known_frames": int(obs_k0.sum()),
                                }
                            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        infer_s = time.perf_counter() - t0
        infer_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

        fy = [np.concatenate(all_frame_y[k]) for k in range(2)]
        fp = [np.concatenate(all_frame_p[k]) for k in range(2)]
        frame_05 = {cls: _binary_metrics(fy[k], fp[k], 0.5) for k, cls in enumerate(INDIVIDUAL_CLASSES)}

        for cls in INDIVIDUAL_CLASSES:
            off = eval_official["frame_metrics"]["classes"][cls]
            cur = frame_05[cls]
            assert off["tp"] == cur["tp"] and off["fp"] == cur["fp"] and off["fn"] == cur["fn"], (model_name, cls, off, cur)

        opt_thr = {cls: _best_f1_threshold(fy[k], fp[k]) for k, cls in enumerate(INDIVIDUAL_CLASSES)}
        frame_opt = {cls: _binary_metrics(fy[k], fp[k], opt_thr[cls]) for k, cls in enumerate(INDIVIDUAL_CLASSES)}

        clip_metrics = {}
        for agg in ("mean_prob", "max_prob"):
            per_c = {}
            for k, cls in enumerate(INDIVIDUAL_CLASSES):
                cy = np.array([r["y"][k] for r in clip_rows], dtype=np.int32)
                cp = np.array([r[agg][k] for r in clip_rows], dtype=np.float32)
                per_c[cls] = _binary_metrics(cy, cp, 0.5)
            clip_metrics[agg] = {"classes": per_c, "macro": _macro(per_c, INDIVIDUAL_CLASSES)}

        neg_by_beh: dict[str, dict] = {}
        by_beh_rows = defaultdict(list)
        for r in clip_rows:
            by_beh_rows[r["source_behavior"]].append(r)
        for beh, rows in sorted(by_beh_rows.items()):
            neg_entry: dict[str, dict] = {"supervised_mouse_clips": len(rows)}
            for k, cls in enumerate(INDIVIDUAL_CLASSES):
                neg_rows = [r for r in rows if r["y"][k] == 0]
                if neg_rows:
                    tot_f = sum(r["known_frames"] for r in neg_rows)
                    fp_f = sum(r["fp_frames_at_05"][k] for r in neg_rows)
                    fp_c_mean = sum(1 for r in neg_rows if r["mean_prob"][k] >= 0.5)
                    fp_c_max = sum(1 for r in neg_rows if r["max_prob"][k] >= 0.5)
                    neg_entry[cls] = {
                        "neg_frames": tot_f,
                        "fp_frames": fp_f,
                        "frame_fp_rate": fp_f / max(1, tot_f),
                        "clip_fp_rate_mean": fp_c_mean / len(neg_rows),
                        "clip_fp_rate_max": fp_c_max / len(neg_rows),
                    }
            neg_by_beh[beh] = neg_entry

        per_session = {}
        by_sess_rows = defaultdict(list)
        for r in clip_rows:
            by_sess_rows[r["session_id"]].append(r)
        for sess, rows in sorted(by_sess_rows.items()):
            res_set = sorted({r["resolution"] for r in rows})
            per_c_frame = {
                cls: _binary_metrics(np.concatenate(sess_fy[sess][k]), np.concatenate(sess_fp[sess][k]), 0.5)
                for k, cls in enumerate(INDIVIDUAL_CLASSES)
            }
            per_session[sess] = {
                "resolution": res_set[0] if len(res_set) == 1 else res_set,
                "mouse_clips": len(rows),
                "clip_mean_prob": {
                    cls: _binary_metrics(
                        np.array([r["y"][k] for r in rows]),
                        np.array([r["mean_prob"][k] for r in rows]),
                        0.5,
                    )
                    for k, cls in enumerate(INDIVIDUAL_CLASSES)
                },
                "frame_metrics_at_05": {"classes": per_c_frame, "macro": _macro(per_c_frame, INDIVIDUAL_CLASSES)},
            }

        macro_05 = _macro(frame_05, INDIVIDUAL_CLASSES)
        if macro_05["f1"] is not None and macro_05["f1"] > best_model_f1:
            best_model_f1 = macro_05["f1"]
            best_model_name = model_name

        top_errors = {}
        for k, cls in enumerate(INDIVIDUAL_CLASSES):
            fps = sorted([r for r in clip_rows if r["y"][k] == 0], key=lambda r: -r["fp_frames_at_05"][k])[:5]
            fns = sorted([r for r in clip_rows if r["y"][k] == 1], key=lambda r: -r["fn_frames_at_05"][k])[:5]
            top_errors[cls] = {"top_5_fp": fps, "top_5_fn": fns}

        summary["models"][model_name] = {
            "params": int(sum(p.numel() for p in model.parameters())),
            "best_epoch": int(ckpt["epoch"]),
            "completed_epochs": len(history),
            "val_loss": float(eval_official["loss"]),
            "train_wall_seconds": timing["train_wall_seconds"],
            "peak_train_vram_mb": timing["peak_train_vram_mb"],
            "infer_ms_per_clip": round(1000.0 * infer_s / len(val_entries), 3),
            "peak_infer_vram_mb": round(infer_vram_mb, 3),
            "official_cross_check_exact": True,
            "frame_metrics_at_05": {"classes": frame_05, "macro": macro_05},
            "frame_metrics_val_calibrated": {"thresholds": opt_thr, "classes": frame_opt, "macro": _macro(frame_opt, INDIVIDUAL_CLASSES)},
            "clip_metrics_at_05": clip_metrics,
            "negative_fp_breakdown": neg_by_beh,
            "per_session_metrics": per_session,
            "top_errors": top_errors,
        }

    assert best_model_name is not None
    summary["best_model_by_val_macro_f1"] = best_model_name

    out_path = RUNS_ROOT / "benchmark_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    import zipfile
    bundle_zip = WORK_DIR / "runs_individual_total_2745.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(RUNS_ROOT.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=fp.relative_to(RUNS_ROOT).as_posix())
    print(f"Saved benchmark summary to {out_path} and bundle {bundle_zip} ({bundle_zip.stat().st_size / 1e6:.2f} MB); best_model={best_model_name} (val macro F1={best_model_f1:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    main()
