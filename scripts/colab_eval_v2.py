"""Comprehensive V2-Full evaluation: Fold-0 all-4 + ensembles + post-processing + 5-fold OOF + Top-10 audit."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.utils.data import DataLoader


WORK_DIR = Path("/content/work")
REPO_DIR = WORK_DIR / "repo"
CACHE_PATH = WORK_DIR / "dataset_cache_v2_all2410.pt"
FOLDS_PATH = REPO_DIR / "configs" / "experiments_total_2745_v2" / "folds_5group.json"
RUNS_ROOT = WORK_DIR / "runs" / "individual_total_2745_v2"
FOLD0_MODELS = ("tcn_v2", "multiscale_tcn_v2", "bilstm_v2", "transformer_v2")
K5_MODELS = ("tcn_v2", "bilstm_v2", "transformer_v2")


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return float(p), float(r), float(f1)


def _binary_metrics_from_pred(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None, thr: float = 0.5) -> dict:
    y_true = y_true.astype(np.int32)
    y_pred = y_pred.astype(bool)
    tp = int(((y_pred) & (y_true == 1)).sum())
    fp = int(((y_pred) & (y_true == 0)).sum())
    fn = int(((~y_pred) & (y_true == 1)).sum())
    tn = int(((~y_pred) & (y_true == 0)).sum())
    p, r, f1 = _prf(tp, fp, fn)
    out = {
        "threshold": float(thr),
        "precision": p,
        "recall": r,
        "f1": f1,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if (y_prob is not None and y_true.sum() > 0) else None,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if (y_prob is not None and len(np.unique(y_true)) == 2) else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "support_pos": int(y_true.sum()),
        "support_neg": int((1 - y_true).sum()),
        "known_count": int(len(y_true)),
    }
    return out


def _macro(per_class: dict[str, dict], classes: tuple[str, ...]) -> dict:
    out = {}
    for k in ("precision", "recall", "f1", "pr_auc", "roc_auc"):
        vals = [per_class[c][k] for c in classes if per_class[c][k] is not None]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def _best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 181):
        m = _binary_metrics_from_pred(y_true, y_prob >= float(thr), None, float(thr))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = float(round(thr, 4))
    return best_t


def _eval_prob_records(records: list[dict], class_names: tuple[str, ...], *, smooth_window: int = 1,
                       thresholds: tuple[float, float] = (0.5, 0.5), hysteresis: bool = False,
                       low_ratio: float = 0.7, min_frames: int = 5, max_gap: int = 2) -> dict:
    from mouse_behavior.features_v2 import hysteresis_frame_mask, smooth_probabilities

    y_true_f = [[], []]
    y_prob_f = [[], []]
    y_pred_f = [[], []]
    y_true_c = [[], []]
    y_mean_c = [[], []]
    y_max_c = [[], []]

    for rec in records:
        probs = rec["probs"]  # [M, T, 2]
        obs = rec["obs"]      # [M, T]
        ft = rec["ft"]        # [M, T, 2]
        fk = rec["fk"]        # [M, T, 2]
        ct = rec["ct"]        # [M, 2]
        ck = rec["ck"]        # [M, 2]

        sm = smooth_probabilities(probs, obs, smooth_window) if smooth_window > 1 else probs
        if hysteresis:
            hi = [thresholds[0], thresholds[1]]
            lo = [thresholds[0] * low_ratio, thresholds[1] * low_ratio]
            pmask = hysteresis_frame_mask(sm, obs, hi, lo, min_frames=min_frames, max_gap=max_gap)
        else:
            pmask = np.stack([sm[..., 0] >= thresholds[0], sm[..., 1] >= thresholds[1]], axis=-1)

        m_cnt = probs.shape[0]
        for mi in range(m_cnt):
            for k in range(2):
                mask_f = fk[mi, :, k] & obs[mi]
                if mask_f.any():
                    y_true_f[k].append((ft[mi, mask_f, k] > 0.5).astype(np.int32))
                    y_prob_f[k].append(sm[mi, mask_f, k])
                    y_pred_f[k].append(pmask[mi, mask_f, k])
                if bool(ck[mi, k]) and bool(obs[mi].any()):
                    obs_m = obs[mi]
                    y_true_c[k].append(int(ct[mi, k] > 0.5))
                    y_mean_c[k].append(float(sm[mi, obs_m, k].mean()))
                    y_max_c[k].append(float(sm[mi, obs_m, k].max()))

    f_cls = {}
    cm_mean_cls = {}
    cm_max_cls = {}
    for k, name in enumerate(class_names):
        yt = np.concatenate(y_true_f[k])
        yp = np.concatenate(y_prob_f[k])
        ypred = np.concatenate(y_pred_f[k])
        f_cls[name] = _binary_metrics_from_pred(yt, ypred, yp, thresholds[k])

        yc = np.array(y_true_c[k], dtype=np.int32)
        ymc = np.array(y_mean_c[k], dtype=np.float32)
        yxc = np.array(y_max_c[k], dtype=np.float32)
        cm_mean_cls[name] = _binary_metrics_from_pred(yc, ymc >= thresholds[k], ymc, thresholds[k])
        cm_max_cls[name] = _binary_metrics_from_pred(yc, yxc >= thresholds[k], yxc, thresholds[k])

    return {
        "frame": {"classes": f_cls, "macro": _macro(f_cls, class_names)},
        "clip_mean_prob": {"classes": cm_mean_cls, "macro": _macro(cm_mean_cls, class_names)},
        "clip_max_prob": {"classes": cm_max_cls, "macro": _macro(cm_max_cls, class_names)},
    }


def _neg_fp_and_session(records: list[dict], class_names: tuple[str, ...], smooth_window: int = 1,
                        thresholds: tuple[float, float] = (0.5, 0.5)) -> tuple[dict, dict]:
    from mouse_behavior.features_v2 import smooth_probabilities

    by_beh = defaultdict(lambda: {"supervised_mouse_clips": 0, "groom_neg": 0, "groom_fp": 0, "rear_neg": 0, "rear_fp": 0})
    by_sess = defaultdict(list)
    for rec in records:
        by_sess[rec["session_id"]].append(rec)
        probs = smooth_probabilities(rec["probs"], rec["obs"], smooth_window) if smooth_window > 1 else rec["probs"]
        sb = str(rec["source_behavior"])
        for mi in range(probs.shape[0]):
            if rec["fk"][mi].any():
                by_beh[sb]["supervised_mouse_clips"] += 1
            for k, tag in ((0, "groom"), (1, "rear")):
                neg_m = rec["fk"][mi, :, k] & rec["obs"][mi] & (rec["ft"][mi, :, k] <= 0.5)
                if neg_m.any():
                    by_beh[sb][f"{tag}_neg"] += int(neg_m.sum())
                    by_beh[sb][f"{tag}_fp"] += int((probs[mi, neg_m, k] >= thresholds[k]).sum())

    neg_out = {}
    for sb in sorted(by_beh):
        d = by_beh[sb]
        neg_out[sb] = {
            "supervised_mouse_clips": d["supervised_mouse_clips"],
            "grooming": {"neg_frames": d["groom_neg"], "fp_frames": d["groom_fp"],
                         "frame_fp_rate": d["groom_fp"] / max(1, d["groom_neg"])},
            "rear_climb": {"neg_frames": d["rear_neg"], "fp_frames": d["rear_fp"],
                           "frame_fp_rate": d["rear_fp"] / max(1, d["rear_neg"])},
        }
    sess_out = {}
    for sess in sorted(by_sess):
        recs = by_sess[sess]
        res_ev = _eval_prob_records(recs, class_names, smooth_window=smooth_window, thresholds=thresholds)
        sess_out[sess] = {
            "resolution": recs[0]["resolution"],
            "clips": len(recs),
            "frame": res_ev["frame"],
            "clip_mean_prob": res_ev["clip_mean_prob"],
        }
    return neg_out, sess_out


def _infer_ckpt_records(ckpt_path: Path, samples: list[dict], device: torch.device) -> tuple[list[dict], dict]:
    from mouse_behavior.data import collate_clips
    from mouse_behavior.engine import load_checkpoint, move_batch, run_model

    model, ckpt = load_checkpoint(ckpt_path, device)
    config = ckpt["config"]

    class _DS(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(samples)

        def __getitem__(self, idx: int) -> dict:
            return samples[idx]

    loader = DataLoader(_DS(), batch_size=int(config.get("batch_size", 16)), shuffle=False, num_workers=0, collate_fn=collate_clips)

    records = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    s_idx = 0
    with torch.no_grad():
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            logits = run_model(model, batch, config)
            probs_b = logits.sigmoid().cpu().numpy()
            bs = probs_b.shape[0]
            for bi in range(bs):
                orig = samples[s_idx]
                s_idx += 1
                ni, ti = int(orig["features"].shape[0]), int(orig["features"].shape[1])
                records.append({
                    "sample_id": orig["sample_id"],
                    "session_id": orig["session_id"],
                    "source_behavior": orig["source_behavior"],
                    "resolution": orig["resolution"],
                    "ids": orig["ids"],
                    "probs": probs_b[bi, :ni, :ti].copy(),
                    "obs": orig["observation_mask"].numpy().copy(),
                    "ft": orig["frame_targets"].numpy().copy(),
                    "fk": orig["frame_known"].numpy().copy(),
                    "ct": orig["clip_targets"].numpy().copy(),
                    "ck": orig["clip_known"].numpy().copy(),
                })
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated() / 1e6
    else:
        peak_mb = 0.0
    dt = time.perf_counter() - t0
    meta = {
        "params": sum(p.numel() for p in model.parameters()),
        "best_epoch": int(ckpt["epoch"]),
        "infer_ms_per_clip": round(1000.0 * dt / max(1, len(samples)), 3),
        "peak_infer_vram_mb": round(peak_mb, 2),
    }
    return records, meta


def _blend_records(rec_lists: list[list[dict]], weights: list[float] | None = None) -> list[dict]:
    w = [1.0 / len(rec_lists)] * len(rec_lists) if weights is None else weights
    blended = []
    for idx in range(len(rec_lists[0])):
        base = dict(rec_lists[0][idx])
        p = sum(wi * rl[idx]["probs"] for wi, rl in zip(w, rec_lists))
        base["probs"] = p.astype(np.float32)
        blended.append(base)
    return blended


def main() -> None:
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    from mouse_behavior.data import INDIVIDUAL_CLASSES, read_json

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = torch.load(CACHE_PATH, weights_only=False)
    all_samples = cache["all_samples"]
    folds = read_json(FOLDS_PATH)

    summary: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "fold0_val_clips": 0,
        "fold0": {"models": {}, "ensembles": {}},
        "kfold5_oof": {"models": {}, "ensembles": {}, "per_fold": {}},
        "top10_conflict_audit": {},
    }

    # --- Part A: Fold 0 all 4 architectures + ensembles ---
    f0_val_sess = set(folds["fold_0"])
    f0_samples = [s for s in all_samples if s["session_id"] in f0_val_sess]
    summary["fold0_val_clips"] = len(f0_samples)
    f0_records: dict[str, list[dict]] = {}

    for m in FOLD0_MODELS:
        rdir = RUNS_ROOT / "fold_0" / m
        ckpt_p = rdir / "best.pt"
        if not ckpt_p.is_file():
            continue
        recs, meta = _infer_ckpt_records(ckpt_p, f0_samples, device)
        f0_records[m] = recs
        timing = read_json(rdir / "timing.json")
        raw05 = _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=1, thresholds=(0.5, 0.5))
        sm7 = _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5))
        sm11 = _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=11, thresholds=(0.5, 0.5))
        hyst05 = _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5), hysteresis=True, low_ratio=0.7, min_frames=5, max_gap=2)

        # Calibrate thresholds on smoothed w=7 probabilities
        from mouse_behavior.features_v2 import smooth_probabilities
        yt_g, yp_g, yt_r, yp_r = [], [], [], []
        for r in recs:
            sm = smooth_probabilities(r["probs"], r["obs"], 7)
            for mi in range(sm.shape[0]):
                mg = r["fk"][mi, :, 0] & r["obs"][mi]
                if mg.any():
                    yt_g.append((r["ft"][mi, mg, 0] > 0.5).astype(np.int32))
                    yp_g.append(sm[mi, mg, 0])
                mr = r["fk"][mi, :, 1] & r["obs"][mi]
                if mr.any():
                    yt_r.append((r["ft"][mi, mr, 1] > 0.5).astype(np.int32))
                    yp_r.append(sm[mi, mr, 1])
        cal_g = _best_f1_threshold(np.concatenate(yt_g), np.concatenate(yp_g))
        cal_r = _best_f1_threshold(np.concatenate(yt_r), np.concatenate(yp_r))
        sm7_cal = _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(cal_g, cal_r), hysteresis=True, low_ratio=0.7, min_frames=5, max_gap=2)
        neg_raw, sess_raw = _neg_fp_and_session(recs, INDIVIDUAL_CLASSES, smooth_window=1, thresholds=(0.5, 0.5))
        neg_sm7, sess_sm7 = _neg_fp_and_session(recs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5))

        summary["fold0"]["models"][m] = {
            **meta,
            "train_wall_seconds": timing.get("train_wall_seconds"),
            "peak_train_vram_mb": timing.get("peak_train_vram_mb"),
            "val_loss": timing.get("best_validation_loss"),
            "raw_at_05": raw05,
            "smooth7_at_05": sm7,
            "smooth11_at_05": sm11,
            "smooth7_hyst_at_05": hyst05,
            "calibrated_thresholds": {"grooming": cal_g, "rear_climb": cal_r},
            "smooth7_hyst_calibrated": sm7_cal,
            "negative_fp_raw": neg_raw,
            "negative_fp_smooth7": neg_sm7,
            "per_session_raw": sess_raw,
            "per_session_smooth7": sess_sm7,
        }

    ens_specs = {}
    if "tcn_v2" in f0_records and "multiscale_tcn_v2" in f0_records:
        ens_specs["ens_tcn_mstcn"] = _blend_records([f0_records["tcn_v2"], f0_records["multiscale_tcn_v2"]])
    if "bilstm_v2" in f0_records and "transformer_v2" in f0_records:
        ens_specs["ens_bilstm_trans"] = _blend_records([f0_records["bilstm_v2"], f0_records["transformer_v2"]])
    if all(m in f0_records for m in K5_MODELS):
        ens_specs["ens_tcn_bilstm_trans"] = _blend_records([f0_records[m] for m in K5_MODELS])
    if all(m in f0_records for m in FOLD0_MODELS):
        ens_specs["ens_all4"] = _blend_records([f0_records[m] for m in FOLD0_MODELS])
    for ename, erecs in ens_specs.items():
        raw05 = _eval_prob_records(erecs, INDIVIDUAL_CLASSES, smooth_window=1, thresholds=(0.5, 0.5))
        sm7 = _eval_prob_records(erecs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5))
        sm11 = _eval_prob_records(erecs, INDIVIDUAL_CLASSES, smooth_window=11, thresholds=(0.5, 0.5))
        hyst05 = _eval_prob_records(erecs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5), hysteresis=True, low_ratio=0.7, min_frames=5, max_gap=2)
        neg_raw, _ = _neg_fp_and_session(erecs, INDIVIDUAL_CLASSES, smooth_window=1, thresholds=(0.5, 0.5))
        neg_sm7, sess_sm7 = _neg_fp_and_session(erecs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5))
        summary["fold0"]["ensembles"][ename] = {
            "raw_at_05": raw05,
            "smooth7_at_05": sm7,
            "smooth11_at_05": sm11,
            "smooth7_hyst_at_05": hyst05,
            "negative_fp_raw": neg_raw,
            "negative_fp_smooth7": neg_sm7,
            "per_session_smooth7": sess_sm7,
        }

    # --- Part B: 5-Fold Group K-Fold OOF ---
    oof_records: dict[str, list[dict]] = defaultdict(list)
    for fold_idx in range(5):
        fk_name = f"fold_{fold_idx}"
        vsess = set(folds[fk_name])
        fsamples = [s for s in all_samples if s["session_id"] in vsess]
        fold_rec_map = {}
        for m in K5_MODELS:
            ckpt_p = RUNS_ROOT / fk_name / m / "best.pt"
            if not ckpt_p.is_file():
                continue
            recs, _ = _infer_ckpt_records(ckpt_p, fsamples, device)
            fold_rec_map[m] = recs
            oof_records[m].extend(recs)
            summary["kfold5_oof"]["per_fold"].setdefault(m, {})[fk_name] = {
                "clips": len(fsamples),
                "raw_at_05": _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=1, thresholds=(0.5, 0.5))["frame"],
                "smooth7_at_05": _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5))["frame"],
            }
        if "bilstm_v2" in fold_rec_map and "transformer_v2" in fold_rec_map:
            blended_bt = _blend_records([fold_rec_map["bilstm_v2"], fold_rec_map["transformer_v2"]])
            oof_records["ens_bilstm_trans"].extend(blended_bt)
            summary["kfold5_oof"]["per_fold"].setdefault("ens_bilstm_trans", {})[fk_name] = {
                "clips": len(fsamples),
                "raw_at_05": _eval_prob_records(blended_bt, INDIVIDUAL_CLASSES, smooth_window=1, thresholds=(0.5, 0.5))["frame"],
                "smooth7_at_05": _eval_prob_records(blended_bt, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5))["frame"],
            }
        if len(fold_rec_map) == len(K5_MODELS):
            blended_fold = _blend_records([fold_rec_map[m] for m in K5_MODELS])
            oof_records["ens_tcn_bilstm_trans"].extend(blended_fold)
            summary["kfold5_oof"]["per_fold"].setdefault("ens_tcn_bilstm_trans", {})[fk_name] = {
                "clips": len(fsamples),
                "raw_at_05": _eval_prob_records(blended_fold, INDIVIDUAL_CLASSES, smooth_window=1, thresholds=(0.5, 0.5))["frame"],
                "smooth7_at_05": _eval_prob_records(blended_fold, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5))["frame"],
            }

    for key, recs in oof_records.items():
        if not recs:
            continue
        raw05 = _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=1, thresholds=(0.5, 0.5))
        sm7 = _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5))
        sm11 = _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=11, thresholds=(0.5, 0.5))
        hyst05 = _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5), hysteresis=True, low_ratio=0.7, min_frames=5, max_gap=2)
        from mouse_behavior.features_v2 import smooth_probabilities
        yt_g, yp_g, yt_r, yp_r = [], [], [], []
        for r in recs:
            sm = smooth_probabilities(r["probs"], r["obs"], 7)
            for mi in range(sm.shape[0]):
                mg = r["fk"][mi, :, 0] & r["obs"][mi]
                if mg.any():
                    yt_g.append((r["ft"][mi, mg, 0] > 0.5).astype(np.int32))
                    yp_g.append(sm[mi, mg, 0])
                mr = r["fk"][mi, :, 1] & r["obs"][mi]
                if mr.any():
                    yt_r.append((r["ft"][mi, mr, 1] > 0.5).astype(np.int32))
                    yp_r.append(sm[mi, mr, 1])
        cal_g = _best_f1_threshold(np.concatenate(yt_g), np.concatenate(yp_g))
        cal_r = _best_f1_threshold(np.concatenate(yt_r), np.concatenate(yp_r))
        sm7_cal = _eval_prob_records(recs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(cal_g, cal_r), hysteresis=True, low_ratio=0.7, min_frames=5, max_gap=2)
        target_bucket = "ensembles" if key.startswith("ens_") else "models"
        summary["kfold5_oof"][target_bucket][key] = {
            "oof_clips": len(recs),
            "raw_at_05": raw05,
            "smooth7_at_05": sm7,
            "smooth11_at_05": sm11,
            "smooth7_hyst_at_05": hyst05,
            "calibrated_thresholds": {"grooming": cal_g, "rear_climb": cal_r},
            "smooth7_hyst_calibrated": sm7_cal,
        }

    # --- Part C: Top-10 High-Conflict Clip Audit (from full OOF ens_tcn_bilstm_trans) ---
    audit_source = oof_records.get("ens_tcn_bilstm_trans") or f0_records.get("transformer_v2", [])
    if audit_source:
        conflicts = []
        from mouse_behavior.features_v2 import smooth_probabilities
        for idx, rec in enumerate(audit_source):
            sm = smooth_probabilities(rec["probs"], rec["obs"], 7)
            for mi in range(sm.shape[0]):
                m_all = rec["obs"][mi] & rec["fk"][mi].any(axis=-1)
                if not m_all.any():
                    continue
                n_kf = int(m_all.sum())
                g_m = rec["fk"][mi, :, 0] & rec["obs"][mi]
                r_m = rec["fk"][mi, :, 1] & rec["obs"][mi]
                gt_g = int((rec["ft"][mi, g_m, 0] > 0.5).any()) if g_m.any() else 0
                gt_r = int((rec["ft"][mi, r_m, 1] > 0.5).any()) if r_m.any() else 0
                mean_g = float(sm[mi, g_m, 0].mean()) if g_m.any() else 0.0
                mean_r = float(sm[mi, r_m, 1].mean()) if r_m.any() else 0.0
                fp_g = int(((sm[mi, g_m, 0] >= 0.5) & (rec["ft"][mi, g_m, 0] <= 0.5)).sum()) if g_m.any() else 0
                fn_g = int(((sm[mi, g_m, 0] < 0.5) & (rec["ft"][mi, g_m, 0] > 0.5)).sum()) if g_m.any() else 0
                fp_r = int(((sm[mi, r_m, 1] >= 0.5) & (rec["ft"][mi, r_m, 1] <= 0.5)).sum()) if r_m.any() else 0
                fn_r = int(((sm[mi, r_m, 1] < 0.5) & (rec["ft"][mi, r_m, 1] > 0.5)).sum()) if r_m.any() else 0
                err_frames = fp_g + fn_g + fp_r + fn_r
                # High-confidence disagreement score combines absolute probability error and affected frame count
                l1_g = float(np.abs(sm[mi, g_m, 0] - rec["ft"][mi, g_m, 0]).mean()) if g_m.any() else 0.0
                l1_r = float(np.abs(sm[mi, r_m, 1] - rec["ft"][mi, r_m, 1]).mean()) if r_m.any() else 0.0
                score = err_frames * (0.5 * (l1_g + l1_r))
                conflicts.append({
                    "_rec_idx": idx,
                    "sample_id": rec["sample_id"],
                    "mouse_id": int(rec["ids"][mi]) if mi < len(rec["ids"]) else mi,
                    "session_id": rec["session_id"],
                    "source_behavior": rec["source_behavior"],
                    "resolution": rec["resolution"],
                    "known_frames": n_kf,
                    "gt_y": [gt_g, gt_r],
                    "ens_mean_prob_w7": [round(mean_g, 4), round(mean_r, 4)],
                    "fp_frames_at_05": [fp_g, fp_r],
                    "fn_frames_at_05": [fn_g, fn_r],
                    "conflict_score": round(score, 2),
                })
        conflicts.sort(key=lambda x: -x["conflict_score"])
        top10 = []
        seen_sids = set()
        for c in conflicts:
            if c["sample_id"] in seen_sids:
                continue
            seen_sids.add(c["sample_id"])
            top10.append(c)
            if len(top10) == 10:
                break
        drop_idx = {c["_rec_idx"] for c in top10}
        clean_top10 = [{k: v for k, v in c.items() if k != "_rec_idx"} for c in top10]
        filtered_recs = [r for i, r in enumerate(audit_source) if i not in drop_idx]
        summary["top10_conflict_audit"] = {
            "source_oof_clips": len(audit_source),
            "top10_clips": clean_top10,
            "oof_with_all_clips_smooth7": _eval_prob_records(audit_source, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5))["frame"],
            "oof_excluding_top10_smooth7": _eval_prob_records(filtered_recs, INDIVIDUAL_CLASSES, smooth_window=7, thresholds=(0.5, 0.5))["frame"],
        }

    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = RUNS_ROOT / "benchmark_v2_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle_zip = WORK_DIR / "runs_individual_total_2745_v2.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(RUNS_ROOT.rglob("*")):
            if fp.is_file() and fp.name != "resume_state.pt":
                zf.write(fp, arcname=fp.relative_to(RUNS_ROOT).as_posix())

    f0_best_str = {
        m: round(summary["fold0"]["models"][m]["smooth7_at_05"]["frame"]["macro"]["f1"], 4)
        for m in summary["fold0"]["models"]
    }
    print(
        json.dumps(
            {
                "ok": True,
                "fold0_smooth7_macro_f1": f0_best_str,
                "kfold5_ensembles": list(summary["kfold5_oof"]["ensembles"].keys()),
                "bundle_mb": round(bundle_zip.stat().st_size / 1e6, 2),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
