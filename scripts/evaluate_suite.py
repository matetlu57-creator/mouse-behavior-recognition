"""Comprehensive evaluation suite for individual mouse behavior models (grooming & rear_climb).

Evaluates all trained checkpoints under runs/individual/{tcn,multiscale_tcn,bilstm,transformer}/best.pt
on val and test splits, cross-checks against official CLI eval_{val,test}.json outputs, and saves
reports/individual_benchmark_summary.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.utils.data import DataLoader

from mouse_behavior.data import (
    ClipDataset,
    INDIVIDUAL_CLASSES,
    collate_clips,
    read_json,
    read_manifest,
)
from mouse_behavior.engine import (
    compute_individual_loss,
    dataset_provenance,
    individual_counts,
    load_checkpoint,
    move_batch,
    preflight,
    run_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "manifests" / "individual_ds1_ds2.json"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "runs" / "individual"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "reports" / "individual_benchmark_summary.json"
MODEL_ORDER = ("tcn", "multiscale_tcn", "bilstm", "transformer")
NEGATIVE_BEHAVIOR_FOLDERS = (
    "Static",
    "Moving",
    "Locomotion",
    "Attack",
    "Chasing",
    "Approach",
    "Snout-head_contact",
    "Snout-rear_contact",
    "Group locomotion",
)
TEST_SESSIONS = (
    "WIN_20260920_10_31_19_Pro",
    "WIN_20260919_09_37_00_Pro",
    "WIN_20260822_14_13_59_Pro",
)


def _safe_auc(metric_fn, y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    if len(y_true) == 0:
        return None
    pos = int((y_true == 1).sum())
    neg = int((y_true == 0).sum())
    if pos == 0 or neg == 0:
        return None
    val = float(metric_fn(y_true, y_prob))
    return val if math.isfinite(val) else None


def _binary_metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    include_aucs: bool = True,
) -> dict[str, Any]:
    y_true_b = y_true.astype(bool)
    pred_b = y_prob >= threshold
    tp = int((pred_b & y_true_b).sum())
    fp = int((pred_b & ~y_true_b).sum())
    fn = int((~pred_b & y_true_b).sum())
    tn = int((~pred_b & ~y_true_b).sum())
    support = int(len(y_true))
    pos_count = int(y_true_b.sum())
    neg_count = support - pos_count
    precision = float(tp / max(1, tp + fp))
    recall = float(tp / max(1, tp + fn))
    f1 = float(2 * tp / max(1, 2 * tp + fp + fn))
    fp_rate = float(fp / max(1, neg_count)) if neg_count > 0 else None
    out: dict[str, Any] = {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "known_count": support,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "false_positive_rate": fp_rate,
    }
    if include_aucs:
        out["pr_auc"] = _safe_auc(average_precision_score, y_true, y_prob)
        out["roc_auc"] = _safe_auc(roc_auc_score, y_true, y_prob)
    return out


def _find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, dict[str, Any]]:
    candidates = np.linspace(0.05, 0.95, 181)
    best_t = 0.5
    best_f1 = -1.0
    best_stats: dict[str, Any] | None = None
    for t in candidates:
        stats = _binary_metrics_at_threshold(y_true, y_prob, threshold=float(t), include_aucs=False)
        # Tie-break toward 0.5
        if stats["f1"] > best_f1 + 1e-12 or (
            abs(stats["f1"] - best_f1) <= 1e-12 and abs(float(t) - 0.5) < abs(best_t - 0.5)
        ):
            best_f1 = stats["f1"]
            best_t = float(round(float(t), 4))
            best_stats = stats
    assert best_stats is not None
    best_stats["threshold"] = best_t
    return best_t, best_stats


def _macro_summary(class_dict: dict[str, dict[str, Any]], include_aucs: bool = True) -> dict[str, Any]:
    precisions = [m["precision"] for m in class_dict.values() if m["known_count"] > 0]
    recalls = [m["recall"] for m in class_dict.values() if m["known_count"] > 0]
    f1s = [m["f1"] for m in class_dict.values() if m["known_count"] > 0]
    out: dict[str, Any] = {
        "precision": float(np.mean(precisions)) if precisions else None,
        "recall": float(np.mean(recalls)) if recalls else None,
        "f1": float(np.mean(f1s)) if f1s else None,
    }
    if include_aucs:
        pr_aucs = [m["pr_auc"] for m in class_dict.values() if m.get("pr_auc") is not None]
        roc_aucs = [m["roc_auc"] for m in class_dict.values() if m.get("roc_auc") is not None]
        out["pr_auc"] = float(np.mean(pr_aucs)) if len(pr_aucs) == len(class_dict) else None
        out["roc_auc"] = float(np.mean(roc_aucs)) if len(roc_aucs) == len(class_dict) else None
    return out


def _evaluate_split_detailed(
    model: torch.nn.Module,
    dataset: ClipDataset,
    config: dict[str, Any],
    device: torch.device,
    entry_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    model.eval()
    batch_size = int(config.get("batch_size", 8))
    threshold_default = float(config.get("threshold", 0.5))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_clips)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base_allocated = torch.cuda.memory_allocated(device)
    else:
        base_allocated = 0

    t0 = time.perf_counter()
    losses: list[float] = []
    weighted_loss = 0.0
    supervised_total = 0
    engine_frame_counts = np.zeros((2, 4), np.int64)
    engine_clip_counts = np.zeros((2, 4), np.int64)

    # Per-class frame arrays and per-(sample, mouse) records
    frame_y_by_class: dict[str, list[np.ndarray]] = {c: [] for c in INDIVIDUAL_CLASSES}
    frame_p_by_class: dict[str, list[np.ndarray]] = {c: [] for c in INDIVIDUAL_CLASSES}
    mouse_clip_records: list[dict[str, Any]] = []

    sample_cursor = 0
    with torch.no_grad():
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            output = run_model(model, batch, config)
            loss, count = compute_individual_loss(output, batch)
            fc, cc = individual_counts(output.detach(), batch, threshold_default)
            engine_frame_counts += fc
            engine_clip_counts += cc
            if count > 0:
                losses.append(float(loss.detach()))
                weighted_loss += float(loss.detach()) * count
                supervised_total += count

            probs_batch = output.detach().sigmoid().cpu().numpy()
            targets_batch = batch["frame_targets"].detach().cpu().numpy()
            known_batch = batch["frame_known"].detach().cpu().numpy()
            obs_batch = batch["observation_mask"].detach().cpu().numpy()

            bsz = len(batch["sample_id"])
            for b_idx in range(bsz):
                sid = batch["sample_id"][b_idx]
                ids = batch["ids"][b_idx]
                raw_sample = dataset[sample_cursor]
                sample_cursor += 1
                n_i, t_i = raw_sample["features"].shape[:2]

                entry = entry_by_id[sid]
                source_behavior = entry.get("source_behavior") or sid.split("__")[1]
                session_id = entry["session_id"]
                source_video = entry.get("source_video") or raw_sample.get("source_video")
                ds_name = entry.get("dataset") or sid.split("__")[0]

                for m_idx, tid in enumerate(ids):
                    known_m = known_batch[b_idx, m_idx, :t_i, :]  # [t_i, 2]
                    if not known_m.any():
                        continue
                    obs_m = obs_batch[b_idx, m_idx, :t_i]
                    obs_frames = int(obs_m.sum())
                    missing_frames = int(t_i - obs_frames)
                    missing_frac = float(missing_frames / max(1, t_i))

                    per_class_info: dict[str, dict[str, Any]] = {}
                    for k, cname in enumerate(INDIVIDUAL_CLASSES):
                        mask_mk = known_m[:, k]
                        if not mask_mk.any():
                            continue
                        y_mk = (targets_batch[b_idx, m_idx, :t_i, k][mask_mk] > 0.5).astype(np.int32)
                        p_mk = probs_batch[b_idx, m_idx, :t_i, k][mask_mk].astype(np.float64)
                        frame_y_by_class[cname].append(y_mk)
                        frame_p_by_class[cname].append(p_mk)

                        pred_05 = p_mk >= 0.5
                        y_bool = y_mk == 1
                        tp_f = int((pred_05 & y_bool).sum())
                        fp_f = int((pred_05 & ~y_bool).sum())
                        fn_f = int((~pred_05 & y_bool).sum())
                        tn_f = int((~pred_05 & ~y_bool).sum())

                        per_class_info[cname] = {
                            "known_frames": int(len(y_mk)),
                            "positive_frames": int(y_bool.sum()),
                            "negative_frames": int((~y_bool).sum()),
                            "clip_target": int(y_bool.any()),
                            "max_prob": float(p_mk.max()),
                            "mean_prob": float(p_mk.mean()),
                            "tp_frames_at_0_5": tp_f,
                            "fp_frames_at_0_5": fp_f,
                            "fn_frames_at_0_5": fn_f,
                            "tn_frames_at_0_5": tn_f,
                            "y_true": y_mk,
                            "y_prob": p_mk,
                        }

                    mouse_clip_records.append(
                        {
                            "sample_id": sid,
                            "dataset": ds_name,
                            "session_id": session_id,
                            "source_video": source_video,
                            "source_behavior": source_behavior,
                            "mouse_id": int(tid),
                            "clip_length_frames": int(t_i),
                            "observed_frames": obs_frames,
                            "missing_frames": missing_frames,
                            "missing_observation_fraction": missing_frac,
                            "classes": per_class_info,
                        }
                    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_bytes = int(torch.cuda.max_memory_allocated(device))
        peak_reserved_bytes = int(torch.cuda.max_memory_reserved(device))
    else:
        peak_vram_bytes = 0
        peak_reserved_bytes = 0

    elapsed_s = time.perf_counter() - t0
    num_clips = len(dataset)

    frame_arrays = {
        c: (
            np.concatenate(frame_y_by_class[c]) if frame_y_by_class[c] else np.empty(0, dtype=np.int32),
            np.concatenate(frame_p_by_class[c]) if frame_p_by_class[c] else np.empty(0, dtype=np.float64),
        )
        for c in INDIVIDUAL_CLASSES
    }

    return {
        "loss": float(weighted_loss / max(1, supervised_total)),
        "mean_supervised_batch_loss": float(np.mean(losses)),
        "supervised_batches": len(losses),
        "num_clips": num_clips,
        "num_supervised_mouse_clips": len(mouse_clip_records),
        "elapsed_seconds": float(elapsed_s),
        "latency_ms_per_clip": float(elapsed_s * 1000.0 / max(1, num_clips)),
        "peak_cuda_vram_mb": float(peak_vram_bytes / (1024.0 * 1024.0)),
        "peak_cuda_reserved_mb": float(peak_reserved_bytes / (1024.0 * 1024.0)),
        "base_cuda_vram_mb": float(base_allocated / (1024.0 * 1024.0)),
        "engine_frame_counts": engine_frame_counts,
        "engine_clip_counts": engine_clip_counts,
        "frame_arrays": frame_arrays,
        "mouse_clip_records": mouse_clip_records,
    }


def _compute_clip_level_metrics(
    records: list[dict[str, Any]],
    calibrated_thresholds: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    out: dict[str, Any] = {}
    chosen_thresholds: dict[str, dict[str, float]] = {}

    for agg in ("max_prob", "mean_prob"):
        at_05_classes: dict[str, dict[str, Any]] = {}
        at_opt_classes: dict[str, dict[str, Any]] = {}
        chosen_thresholds[agg] = {}

        for cname in INDIVIDUAL_CLASSES:
            y_list = []
            p_list = []
            for rec in records:
                if cname not in rec["classes"]:
                    continue
                cinfo = rec["classes"][cname]
                y_list.append(cinfo["clip_target"])
                p_list.append(cinfo[agg])
            y_arr = np.asarray(y_list, dtype=np.int32)
            p_arr = np.asarray(p_list, dtype=np.float64)

            at_05_classes[cname] = _binary_metrics_at_threshold(y_arr, p_arr, threshold=0.5, include_aucs=True)
            if calibrated_thresholds is None:
                opt_t, opt_stats = _find_optimal_f1_threshold(y_arr, p_arr)
                chosen_thresholds[agg][cname] = opt_t
            else:
                opt_t = calibrated_thresholds[agg][cname]
                chosen_thresholds[agg][cname] = opt_t
                opt_stats = _binary_metrics_at_threshold(y_arr, p_arr, threshold=opt_t, include_aucs=False)
            at_opt_classes[cname] = opt_stats

        out[agg] = {
            "at_0_5": {
                "classes": at_05_classes,
                "macro": _macro_summary(at_05_classes, include_aucs=True),
            },
            "at_val_calibrated_threshold": {
                "thresholds": dict(chosen_thresholds[agg]),
                "classes": at_opt_classes,
                "macro": _macro_summary(at_opt_classes, include_aucs=False),
            },
        }
    return out, chosen_thresholds


def _compute_negative_fp_breakdown(
    records: list[dict[str, Any]],
    val_frame_thresholds: dict[str, float],
) -> dict[str, Any]:
    by_folder: dict[str, Any] = {}
    all_neg_records = [r for r in records if r["source_behavior"] in NEGATIVE_BEHAVIOR_FOLDERS]

    def summarize_subset(subset: list[dict[str, Any]], folder_name: str) -> dict[str, Any]:
        clip_ids = {r["sample_id"] for r in subset}
        if not subset:
            return {
                "clips": 0,
                "supervised_mouse_clips": 0,
                "note": f"0 clips for {folder_name} in test split",
                "classes": {
                    cname: {
                        "negative_frames": 0,
                        "fp_frames_at_0_5": 0,
                        "frame_fp_rate_at_0_5": None,
                        "fp_frames_at_val_opt": 0,
                        "frame_fp_rate_at_val_opt": None,
                        "mean_frame_prob": None,
                        "max_frame_prob": None,
                        "negative_mouse_clips": 0,
                        "clip_fp_max_prob_at_0_5": 0,
                        "clip_fp_rate_max_prob_at_0_5": None,
                        "clip_fp_mean_prob_at_0_5": 0,
                        "clip_fp_rate_mean_prob_at_0_5": None,
                    }
                    for cname in INDIVIDUAL_CLASSES
                },
                "any_class_either_grooming_or_rear_climb": {
                    "negative_frames": 0,
                    "fp_frames_at_0_5": 0,
                    "frame_fp_rate_at_0_5": None,
                    "negative_mouse_clips": 0,
                    "clip_fp_max_prob_at_0_5": 0,
                    "clip_fp_rate_max_prob_at_0_5": None,
                    "clip_fp_mean_prob_at_0_5": 0,
                    "clip_fp_rate_mean_prob_at_0_5": None,
                },
            }

        class_out: dict[str, Any] = {}
        for cname in INDIVIDUAL_CLASSES:
            probs_all = np.concatenate([r["classes"][cname]["y_prob"] for r in subset if cname in r["classes"]])
            neg_frames = int(len(probs_all))
            fp_05 = int((probs_all >= 0.5).sum())
            opt_t = val_frame_thresholds[cname]
            fp_opt = int((probs_all >= opt_t).sum())

            max_probs = np.asarray([r["classes"][cname]["max_prob"] for r in subset if cname in r["classes"]])
            mean_probs = np.asarray([r["classes"][cname]["mean_prob"] for r in subset if cname in r["classes"]])
            n_mclips = int(len(max_probs))
            cfp_max = int((max_probs >= 0.5).sum())
            cfp_mean = int((mean_probs >= 0.5).sum())

            class_out[cname] = {
                "negative_frames": neg_frames,
                "fp_frames_at_0_5": fp_05,
                "frame_fp_rate_at_0_5": float(fp_05 / max(1, neg_frames)),
                "val_calibrated_threshold": float(opt_t),
                "fp_frames_at_val_opt": fp_opt,
                "frame_fp_rate_at_val_opt": float(fp_opt / max(1, neg_frames)),
                "mean_frame_prob": float(probs_all.mean()),
                "max_frame_prob": float(probs_all.max()),
                "negative_mouse_clips": n_mclips,
                "clip_fp_max_prob_at_0_5": cfp_max,
                "clip_fp_rate_max_prob_at_0_5": float(cfp_max / max(1, n_mclips)),
                "clip_fp_mean_prob_at_0_5": cfp_mean,
                "clip_fp_rate_mean_prob_at_0_5": float(cfp_mean / max(1, n_mclips)),
            }

        # Combined "any individual positive predicted on negative behavior clip/frame"
        p_g = np.concatenate([r["classes"]["grooming"]["y_prob"] for r in subset])
        p_r = np.concatenate([r["classes"]["rear_climb"]["y_prob"] for r in subset])
        either_frame_05 = (p_g >= 0.5) | (p_r >= 0.5)
        n_frames_any = int(len(either_frame_05))
        fp_any_05 = int(either_frame_05.sum())

        either_clip_max = sum(
            1
            for r in subset
            if r["classes"]["grooming"]["max_prob"] >= 0.5 or r["classes"]["rear_climb"]["max_prob"] >= 0.5
        )
        either_clip_mean = sum(
            1
            for r in subset
            if r["classes"]["grooming"]["mean_prob"] >= 0.5 or r["classes"]["rear_climb"]["mean_prob"] >= 0.5
        )
        n_mclips_any = len(subset)

        return {
            "clips": len(clip_ids),
            "supervised_mouse_clips": len(subset),
            "classes": class_out,
            "macro_frame_fp_rate_at_0_5": float(
                np.mean([class_out[c]["frame_fp_rate_at_0_5"] for c in INDIVIDUAL_CLASSES])
            ),
            "macro_clip_fp_rate_max_prob_at_0_5": float(
                np.mean([class_out[c]["clip_fp_rate_max_prob_at_0_5"] for c in INDIVIDUAL_CLASSES])
            ),
            "macro_clip_fp_rate_mean_prob_at_0_5": float(
                np.mean([class_out[c]["clip_fp_rate_mean_prob_at_0_5"] for c in INDIVIDUAL_CLASSES])
            ),
            "any_class_either_grooming_or_rear_climb": {
                "negative_frames": n_frames_any,
                "fp_frames_at_0_5": fp_any_05,
                "frame_fp_rate_at_0_5": float(fp_any_05 / max(1, n_frames_any)),
                "negative_mouse_clips": n_mclips_any,
                "clip_fp_max_prob_at_0_5": int(either_clip_max),
                "clip_fp_rate_max_prob_at_0_5": float(either_clip_max / max(1, n_mclips_any)),
                "clip_fp_mean_prob_at_0_5": int(either_clip_mean),
                "clip_fp_rate_mean_prob_at_0_5": float(either_clip_mean / max(1, n_mclips_any)),
            },
        }

    for folder in NEGATIVE_BEHAVIOR_FOLDERS:
        sub = [r for r in records if r["source_behavior"] == folder]
        by_folder[folder] = summarize_subset(sub, folder)

    # Also compute cross-behavior negative confusion (Grooming clips evaluated on rear_climb, Rearing clips on grooming)
    grooming_sub = [r for r in records if r["source_behavior"] == "Grooming"]
    rearing_sub = [r for r in records if r["source_behavior"] == "Rearing"]
    cross_class: dict[str, Any] = {}
    if grooming_sub:
        p_r_on_g = np.concatenate([r["classes"]["rear_climb"]["y_prob"] for r in grooming_sub])
        max_r_on_g = np.asarray([r["classes"]["rear_climb"]["max_prob"] for r in grooming_sub])
        mean_r_on_g = np.asarray([r["classes"]["rear_climb"]["mean_prob"] for r in grooming_sub])
        cross_class["Grooming_folder_evaluated_on_rear_climb_negative"] = {
            "clips": len({r["sample_id"] for r in grooming_sub}),
            "supervised_mouse_clips": len(grooming_sub),
            "negative_frames": int(len(p_r_on_g)),
            "fp_frames_at_0_5": int((p_r_on_g >= 0.5).sum()),
            "frame_fp_rate_at_0_5": float((p_r_on_g >= 0.5).mean()),
            "clip_fp_max_prob_at_0_5": int((max_r_on_g >= 0.5).sum()),
            "clip_fp_rate_max_prob_at_0_5": float((max_r_on_g >= 0.5).mean()),
            "clip_fp_mean_prob_at_0_5": int((mean_r_on_g >= 0.5).sum()),
            "clip_fp_rate_mean_prob_at_0_5": float((mean_r_on_g >= 0.5).mean()),
        }
    if rearing_sub:
        p_g_on_r = np.concatenate([r["classes"]["grooming"]["y_prob"] for r in rearing_sub])
        max_g_on_r = np.asarray([r["classes"]["grooming"]["max_prob"] for r in rearing_sub])
        mean_g_on_r = np.asarray([r["classes"]["grooming"]["mean_prob"] for r in rearing_sub])
        cross_class["Rearing_folder_evaluated_on_grooming_negative"] = {
            "clips": len({r["sample_id"] for r in rearing_sub}),
            "supervised_mouse_clips": len(rearing_sub),
            "negative_frames": int(len(p_g_on_r)),
            "fp_frames_at_0_5": int((p_g_on_r >= 0.5).sum()),
            "frame_fp_rate_at_0_5": float((p_g_on_r >= 0.5).mean()),
            "clip_fp_max_prob_at_0_5": int((max_g_on_r >= 0.5).sum()),
            "clip_fp_rate_max_prob_at_0_5": float((max_g_on_r >= 0.5).mean()),
            "clip_fp_mean_prob_at_0_5": int((mean_g_on_r >= 0.5).sum()),
            "clip_fp_rate_mean_prob_at_0_5": float((mean_g_on_r >= 0.5).mean()),
        }

    return {
        "by_source_behavior_folder": by_folder,
        "all_9_negative_folders_combined": summarize_subset(all_neg_records, "all_9_negative_folders"),
        "positive_folder_cross_class_negatives": cross_class,
    }


def _compute_per_session_breakdown(
    records: list[dict[str, Any]],
    val_frame_thresholds: dict[str, float],
    val_clip_thresholds: dict[str, dict[str, float]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sess in TEST_SESSIONS:
        sub = [r for r in records if r["session_id"] == sess]
        clip_ids = {r["sample_id"] for r in sub}
        beh_counter = Counter()
        seen_clips: set[str] = set()
        for r in sub:
            if r["sample_id"] not in seen_clips:
                seen_clips.add(r["sample_id"])
                beh_counter[r["source_behavior"]] += 1

        frame_05: dict[str, dict[str, Any]] = {}
        frame_opt: dict[str, dict[str, Any]] = {}
        for cname in INDIVIDUAL_CLASSES:
            y_arr = np.concatenate([r["classes"][cname]["y_true"] for r in sub if cname in r["classes"]])
            p_arr = np.concatenate([r["classes"][cname]["y_prob"] for r in sub if cname in r["classes"]])
            frame_05[cname] = _binary_metrics_at_threshold(y_arr, p_arr, threshold=0.5, include_aucs=True)
            frame_opt[cname] = _binary_metrics_at_threshold(
                y_arr, p_arr, threshold=val_frame_thresholds[cname], include_aucs=False
            )

        clip_metrics, _ = _compute_clip_level_metrics(sub, calibrated_thresholds=val_clip_thresholds)
        out[sess] = {
            "clips": len(clip_ids),
            "supervised_mouse_clips": len(sub),
            "clips_by_source_behavior": dict(sorted(beh_counter.items())),
            "frame_level": {
                "at_0_5": {
                    "classes": frame_05,
                    "macro": _macro_summary(frame_05, include_aucs=True),
                },
                "at_val_calibrated_threshold": {
                    "thresholds": dict(val_frame_thresholds),
                    "classes": frame_opt,
                    "macro": _macro_summary(frame_opt, include_aucs=False),
                },
            },
            "clip_level": clip_metrics,
        }
    return out


def _extract_top_fp_fn_clips(records: list[dict[str, Any]], top_k: int = 5) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for cname in INDIVIDUAL_CLASSES:
        fp_candidates = []
        fn_candidates = []
        for r in records:
            if cname not in r["classes"]:
                continue
            c = r["classes"][cname]
            item = {
                "sample_id": r["sample_id"],
                "dataset": r["dataset"],
                "session_id": r["session_id"],
                "source_video": r["source_video"],
                "source_behavior": r["source_behavior"],
                "mouse_id": r["mouse_id"],
                "target_class": cname,
                "clip_length_frames": r["clip_length_frames"],
                "observed_frames": r["observed_frames"],
                "missing_frames": r["missing_frames"],
                "missing_observation_fraction": round(r["missing_observation_fraction"], 6),
                "known_frames": c["known_frames"],
                "positive_frames": c["positive_frames"],
                "negative_frames": c["negative_frames"],
                "tp_frames_at_0_5": c["tp_frames_at_0_5"],
                "fp_frames_at_0_5": c["fp_frames_at_0_5"],
                "fn_frames_at_0_5": c["fn_frames_at_0_5"],
                "fp_frame_rate": round(c["fp_frames_at_0_5"] / max(1, c["negative_frames"]), 6)
                if c["negative_frames"] > 0
                else 0.0,
                "fn_frame_rate": round(c["fn_frames_at_0_5"] / max(1, c["positive_frames"]), 6)
                if c["positive_frames"] > 0
                else 0.0,
                "mean_prob": round(c["mean_prob"], 6),
                "max_prob": round(c["max_prob"], 6),
            }
            if c["fp_frames_at_0_5"] > 0:
                fp_candidates.append(item)
            if c["fn_frames_at_0_5"] > 0:
                fn_candidates.append(item)

        fp_by_count = sorted(
            fp_candidates,
            key=lambda x: (x["fp_frames_at_0_5"], x["mean_prob"], x["max_prob"]),
            reverse=True,
        )[:top_k]
        fp_by_prob = sorted(
            [x for x in fp_candidates if x["positive_frames"] == 0],
            key=lambda x: (x["mean_prob"], x["max_prob"], x["fp_frames_at_0_5"]),
            reverse=True,
        )[:top_k]
        fn_by_count = sorted(
            fn_candidates,
            key=lambda x: (x["fn_frames_at_0_5"], -x["mean_prob"], -x["max_prob"]),
            reverse=True,
        )[:top_k]
        fn_by_prob = sorted(
            fn_candidates,
            key=lambda x: (x["mean_prob"], x["max_prob"], -x["fn_frames_at_0_5"]),
        )[:top_k]

        result[cname] = {
            "top_5_fp_by_fp_frames": fp_by_count,
            "top_5_fp_by_mean_prob": fp_by_prob,
            "top_5_fn_by_fn_frames": fn_by_count,
            "top_5_fn_by_lowest_mean_prob": fn_by_prob,
        }
    return result


def _crosscheck_official_eval(
    model_name: str,
    split: str,
    official_path: Path,
    computed_loss: float,
    computed_batch_loss: float,
    computed_batches: int,
    frame_at_05: dict[str, dict[str, Any]],
    macro_f1_05: float,
) -> dict[str, Any]:
    off = read_json(official_path)
    diffs: dict[str, Any] = {}
    ok = True

    loss_diff = abs(float(off["loss"]) - computed_loss)
    batch_loss_diff = abs(float(off["mean_supervised_batch_loss"]) - computed_batch_loss)
    if loss_diff > 1e-6 or batch_loss_diff > 1e-6 or int(off["supervised_batches"]) != computed_batches:
        ok = False
    diffs["loss_abs_diff"] = loss_diff
    diffs["mean_supervised_batch_loss_abs_diff"] = batch_loss_diff
    diffs["supervised_batches_match"] = int(off["supervised_batches"]) == computed_batches

    off_f1_macro = float(off["frame_metrics"]["macro_f1_known_classes"])
    macro_diff = abs(off_f1_macro - macro_f1_05)
    if macro_diff > 1e-9:
        ok = False
    diffs["macro_f1_abs_diff"] = macro_diff

    class_checks: dict[str, Any] = {}
    for cname in INDIVIDUAL_CLASSES:
        oc = off["frame_metrics"]["classes"][cname]
        cc = frame_at_05[cname]
        exact_counts_match = (
            int(oc["tp"]) == int(cc["tp"])
            and int(oc["fp"]) == int(cc["fp"])
            and int(oc["fn"]) == int(cc["fn"])
            and int(oc["known_count"]) == int(cc["known_count"])
        )
        p_diff = abs(float(oc["precision"]) - float(cc["precision"]))
        r_diff = abs(float(oc["recall"]) - float(cc["recall"]))
        f1_diff = abs(float(oc["f1"]) - float(cc["f1"]))
        if not exact_counts_match or max(p_diff, r_diff, f1_diff) > 1e-9:
            ok = False
        class_checks[cname] = {
            "exact_tp_fp_fn_known_match": exact_counts_match,
            "tp": int(cc["tp"]),
            "fp": int(cc["fp"]),
            "fn": int(cc["fn"]),
            "known_count": int(cc["known_count"]),
            "precision_abs_diff": p_diff,
            "recall_abs_diff": r_diff,
            "f1_abs_diff": f1_diff,
        }
    diffs["classes"] = class_checks
    diffs["identical_match"] = ok
    if not ok:
        raise AssertionError(f"Official CLI evaluation mismatch for {model_name} on {split}: {diffs}")
    return diffs


def evaluate_all_models(
    manifest_path: Path,
    runs_dir: Path,
    output_json: Path,
    device_name: str | None = None,
) -> dict[str, Any]:
    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    torch.set_num_threads(2)

    _, entries = read_manifest(manifest_path)
    entry_by_id = {e["sample_id"]: e for e in entries}

    # Shared data config with in-memory caching enabled so disk load happens once per split
    shared_data_cfg = {
        "confidence_threshold": 0.2,
        "feature_scale": 0.05,
        "max_mice": 64,
        "cache_in_memory": True,
    }
    t_load0 = time.perf_counter()
    val_ds = ClipDataset(manifest_path, "val", shared_data_cfg)
    test_ds = ClipDataset(manifest_path, "test", shared_data_cfg)
    for i in range(len(val_ds)):
        _ = val_ds[i]
    for i in range(len(test_ds)):
        _ = test_ds[i]
    cache_warmup_seconds = time.perf_counter() - t_load0

    val_prov = dataset_provenance(val_ds)
    test_prov = dataset_provenance(test_ds)

    timings_file = runs_dir / "training_timings.json"
    recorded_timings = read_json(timings_file) if timings_file.is_file() else {}

    models_summary: dict[str, Any] = {}
    crosschecks: dict[str, Any] = {}
    raw_test_records_by_model: dict[str, list[dict[str, Any]]] = {}

    for mname in MODEL_ORDER:
        mdir = runs_dir / mname
        ckpt_path = mdir / "best.pt"
        model, checkpoint = load_checkpoint(ckpt_path, device)
        config = checkpoint["config"]

        # Verify split provenance isolation against checkpoint provenance
        prov = checkpoint.get("dataset_provenance", {})
        for sp_name, cur_prov, check_against in (
            ("val", val_prov, ("train",)),
            ("test", test_prov, ("train", "val")),
        ):
            for orig_sp in check_against:
                for key in ("sessions", "source_videos"):
                    ov = set(cur_prov[key]) & set(prov.get(orig_sp, {}).get(key, []))
                    if ov:
                        raise ValueError(f"Leakage detected for {mname} {sp_name} vs {orig_sp} ({key}): {sorted(ov)}")

        preflight(val_ds, config, training=False)
        preflight(test_ds, config, training=False)

        total_params = int(sum(p.numel() for p in model.parameters()))
        trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

        # Parse history.jsonl
        hist_path = mdir / "history.jsonl"
        history_rows = [
            json.loads(line)
            for line in hist_path.read_text(encoding="utf-8").strip().splitlines()
            if line.strip()
        ]
        completed_epochs = len(history_rows)
        best_epoch = int(checkpoint["epoch"])
        best_val_loss_ckpt = float(checkpoint["validation"]["loss"])

        # Training wall time from training_timings.json or file timestamps
        if mname in recorded_timings and "wall_seconds" in recorded_timings[mname]:
            train_wall_s = float(recorded_timings[mname]["wall_seconds"])
            train_wall_source = "runs/individual/training_timings.json (measured wall-clock during training)"
        else:
            t_start = (mdir / "preflight.json").stat().st_mtime
            t_end = hist_path.stat().st_mtime
            train_wall_s = float(max(0.0, t_end - t_start))
            train_wall_source = "filesystem mtime diff (history.jsonl - preflight.json)"

        # Evaluate on val and test
        val_eval = _evaluate_split_detailed(model, val_ds, config, device, entry_by_id)
        test_eval = _evaluate_split_detailed(model, test_ds, config, device, entry_by_id)
        raw_test_records_by_model[mname] = test_eval["mouse_clip_records"]

        # Frame-level metrics + val-calibrated optimal F1 threshold
        val_frame_05: dict[str, dict[str, Any]] = {}
        val_frame_opt: dict[str, dict[str, Any]] = {}
        test_frame_05: dict[str, dict[str, Any]] = {}
        test_frame_opt: dict[str, dict[str, Any]] = {}
        val_opt_thresholds: dict[str, float] = {}

        for cname in INDIVIDUAL_CLASSES:
            vy, vp = val_eval["frame_arrays"][cname]
            ty, tp = test_eval["frame_arrays"][cname]
            val_frame_05[cname] = _binary_metrics_at_threshold(vy, vp, threshold=0.5, include_aucs=True)
            opt_t, val_opt_m = _find_optimal_f1_threshold(vy, vp)
            val_opt_thresholds[cname] = opt_t
            val_frame_opt[cname] = val_opt_m

            test_frame_05[cname] = _binary_metrics_at_threshold(ty, tp, threshold=0.5, include_aucs=True)
            test_frame_opt[cname] = _binary_metrics_at_threshold(ty, tp, threshold=opt_t, include_aucs=False)

        val_macro_05 = _macro_summary(val_frame_05, include_aucs=True)
        val_macro_opt = _macro_summary(val_frame_opt, include_aucs=False)
        test_macro_05 = _macro_summary(test_frame_05, include_aucs=True)
        test_macro_opt = _macro_summary(test_frame_opt, include_aucs=False)

        # Cross-check against official CLI eval_val.json and eval_test.json
        cc_val = _crosscheck_official_eval(
            mname,
            "val",
            mdir / "eval_val.json",
            val_eval["loss"],
            val_eval["mean_supervised_batch_loss"],
            val_eval["supervised_batches"],
            val_frame_05,
            float(val_macro_05["f1"]),
        )
        cc_test = _crosscheck_official_eval(
            mname,
            "test",
            mdir / "eval_test.json",
            test_eval["loss"],
            test_eval["mean_supervised_batch_loss"],
            test_eval["supervised_batches"],
            test_frame_05,
            float(test_macro_05["f1"]),
        )
        crosschecks[mname] = {"val": cc_val, "test": cc_test}

        # Clip-level metrics on val and test
        val_clip_metrics, val_clip_thresholds = _compute_clip_level_metrics(
            val_eval["mouse_clip_records"], calibrated_thresholds=None
        )
        test_clip_metrics, _ = _compute_clip_level_metrics(
            test_eval["mouse_clip_records"], calibrated_thresholds=val_clip_thresholds
        )

        # Negative-class FP breakdown on test
        neg_fp_breakdown = _compute_negative_fp_breakdown(
            test_eval["mouse_clip_records"], val_opt_thresholds
        )

        # Per-session test breakdown
        session_breakdown = _compute_per_session_breakdown(
            test_eval["mouse_clip_records"], val_opt_thresholds, val_clip_thresholds
        )

        models_summary[mname] = {
            "checkpoint": str(ckpt_path),
            "system_metrics": {
                "parameter_count": total_params,
                "trainable_parameter_count": trainable_params,
                "best_epoch": best_epoch,
                "completed_epochs": completed_epochs,
                "best_val_loss": best_val_loss_ckpt,
                "training_wall_time_seconds": round(train_wall_s, 3),
                "training_seconds_per_epoch": round(train_wall_s / max(1, completed_epochs), 3),
                "training_wall_time_source": train_wall_source,
                "val_inference_total_seconds": round(val_eval["elapsed_seconds"], 4),
                "val_inference_latency_ms_per_clip": round(val_eval["latency_ms_per_clip"], 4),
                "test_inference_total_seconds": round(test_eval["elapsed_seconds"], 4),
                "test_inference_latency_ms_per_clip": round(test_eval["latency_ms_per_clip"], 4),
                "peak_cuda_vram_mb": round(max(val_eval["peak_cuda_vram_mb"], test_eval["peak_cuda_vram_mb"]), 3),
                "val_peak_cuda_vram_mb": round(val_eval["peak_cuda_vram_mb"], 3),
                "test_peak_cuda_vram_mb": round(test_eval["peak_cuda_vram_mb"], 3),
                "peak_cuda_reserved_mb": round(
                    max(val_eval["peak_cuda_reserved_mb"], test_eval["peak_cuda_reserved_mb"]), 3
                ),
                "evaluation_device": str(device),
            },
            "val": {
                "loss": val_eval["loss"],
                "mean_supervised_batch_loss": val_eval["mean_supervised_batch_loss"],
                "supervised_batches": val_eval["supervised_batches"],
                "num_clips": val_eval["num_clips"],
                "num_supervised_mouse_clips": val_eval["num_supervised_mouse_clips"],
                "frame_level": {
                    "at_0_5": {
                        "classes": val_frame_05,
                        "macro": val_macro_05,
                    },
                    "at_val_calibrated_threshold": {
                        "thresholds": dict(val_opt_thresholds),
                        "classes": val_frame_opt,
                        "macro": val_macro_opt,
                    },
                },
                "clip_level": val_clip_metrics,
            },
            "test": {
                "loss": test_eval["loss"],
                "mean_supervised_batch_loss": test_eval["mean_supervised_batch_loss"],
                "supervised_batches": test_eval["supervised_batches"],
                "num_clips": test_eval["num_clips"],
                "num_supervised_mouse_clips": test_eval["num_supervised_mouse_clips"],
                "frame_level": {
                    "at_0_5": {
                        "classes": test_frame_05,
                        "macro": test_macro_05,
                    },
                    "at_val_calibrated_threshold": {
                        "thresholds": dict(val_opt_thresholds),
                        "classes": test_frame_opt,
                        "macro": test_macro_opt,
                    },
                },
                "clip_level": test_clip_metrics,
                "negative_class_fp_breakdown": neg_fp_breakdown,
                "per_session_breakdown": session_breakdown,
            },
        }

    # Rank models by val macro F1@0.5, test macro F1@0.5, and val loss
    best_by_val_macro_f1 = max(
        MODEL_ORDER, key=lambda m: float(models_summary[m]["val"]["frame_level"]["at_0_5"]["macro"]["f1"])
    )
    best_by_test_macro_f1 = max(
        MODEL_ORDER, key=lambda m: float(models_summary[m]["test"]["frame_level"]["at_0_5"]["macro"]["f1"])
    )
    best_by_val_loss = min(MODEL_ORDER, key=lambda m: float(models_summary[m]["val"]["loss"]))
    best_by_test_loss = min(MODEL_ORDER, key=lambda m: float(models_summary[m]["test"]["loss"]))

    # Extract Top-5 FP and Top-5 FN test clips for best model (and for multiscale_tcn)
    top_errors_best_f1 = _extract_top_fp_fn_clips(raw_test_records_by_model[best_by_val_macro_f1], top_k=5)
    top_errors_best_loss = _extract_top_fp_fn_clips(raw_test_records_by_model[best_by_val_loss], top_k=5)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "evaluation_device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "dataset_cache_warmup_seconds": round(cache_warmup_seconds, 3),
        "model_rankings": {
            "best_by_val_frame_macro_f1_at_0_5": best_by_val_macro_f1,
            "best_by_test_frame_macro_f1_at_0_5": best_by_test_macro_f1,
            "best_by_val_loss": best_by_val_loss,
            "best_by_test_loss": best_by_test_loss,
            "ranking_by_test_frame_macro_f1_at_0_5": sorted(
                MODEL_ORDER,
                key=lambda m: float(models_summary[m]["test"]["frame_level"]["at_0_5"]["macro"]["f1"]),
                reverse=True,
            ),
            "ranking_by_test_frame_macro_pr_auc": sorted(
                MODEL_ORDER,
                key=lambda m: float(models_summary[m]["test"]["frame_level"]["at_0_5"]["macro"]["pr_auc"]),
                reverse=True,
            ),
        },
        "official_cli_crosscheck": {
            "all_matched_identically": all(
                crosschecks[m]["val"]["identical_match"] and crosschecks[m]["test"]["identical_match"]
                for m in MODEL_ORDER
            ),
            "models": crosschecks,
        },
        "models": models_summary,
        "top_5_fp_and_fn_test_clips": {
            "best_macro_f1_model": best_by_val_macro_f1,
            "by_model": {
                best_by_val_macro_f1: top_errors_best_f1,
                best_by_val_loss: top_errors_best_loss,
            },
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate all 4 individual mouse behavior models on val and test.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    summary = evaluate_all_models(
        manifest_path=args.manifest.resolve(),
        runs_dir=args.runs_dir.resolve(),
        output_json=args.output_json.resolve(),
        device_name=args.device,
    )

    compact = {
        "output_json": str(args.output_json.resolve()),
        "all_crosschecks_identical": summary["official_cli_crosscheck"]["all_matched_identically"],
        "rankings": summary["model_rankings"],
        "models": {
            m: {
                "params": info["system_metrics"]["parameter_count"],
                "best_epoch": info["system_metrics"]["best_epoch"],
                "train_wall_s": info["system_metrics"]["training_wall_time_seconds"],
                "test_ms_per_clip": info["system_metrics"]["test_inference_latency_ms_per_clip"],
                "peak_vram_mb": info["system_metrics"]["peak_cuda_vram_mb"],
                "val_loss": round(info["val"]["loss"], 5),
                "val_frame_macro_f1_05": round(info["val"]["frame_level"]["at_0_5"]["macro"]["f1"], 4),
                "val_frame_macro_f1_opt": round(
                    info["val"]["frame_level"]["at_val_calibrated_threshold"]["macro"]["f1"], 4
                ),
                "test_loss": round(info["test"]["loss"], 5),
                "test_frame_macro_f1_05": round(info["test"]["frame_level"]["at_0_5"]["macro"]["f1"], 4),
                "test_frame_macro_f1_opt": round(
                    info["test"]["frame_level"]["at_val_calibrated_threshold"]["macro"]["f1"], 4
                ),
                "test_frame_macro_pr_auc": round(info["test"]["frame_level"]["at_0_5"]["macro"]["pr_auc"], 4),
                "test_frame_macro_roc_auc": round(info["test"]["frame_level"]["at_0_5"]["macro"]["roc_auc"], 4),
                "test_clip_max_macro_f1_05": round(
                    info["test"]["clip_level"]["max_prob"]["at_0_5"]["macro"]["f1"], 4
                ),
                "test_clip_mean_macro_f1_05": round(
                    info["test"]["clip_level"]["mean_prob"]["at_0_5"]["macro"]["f1"], 4
                ),
            }
            for m, info in summary["models"].items()
        },
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
