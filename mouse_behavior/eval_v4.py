"""V4 zero-leakage evaluation & cage-edge / static-head-turn perspective ambiguity diagnostics."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .features_v4 import CLASSES_4WAY_V4


def tag_hard_case_subsets(
    *,
    label_4way: int,
    radial_dist_norm: np.ndarray,
    nearest_wall_norm_frac: np.ndarray,
    head_turn_angle_deg: np.ndarray,
    head_turn_bending_idx: np.ndarray,
    valid_box: np.ndarray,
    valid_kp: np.ndarray,
) -> dict[str, bool]:
    """Tag clip-level perspective-ambiguity subsets for both hard-case weighting and separate reporting.

    Definitions (data-grounded, no nose-to-tail hard rule):
      - ``is_cage_edge``: median border distance < 0.16 OR median radial distance > 0.72
      - ``is_cage_edge_rearing``: Rearing (1) AND ``is_cage_edge``
      - ``is_wall_hug_non_rearing``: non-Rearing (0, 2, 3) AND ``is_cage_edge``
      - ``is_static_head_turn``: Static (2) AND (p80 head_turn_angle > 40 deg OR p80 bending_idx > 0.14)
    """
    vb = np.asarray(valid_box, dtype=bool)
    vk = np.asarray(valid_kp, dtype=bool)
    is_edge = False
    if vb.any():
        med_edge = float(np.median(np.asarray(nearest_wall_norm_frac)[vb]))
        med_rad = float(np.median(np.asarray(radial_dist_norm)[vb]))
        is_edge = (med_edge < 0.16) or (med_rad > 0.72)

    is_ht = False
    if vk.sum() >= 3:
        p80_ang = float(np.percentile(np.asarray(head_turn_angle_deg)[vk], 80))
        p80_bend = float(np.percentile(np.asarray(head_turn_bending_idx)[vk], 80))
        is_ht = (p80_ang > 40.0) or (p80_bend > 0.14)

    return {
        "is_cage_edge": bool(is_edge),
        "is_cage_edge_rearing": bool(label_4way == 1 and is_edge),
        "is_wall_hug_non_rearing": bool(label_4way in (0, 2, 3) and is_edge),
        "is_static_head_turn": bool(label_4way == 2 and is_ht),
        "is_hard_case": bool((label_4way == 1 and is_edge) or (label_4way == 2 and (is_edge or is_ht))),
    }


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = (2.0 * p * r) / max(p + r, 1e-12)
    pr_auc = float(average_precision_score(y_true, y_prob)) if (0 < y_true.sum() < len(y_true)) else None
    roc_auc = float(roc_auc_score(y_true, y_prob)) if (0 < y_true.sum() < len(y_true)) else None
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "support_pos": tp + fn,
        "support_neg": fp + tn,
    }


def _macro_avg(cls_dict: dict[str, dict[str, Any]], names: tuple[str, ...]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for k in ("precision", "recall", "f1", "pr_auc", "roc_auc"):
        vals = [cls_dict[n][k] for n in names if n in cls_dict and cls_dict[n][k] is not None]
        out[k] = round(float(np.mean(vals)), 4) if vals else None
    return out


def evaluate_v4_predictions(
    clip_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate 4-way predictions at clip-mean & frame levels plus dedicated perspective-ambiguity rates.

    Each element of ``clip_records`` must contain:
      - ``label_4way``: int in {0, 1, 2, 3}
      - ``probs_frame``: np.ndarray [T, 4] (valid/detected frames)
      - ``tags``: dict from ``tag_hard_case_subsets``
      - ``lighting``: optional str ("bright" | "dark" | "unknown")
    """
    if not clip_records:
        return {"clips": 0}

    clip_y = np.array([int(r["label_4way"]) for r in clip_records], dtype=np.int64)
    clip_probs = np.stack([np.asarray(r["probs_frame"], dtype=np.float64).mean(axis=0) for r in clip_records], axis=0)
    clip_pred = np.argmax(clip_probs, axis=1)

    frame_ys, frame_ps = [], []
    for r in clip_records:
        pf = np.asarray(r["probs_frame"], dtype=np.float64)
        frame_ps.append(pf)
        frame_ys.append(np.full((pf.shape[0],), int(r["label_4way"]), dtype=np.int64))
    frame_y = np.concatenate(frame_ys, axis=0)
    frame_p = np.concatenate(frame_ps, axis=0)
    frame_pred = np.argmax(frame_p, axis=1)

    def _pack(y: np.ndarray, p: np.ndarray, pr: np.ndarray) -> dict[str, Any]:
        cls_m = {
            name: _binary_metrics((y == i).astype(np.int64), p[:, i], (pr == i).astype(np.int64))
            for i, name in enumerate(CLASSES_4WAY_V4)
        }
        cm = np.zeros((4, 4), dtype=np.int64)
        for t_i in range(4):
            for p_i in range(4):
                cm[t_i, p_i] = int(((y == t_i) & (pr == p_i)).sum())
        return {
            "classes": cls_m,
            "macro_3target": _macro_avg(cls_m, ("grooming", "rear_climb", "static")),
            "macro_4way": _macro_avg(cls_m, CLASSES_4WAY_V4),
            "confusion_matrix_4x4": cm.tolist(),
        }

    # Hard-case perspective-ambiguity diagnostic rates (clip-level + frame-level)
    def _rate(subset_pred_fn, is_error_fn) -> dict[str, Any]:
        sel = [r for r in clip_records if subset_pred_fn(r)]
        if not sel:
            return {"clips": 0, "error_clips": 0, "clip_rate": None, "frames": 0, "error_frames": 0, "frame_rate": None}
        err_c, tot_f, err_f = 0, 0, 0
        for r in sel:
            pf = np.asarray(r["probs_frame"], dtype=np.float64)
            cp = int(np.argmax(pf.mean(axis=0)))
            fp_arr = np.argmax(pf, axis=1)
            if is_error_fn(cp):
                err_c += 1
            tot_f += int(fp_arr.size)
            err_f += int(sum(1 for x in fp_arr if is_error_fn(int(x))))
        return {
            "clips": len(sel),
            "error_clips": err_c,
            "clip_rate": round(err_c / len(sel), 4),
            "frames": tot_f,
            "error_frames": err_f,
            "frame_rate": round(err_f / max(tot_f, 1), 4),
        }

    hard_cases = {
        "cage_edge_rearing_fn_rate": _rate(
            lambda r: bool(r.get("tags", {}).get("is_cage_edge_rearing", False)),
            lambda p: p != 1,
        ),
        "wall_hug_non_rearing_to_rearing_fp_rate": _rate(
            lambda r: bool(r.get("tags", {}).get("is_wall_hug_non_rearing", False)),
            lambda p: p == 1,
        ),
        "static_head_turn_to_rearing_fp_rate": _rate(
            lambda r: bool(r.get("tags", {}).get("is_static_head_turn", False)),
            lambda p: p == 1,
        ),
        "static_to_grooming_fp_rate": _rate(
            lambda r: int(r["label_4way"]) == 2,
            lambda p: p == 0,
        ),
        "static_to_rearing_fp_rate": _rate(
            lambda r: int(r["label_4way"]) == 2,
            lambda p: p == 1,
        ),
    }

    lighting_split: dict[str, Any] = {}
    for lk in ("bright", "dark"):
        sub = [r for r in clip_records if r.get("lighting") == lk]
        if len(sub) >= 10:
            sy = np.array([int(r["label_4way"]) for r in sub], dtype=np.int64)
            sp = np.stack([np.asarray(r["probs_frame"], dtype=np.float64).mean(axis=0) for r in sub], axis=0)
            lighting_split[lk] = {
                "clips": len(sub),
                "clip_level": _pack(sy, sp, np.argmax(sp, axis=1)),
            }

    return {
        "clips": len(clip_records),
        "frames": int(frame_y.size),
        "clip_level": _pack(clip_y, clip_probs, clip_pred),
        "frame_level": _pack(frame_y, frame_p, frame_pred),
        "hard_case_diagnostics": hard_cases,
        "lighting_split": lighting_split,
    }
