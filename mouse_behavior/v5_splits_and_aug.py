"""V5 unified zero-leakage corpus deduplication, stratified session-disjoint splits,
in-fold-only photometric/hard-case augmentation, and nested out-of-fold calibration.

Design invariants (enforced by hard assertions & unit tests):
  1. Deduplication runs BEFORE any split: merges ``TOTAL`` + ``HEUR2`` by canonical
     physical clip identity ``(session_id, clip_id)``, ``roi_key``, and ``(behavior, clip_id)``;
     prefers richer records (``features_v4`` + valid keypoints + valid boxes) and drops/logs
     cross-dataset label conflicts (e.g. human-relabeled ``20261110`` clips).
  2. Strict zero-leakage splits: zero overlap of ``session_id``, ``source_video``, ``roi_key``,
     ``(behavior, clip_id)``, or ``(session_id, clip_id)``/``clip_id`` across outer folds and
     across per-fold ``(train, es_val, test)`` partitions.
  3. Strict in-fold photometric & hard-case isolation: ``fit_train_domain_photometric_stats``
     and ``compute_v5_hard_case_weights`` consume ``train_recs`` ONLY; val/test pixels and
     statistics are never read. When the sole dark session is held out in ``test``, bright->dark
     IR synthesis falls back to non-leaking IR camera physics priors.
  4. Strict per-clip hard-case tagging: ``is_dark_cage_edge_rearing``,
     ``is_bright_cage_edge_rearing``, and ``is_slow_other`` use per-clip signals only (zero
     dataset-wide val/test quantiles).
  5. Strict nested OOF calibration & fusion: logit bias, temperature, and Route 1/Route 2
     fusion weights for fold ``f`` are fitted strictly on OOF predictions from folds ``!= f``
     (never touching fold ``f``), and evaluation always reports BOTH raw ``argmax`` and
     calibrated metrics side by side.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import logging
import math
import re
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

from .features_v3 import (
    _V3_KP_SWAP,
    _V3_MIRROR_NEG_IDX,
    _V3_SPEED_POW1_IDX,
    _V3_SPEED_POW2_IDX,
)
from .features_v4 import CLASSES_4WAY_V4, FEATURE_DIM_V4

logger = logging.getLogger(__name__)

# Verified Google Drive file IDs for existing V4 pre-built corpus archives
V4_META_COMPACT_DRIVE_ID = "1eRIXjs0cMYN3gkyY34OaDb5O7n3y63SS"  # 97,407,884 bytes
V4_ROI_TAR_DRIVE_ID = "1mVhihSnsaHtfA2PzaRkC3wDOqB_u5xum"       # 162,775,040 bytes

CLASSES_4WAY_V5 = CLASSES_4WAY_V4  # ("grooming", "rear_climb", "static", "other")

OVERLAP_SOURCE_VIDEOS_V5 = frozenset(
    {
        "session_20261110_145103_218.mp4",
        "session_20261110_155543_239.mp4",
    }
)

# Binary validity-mask channels in 132-dim V4 features (must use nearest-neighbor under speed warp)
_V5_BINARY_MASK_FEAT_IDX = np.array(
    list(range(21, 28))        # kp point_mask (7)
    + list(range(42, 49))      # ego deriv_mask (7)
    + [50, 52, 56, 58, 60, 62, 64, 67, 86, 96, 129],
    dtype=np.int64,
)

# Non-leaking generic camera physics priors (normalized [0, 1] grayscale) used ONLY when a
# training fold contains zero empirical dark clips (never fitted to held-out test-fold pixels).
_PHYSICS_BRIGHT_PRIOR: dict[str, float] = {
    "mean": 0.55,
    "std": 0.15,
    "p10": 0.35,
    "p50": 0.55,
    "p90": 0.75,
    "sharpness": 0.030,
}
_PHYSICS_DARK_IR_PRIOR: dict[str, float] = {
    "mean": 0.50,
    "std": 0.21,
    "p10": 0.25,
    "p50": 0.50,
    "p90": 0.85,
    "sharpness": 0.035,
}


def _normalize_session_id(source_video: str) -> str:
    s = re.sub(r"_part\d+\.mp4$", "", str(source_video).strip())
    return re.sub(r"\.mp4$", "", s)


def _infer_lighting(source_video: str) -> str:
    low = str(source_video).lower()
    if "_dark" in low:
        return "dark"
    if "_bright" in low:
        return "bright"
    return "unknown"


def _to_numpy(x: Any) -> np.ndarray | None:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _count_valid_kp(rec: dict[str, Any]) -> int:
    km = _to_numpy(rec.get("kp_mask"))
    if km is None:
        return 0
    return int(np.asarray(km, dtype=bool).sum())


def _count_valid_box(rec: dict[str, Any]) -> int:
    bd = _to_numpy(rec.get("box_detected"))
    if bd is None:
        return int(rec.get("n_frames", 0))
    return int(np.asarray(bd, dtype=bool).sum())


# =============================================================================
# 1. Unified Deduplication & Provenance Normalization
# =============================================================================

def deduplicate_unified_records(
    records: list[dict[str, Any]],
    *,
    require_features_v4: bool = True,
    drop_label_conflicts: bool = True,
    return_report: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge ``TOTAL`` + ``HEUR2`` cleanly with zero duplicate clips and zero label conflicts.

    Groups records sharing ANY of ``roi_key``, ``(session_id, clip_id)``, or
    ``(behavior, clip_id)`` via union-find:
      - If records in the same physical-clip group disagree on ``label_4way``:
        logs a warning and drops ALL conflicting records when ``drop_label_conflicts=True``
        (eliminates cross-dataset relabeling conflicts on ``20261110``).
      - If records agree on ``label_4way``: keeps the richest record (preferring
        ``features_v4 is not None``, higher ``static_known``, more valid keypoints,
        more valid box frames, and ``dataset == "TOTAL"``).
      - Preserves & standardizes domain/original-split provenance flags:
        ``in_v4_val_ood_clean``, ``in_v4_val_total_ood``, ``has_features_v4``,
        ``datasets_present``, ``dataset``, ``session_id``, ``source_video``, ``lighting``.
      - When ``require_features_v4=True`` (default for V5 Unified Route 1 + Route 2 + Fusion),
        drops records whose ``features_v4 is None`` so both routes share the exact same
        multimodal-complete clip universe while preserving 100% of ``Val-OOD-Clean`` and
        100% of ``Val-Total-OOD``.
    """
    n = len(records)
    if n == 0:
        rep = {
            "input_records": 0,
            "deduped_groups": 0,
            "duplicates_merged": 0,
            "label_conflicts_detected": 0,
            "label_conflicts_dropped_records": 0,
            "dropped_missing_features_v4": 0,
            "output_records": 0,
            "conflict_details": [],
        }
        return ([], rep) if return_report else []

    # Normalize key fields in a lightweight side list (do not mutate caller's dicts)
    norm_meta: list[dict[str, str]] = []
    for i, r in enumerate(records):
        sv = str(r.get("source_video") or "")
        sess = str(r.get("session_id") or _normalize_session_id(sv))
        beh = str(r.get("behavior") or f"cls_{int(r['label_4way'])}")
        cid = str(r.get("clip_id") or r.get("sample_uid") or f"idx_{i}")
        safe_sv = re.sub(r"[^A-Za-z0-9_.-]+", "_", sess)
        rk = str(r.get("roi_key") or f"{safe_sv}__{beh}__{cid}")
        light = str(r.get("lighting") or _infer_lighting(sv)).lower()
        ds = str(r.get("dataset") or ("HEUR2" if "20261203" in sv else "TOTAL"))
        norm_meta.append(
            {
                "source_video": sv,
                "session_id": sess,
                "behavior": beh,
                "clip_id": cid,
                "roi_key": rk,
                "lighting": light,
                "dataset": ds,
            }
        )

    # Union-Find across roi_key, (session_id, clip_id), (behavior, clip_id), and clip_id
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    seen_rk: dict[str, int] = {}
    seen_scid: dict[tuple[str, str], int] = {}
    seen_bcid: dict[tuple[str, str], int] = {}
    seen_cid: dict[str, int] = {}

    for i, nm in enumerate(norm_meta):
        rk = nm["roi_key"]
        scid = (nm["session_id"], nm["clip_id"])
        bcid = (nm["behavior"], nm["clip_id"])
        cid = nm["clip_id"]
        if rk in seen_rk:
            _union(i, seen_rk[rk])
        else:
            seen_rk[rk] = i
        if scid in seen_scid:
            _union(i, seen_scid[scid])
        else:
            seen_scid[scid] = i
        if bcid in seen_bcid:
            _union(i, seen_bcid[bcid])
        else:
            seen_bcid[bcid] = i
        if cid in seen_cid:
            # Only merge bare clip_id if sessions match OR datasets differ (prevent accidental
            # collision only if generic clip_id like "0" were used in different sessions)
            prev_i = seen_cid[cid]
            if norm_meta[prev_i]["session_id"] == nm["session_id"]:
                _union(i, prev_i)
        else:
            seen_cid[cid] = i

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[_find(i)].append(i)

    deduped: list[dict[str, Any]] = []
    conflict_details: list[dict[str, Any]] = []
    duplicates_merged = 0
    conflicts_dropped_records = 0
    dropped_missing_f4 = 0

    for idxs in groups.values():
        labels = {int(records[i]["label_4way"]) for i in idxs}
        if len(labels) > 1:
            detail = {
                "clip_ids": sorted({norm_meta[i]["clip_id"] for i in idxs}),
                "sessions": sorted({norm_meta[i]["session_id"] for i in idxs}),
                "datasets": [norm_meta[i]["dataset"] for i in idxs],
                "behaviors": [norm_meta[i]["behavior"] for i in idxs],
                "labels_4way": [int(records[i]["label_4way"]) for i in idxs],
            }
            conflict_details.append(detail)
            logger.warning(
                "Dropping label-conflicting clip group: clip_ids=%s sessions=%s behaviors=%s datasets=%s",
                detail["clip_ids"],
                detail["sessions"],
                detail["behaviors"],
                detail["datasets"],
            )
            if drop_label_conflicts:
                conflicts_dropped_records += len(idxs)
                continue

        if len(idxs) > 1:
            duplicates_merged += len(idxs) - 1

        def _richness(idx: int) -> tuple[int, int, int, int, int, str]:
            rec = records[idx]
            nm = norm_meta[idx]
            return (
                int(rec.get("features_v4") is not None),
                int(bool(rec.get("static_known", True))),
                _count_valid_kp(rec),
                _count_valid_box(rec),
                int(nm["dataset"] == "TOTAL"),
                str(rec.get("sample_uid") or nm["roi_key"]),
            )

        best_i = max(idxs, key=_richness)
        chosen = dict(records[best_i])
        chosen["tags"] = dict(records[best_i].get("tags") or {})
        nm_best = norm_meta[best_i]

        datasets_present = sorted({norm_meta[i]["dataset"] for i in idxs})
        in_v4_val_ood_clean = any(
            bool(records[i].get("in_r1_val_ood", False))
            or bool(records[i].get("in_v4_val_ood_clean", False))
            or ("20261203" in norm_meta[i]["source_video"])
            for i in idxs
        )
        in_v4_val_total_ood = any(
            bool(records[i].get("in_r2_val_ood", False))
            or bool(records[i].get("in_v4_val_total_ood", False))
            or (
                norm_meta[i]["dataset"] == "TOTAL"
                and norm_meta[i]["source_video"] not in OVERLAP_SOURCE_VIDEOS_V5
            )
            for i in idxs
        )
        has_f4 = chosen.get("features_v4") is not None

        chosen["dataset"] = nm_best["dataset"]
        chosen["datasets_present"] = datasets_present
        chosen["session_id"] = nm_best["session_id"]
        chosen["source_video"] = nm_best["source_video"]
        chosen["lighting"] = nm_best["lighting"]
        chosen["behavior"] = nm_best["behavior"]
        chosen["clip_id"] = nm_best["clip_id"]
        chosen["roi_key"] = nm_best["roi_key"]
        chosen["sample_uid"] = str(chosen.get("sample_uid") or f"{nm_best['dataset']}::{nm_best['behavior']}::{nm_best['clip_id']}")
        chosen["label_4way"] = int(chosen["label_4way"])
        chosen["static_known"] = bool(chosen.get("static_known", True))
        chosen["has_features_v4"] = bool(has_f4)
        chosen["in_v4_val_ood_clean"] = bool(in_v4_val_ood_clean)
        chosen["in_v4_val_total_ood"] = bool(in_v4_val_total_ood)

        if require_features_v4 and not has_f4:
            dropped_missing_f4 += 1
            continue
        deduped.append(chosen)

    # Deterministic ordering independent of input order
    deduped.sort(key=lambda r: (r["session_id"], r["roi_key"], r["sample_uid"]))

    report = {
        "input_records": n,
        "deduped_groups": len(groups),
        "duplicates_merged": duplicates_merged,
        "label_conflicts_detected": len(conflict_details),
        "label_conflicts_dropped_records": conflicts_dropped_records,
        "dropped_missing_features_v4": dropped_missing_f4,
        "output_records": len(deduped),
        "unique_sessions": len({r["session_id"] for r in deduped}),
        "in_v4_val_ood_clean": sum(1 for r in deduped if r["in_v4_val_ood_clean"]),
        "in_v4_val_total_ood": sum(1 for r in deduped if r["in_v4_val_total_ood"]),
        "conflict_details": conflict_details,
    }
    return (deduped, report) if return_report else deduped


# =============================================================================
# 2. Strictly Per-Clip Hard-Case Tag Enrichment
# =============================================================================

def _compute_clip_is_slow_other(rec: dict[str, Any]) -> bool:
    """Detect static-confusable low-motion ``other`` clips strictly from per-clip kinematics/bbox.

    NEVER reads any dataset-wide or cross-clip statistics.
    """
    if int(rec["label_4way"]) != 3:
        return False

    f4 = _to_numpy(rec.get("features_v4"))
    box_det = _to_numpy(rec.get("box_detected"))
    obs_mask = _to_numpy(rec.get("observation_mask"))

    if f4 is not None and f4.ndim == 2 and f4.shape[0] >= 1 and f4.shape[1] >= FEATURE_DIM_V4:
        t_len = f4.shape[0]
        f4_f = f4.astype(np.float32, copy=False)
        valid = np.ones((t_len,), dtype=bool)
        if box_det is not None and len(box_det) >= t_len:
            valid &= np.asarray(box_det[:t_len], dtype=bool)
        if obs_mask is not None and len(obs_mask) >= t_len:
            obs_b = np.asarray(obs_mask[:t_len], dtype=bool)
            if (valid & obs_b).sum() >= 3:
                valid = valid & obs_b
        speed_ok = valid & (f4_f[:, 52] > 0.5)
        if speed_ok.sum() >= 3:
            med_stat = float(np.median(f4_f[speed_ok, 128]))
            med_s9 = float(np.median(f4_f[speed_ok, 72]))
            med_s25 = float(np.median(f4_f[speed_ok, 78]))
            # Calibrated against body-length/sec kinematics: Static p90 ~ 0.35 BL/s,
            # Other p25 ~ 0.36 BL/s; stationary_body_index = exp(-s9/0.15)*exp(-s25/0.15).
            return bool((med_stat >= 0.12) or (med_s9 < 0.38 and med_s25 < 0.38))

    # Box-only per-clip fallback (when features_v4 is absent or keypoints missing throughout)
    tbox = _to_numpy(rec.get("target_box_crop"))
    if tbox is not None and tbox.ndim == 2 and tbox.shape[1] >= 4:
        tb = tbox.astype(np.float32, copy=False)
        valid_b = (tb[:, 2] > tb[:, 0]) & (tb[:, 3] > tb[:, 1]) & (tb[:, 0] > -1.5)
        if valid_b.sum() >= 3:
            vb = tb[valid_b]
            centers = 0.5 * (vb[:, :2] + vb[:, 2:4])
            sizes = vb[:, 2:4] - vb[:, :2]
            step_c = np.linalg.norm(np.diff(centers, axis=0), axis=1)
            step_s = np.linalg.norm(np.diff(sizes, axis=0), axis=1)
            net_c = float(np.linalg.norm(centers[-1] - centers[0]))
            return bool(float(np.median(step_c)) < 0.025 and float(np.median(step_s)) < 0.025 and net_c < 0.12)
    return False


def enrich_v5_hard_case_tags(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enrich every record's ``tags`` dict strictly per-clip (zero cross-clip stats).

    Adds:
      - ``is_dark_cage_edge_rearing``
      - ``is_bright_cage_edge_rearing``
      - ``is_slow_other``
    And updates ``is_hard_case`` to cover all four critical V5 error regimes.
    """
    for r in records:
        tags = dict(r.get("tags") or {})
        lbl = int(r["label_4way"])
        lighting = str(r.get("lighting") or _infer_lighting(r.get("source_video", ""))).lower()

        is_edge = bool(tags.get("is_cage_edge", False))
        is_cer = bool(tags.get("is_cage_edge_rearing", lbl == 1 and is_edge))
        is_whnr = bool(tags.get("is_wall_hug_non_rearing", lbl in (0, 2, 3) and is_edge))
        is_sht = bool(tags.get("is_static_head_turn", False))
        is_slow_other = _compute_clip_is_slow_other(r)

        tags["is_cage_edge"] = is_edge
        tags["is_cage_edge_rearing"] = is_cer
        tags["is_wall_hug_non_rearing"] = is_whnr
        tags["is_static_head_turn"] = is_sht
        tags["is_dark_cage_edge_rearing"] = bool(is_cer and lighting == "dark")
        tags["is_bright_cage_edge_rearing"] = bool(is_cer and lighting != "dark")
        tags["is_slow_other"] = bool(is_slow_other)
        tags["is_hard_case"] = bool(
            is_cer
            or is_sht
            or is_slow_other
            or (lbl == 2 and is_edge)
        )
        r["tags"] = tags
    return records


# =============================================================================
# 3. Zero-Leakage Stratified Session-Disjoint Splits & Nested Inner ES Val
# =============================================================================

def verify_zero_leakage(
    records: list[dict[str, Any]],
    fold_key: str = "v5_fold",
    *,
    train_recs: list[dict[str, Any]] | None = None,
    eval_recs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Hard-assert zero leakage across folds AND (optionally) between train_recs & eval_recs.

    Verifies:
      1. Zero duplicate ``roi_key`` or ``(session_id, clip_id)`` inside ``records``.
      2. Zero overlap of ``session_id``, ``source_video``, ``roi_key``, ``(behavior, clip_id)``,
         and ``(session_id, clip_id)`` across distinct non-negative ``fold_key`` values.
      3. When ``train_recs`` and ``eval_recs`` are supplied, zero overlap of all 5 identifiers
         between ``train_recs`` and ``eval_recs``.
    """
    seen_rk: set[str] = set()
    seen_scid: set[tuple[str, str]] = set()
    by_fold: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for r in records:
        rk = str(r["roi_key"])
        sess = str(r["session_id"])
        cid = str(r["clip_id"])
        assert rk not in seen_rk, f"Duplicate roi_key inside corpus: {rk}"
        seen_rk.add(rk)
        scid = (sess, cid)
        assert scid not in seen_scid, f"Duplicate (session_id, clip_id) inside corpus: {scid}"
        seen_scid.add(scid)

        if fold_key in r and r[fold_key] is not None and int(r[fold_key]) >= 0:
            by_fold[int(r[fold_key])].append(r)

    def _id_sets(sub: list[dict[str, Any]]) -> dict[str, set[Any]]:
        return {
            "session_id": {str(x["session_id"]) for x in sub},
            "source_video": {str(x["source_video"]) for x in sub if str(x.get("source_video", ""))},
            "roi_key": {str(x["roi_key"]) for x in sub},
            "behavior_clip_id": {(str(x.get("behavior", "")), str(x["clip_id"])) for x in sub},
            "session_clip_id": {(str(x["session_id"]), str(x["clip_id"])) for x in sub},
        }

    fold_ids = sorted(by_fold.keys())
    fold_sets = {f: _id_sets(by_fold[f]) for f in fold_ids}
    for idx_a, fa in enumerate(fold_ids):
        for fb in fold_ids[idx_a + 1 :]:
            for field in ("session_id", "source_video", "roi_key", "behavior_clip_id", "session_clip_id"):
                inter = fold_sets[fa][field] & fold_sets[fb][field]
                assert len(inter) == 0, (
                    f"Zero-leakage violation between {fold_key}={fa} and {fold_key}={fb} "
                    f"on {field}: {len(inter)} overlapping items (sample={sorted(inter)[:5]})"
                )

    if train_recs is not None and eval_recs is not None:
        tr_s = _id_sets(train_recs)
        ev_s = _id_sets(eval_recs)
        for field in ("session_id", "source_video", "roi_key", "behavior_clip_id", "session_clip_id"):
            inter = tr_s[field] & ev_s[field]
            assert len(inter) == 0, (
                f"Zero-leakage violation between train_recs and eval_recs "
                f"on {field}: {len(inter)} overlapping items (sample={sorted(inter)[:5]})"
            )

    fold_summary = {}
    for f in fold_ids:
        sub = by_fold[f]
        fold_summary[str(f)] = {
            "clips": len(sub),
            "sessions": len(fold_sets[f]["session_id"]),
            "by_4way": dict(sorted(Counter(int(x["label_4way"]) for x in sub).items())),
            "bright": sum(1 for x in sub if x.get("lighting") == "bright"),
            "dark": sum(1 for x in sub if x.get("lighting") == "dark"),
            "unknown_light": sum(1 for x in sub if x.get("lighting") not in ("bright", "dark")),
            "v4_val_ood_clean": sum(1 for x in sub if x.get("in_v4_val_ood_clean")),
            "v4_val_total_ood": sum(1 for x in sub if x.get("in_v4_val_total_ood")),
            "cage_edge_rearing": sum(1 for x in sub if x.get("tags", {}).get("is_cage_edge_rearing")),
            "wall_hug_non_rearing": sum(1 for x in sub if x.get("tags", {}).get("is_wall_hug_non_rearing")),
            "static_head_turn": sum(1 for x in sub if x.get("tags", {}).get("is_static_head_turn")),
            "slow_other": sum(1 for x in sub if x.get("tags", {}).get("is_slow_other")),
        }

    return {
        "ok": True,
        "fold_key": fold_key,
        "n_records": len(records),
        "n_sessions": len({str(r["session_id"]) for r in records}),
        "n_folds": len(fold_ids),
        "folds": fold_summary,
    }


def assign_v5_isolated_splits(
    records: list[dict[str, Any]],
    n_folds: int = 3,
    seed: int = 42,
    fold_key: str = "v5_fold",
) -> list[dict[str, Any]]:
    """Assign deterministic stratified session-disjoint folds + nested inner early-stopping val.

    Balances across ``n_folds`` simultaneously:
      - Domain (``TOTAL`` vs ``HEUR2`` / ``Val-OOD-Clean`` + separating ``20261110`` overlap sessions)
      - Lighting (``bright`` vs ``dark`` + spreading smaller ``20261203`` bright sessions)
      - 4-way classes (``G / R / S / Other``)
      - Scarce hard cases (``cage_edge_rearing``, ``wall_hug_non_rearing``,
        ``static_head_turn``, ``slow_other``)

    Also assigns deterministic per-fold inner early-stopping validation sessions
    (``v5_is_inner_es_for``) drawn strictly from ``v5_fold != f`` (never from fold ``f`` and
    never stealing the sole dark session from ``train_fit``), so training, photometric stats,
    augmentation, early stopping, AND calibration NEVER touch the evaluated outer test fold.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if not records:
        return records

    # Aggregate per-session feature vectors
    sess_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        sess_recs[str(r["session_id"])].append(r)

    sessions = sorted(sess_recs.keys())
    if len(sessions) < n_folds:
        raise ValueError(f"Need at least n_folds={n_folds} unique sessions, got {len(sessions)}")

    # Vector dimensions (14 balanced criteria):
    #   0: total_clips
    #   1: heur2_1203_clips (in_v4_val_ood_clean)
    #   2: total_domain_clips (not in_v4_val_ood_clean)
    #   3..6: class 0, 1, 2, 3 clips
    #   7: cage_edge_rearing
    #   8: wall_hug_non_rearing
    #   9: static_head_turn
    #  10: slow_other
    #  11: dark_clips
    #  12: overlap_1110_session_indicator (separates the 2 overlapping 20261110 sessions)
    #  13: small_1203_bright_indicator (spreads small 20261203 bright sessions across folds)
    weights = np.array(
        [2.0, 3.5, 2.5, 2.5, 2.5, 2.0, 1.5, 3.0, 1.5, 2.0, 1.8, 1.0, 3.5, 2.0],
        dtype=np.float64,
    )

    sess_vecs: dict[str, np.ndarray] = {}
    sess_is_dark: dict[str, bool] = {}
    sess_is_1203: dict[str, bool] = {}
    for s in sessions:
        rs = sess_recs[s]
        n_c = len(rs)
        n_1203 = sum(1 for r in rs if r.get("in_v4_val_ood_clean") or ("20261203" in str(r.get("source_video", ""))))
        n_tot = n_c - n_1203
        c0 = sum(1 for r in rs if int(r["label_4way"]) == 0)
        c1 = sum(1 for r in rs if int(r["label_4way"]) == 1)
        c2 = sum(1 for r in rs if int(r["label_4way"]) == 2)
        c3 = sum(1 for r in rs if int(r["label_4way"]) == 3)
        cer = sum(1 for r in rs if r.get("tags", {}).get("is_cage_edge_rearing"))
        whnr = sum(1 for r in rs if r.get("tags", {}).get("is_wall_hug_non_rearing"))
        sht = sum(1 for r in rs if r.get("tags", {}).get("is_static_head_turn"))
        slwo = sum(1 for r in rs if r.get("tags", {}).get("is_slow_other"))
        n_dark = sum(1 for r in rs if str(r.get("lighting", "")).lower() == "dark")
        is_ov = 1.0 if any(str(r.get("source_video", "")) in OVERLAP_SOURCE_VIDEOS_V5 for r in rs) else 0.0
        is_sm_1203_b = 1.0 if (n_1203 > 0 and n_dark == 0 and n_c <= 300) else 0.0
        sess_vecs[s] = np.array(
            [n_c, n_1203, n_tot, c0, c1, c2, c3, cer, whnr, sht, slwo, n_dark, is_ov, is_sm_1203_b],
            dtype=np.float64,
        )
        sess_is_dark[s] = n_dark > 0
        sess_is_1203[s] = n_1203 > 0

    tot_vec = np.sum(list(sess_vecs.values()), axis=0)
    target = tot_vec / float(n_folds)
    denom = np.maximum(target, 1.0) ** 2
    active_mask = tot_vec > 0.0

    def _cost(loads: np.ndarray, counts: list[int]) -> float:
        diff = loads - target[None, :]
        c = float(np.sum(((diff[:, active_mask] ** 2) / denom[None, active_mask]) * weights[None, active_mask]))
        # Strong penalty if any fold has 0 sessions
        for cnt in counts:
            if cnt == 0:
                c += 1e6
        return c

    # Deterministic seeded order with largest / hardest sessions placed first
    rng = np.random.default_rng(int(seed))
    tie_jitter = {s: float(rng.uniform(0.0, 1e-6)) for s in sessions}
    ordered = sorted(
        sessions,
        key=lambda s: (-(sess_vecs[s][0] + 4.0 * sess_vecs[s][7] + 2.0 * sess_vecs[s][9]), tie_jitter[s], s),
    )

    loads = np.zeros((n_folds, len(weights)), dtype=np.float64)
    fold_sess_counts = [0] * n_folds
    assign: dict[str, int] = {}

    for s in ordered:
        v = sess_vecs[s]
        best_f = 0
        best_val = float("inf")
        for f in range(n_folds):
            loads[f] += v
            fold_sess_counts[f] += 1
            val = _cost(loads, fold_sess_counts)
            loads[f] -= v
            fold_sess_counts[f] -= 1
            if val < best_val - 1e-12:
                best_val = val
                best_f = f
        assign[s] = best_f
        loads[best_f] += v
        fold_sess_counts[best_f] += 1

    # Local search refinement (single-session moves + pairwise swaps) -> globally tight balance
    cur_cost = _cost(loads, fold_sess_counts)
    for _ in range(30):
        improved = False
        # Single-session moves
        for s in sessions:
            f0 = assign[s]
            if fold_sess_counts[f0] <= 1:
                continue
            v = sess_vecs[s]
            best_f = f0
            best_c = cur_cost
            for f1 in range(n_folds):
                if f1 == f0:
                    continue
                loads[f0] -= v
                loads[f1] += v
                fold_sess_counts[f0] -= 1
                fold_sess_counts[f1] += 1
                c = _cost(loads, fold_sess_counts)
                loads[f0] += v
                loads[f1] -= v
                fold_sess_counts[f0] += 1
                fold_sess_counts[f1] -= 1
                if c < best_c - 1e-9:
                    best_c = c
                    best_f = f1
            if best_f != f0:
                loads[f0] -= v
                loads[best_f] += v
                fold_sess_counts[f0] -= 1
                fold_sess_counts[best_f] += 1
                assign[s] = best_f
                cur_cost = best_c
                improved = True

        # Pairwise session swaps
        for i in range(len(sessions)):
            sa = sessions[i]
            fa = assign[sa]
            va = sess_vecs[sa]
            for j in range(i + 1, len(sessions)):
                sb = sessions[j]
                fb = assign[sb]
                if fa == fb:
                    continue
                vb = sess_vecs[sb]
                loads[fa] += vb - va
                loads[fb] += va - vb
                c = _cost(loads, fold_sess_counts)
                if c < cur_cost - 1e-9:
                    assign[sa] = fb
                    assign[sb] = fa
                    fa = fb
                    va = sess_vecs[sa]
                    cur_cost = c
                    improved = True
                else:
                    loads[fa] -= vb - va
                    loads[fb] -= va - vb
        if not improved:
            break

    # Deterministic nested inner early-stopping validation sessions for each outer fold f.
    # Strictly carved from train_pool (v5_fold != f); NEVER includes fold f and NEVER removes
    # the sole dark session in train_pool!
    inner_es_map: dict[str, list[int]] = {s: [] for s in sessions}
    for f in range(n_folds):
        pool_sessions = [s for s in sessions if assign[s] != f]
        if len(pool_sessions) <= 1:
            continue
        dark_in_pool = [s for s in pool_sessions if sess_is_dark[s]]
        protected = set(dark_in_pool) if len(dark_in_pool) == 1 else set()
        candidates = [s for s in pool_sessions if s not in protected]
        if not candidates:
            continue

        pool_clips = sum(int(sess_vecs[s][0]) for s in pool_sessions)
        target_es = max(1, int(round(0.15 * pool_clips)))
        max_es = max(target_es, int(round(0.25 * pool_clips)))

        # Prefer mixing 1 small/medium 20261203 bright session + 1-2 medium TOTAL sessions
        # that together maximize class coverage without taking giant >40% sessions.
        cand_1203 = sorted(
            [s for s in candidates if sess_is_1203[s]],
            key=lambda s: (abs(sess_vecs[s][0] - 0.06 * pool_clips), sess_vecs[s][0], s),
        )
        cand_total = sorted(
            [s for s in candidates if not sess_is_1203[s]],
            key=lambda s: (
                -(int(sess_vecs[s][3] > 0) + int(sess_vecs[s][4] > 0) + int(sess_vecs[s][5] > 0) + int(sess_vecs[s][6] > 0)),
                abs(sess_vecs[s][0] - 0.08 * pool_clips),
                s,
            ),
        )

        chosen_es: list[str] = []
        es_clips = 0

        # Pick 1 small/medium 1203 bright session if available and doesn't exceed 30% of pool
        if cand_1203:
            # Rotate deterministically by fold index if multiple similar small sessions exist
            small_1203 = [s for s in cand_1203 if sess_vecs[s][0] <= 0.22 * pool_clips]
            pick_pool = small_1203 if small_1203 else cand_1203
            pick = pick_pool[f % len(pick_pool)]
            if len(pool_sessions) - len(chosen_es) > 1 and (es_clips + sess_vecs[pick][0] <= max(0.32 * pool_clips, sess_vecs[pick][0])):
                if sess_vecs[pick][0] < 0.45 * pool_clips:
                    chosen_es.append(pick)
                    es_clips += int(sess_vecs[pick][0])

        # Add TOTAL sessions to hit ~12-22% of pool with all 4 classes covered
        for s in cand_total:
            if len(pool_sessions) - len(chosen_es) <= 1:
                break
            sc = int(sess_vecs[s][0])
            if es_clips >= target_es and len(chosen_es) >= 2:
                break
            if es_clips + sc <= max_es or len(chosen_es) == 0:
                chosen_es.append(s)
                es_clips += sc

        # Fallback: guarantee at least 1 es_val session when >= 2 candidates exist
        if not chosen_es and len(candidates) >= 1 and len(pool_sessions) >= 2:
            smallest = min(candidates, key=lambda s: (sess_vecs[s][0], s))
            chosen_es.append(smallest)

        for s in chosen_es:
            inner_es_map[s].append(int(f))

    for r in records:
        s = str(r["session_id"])
        r[fold_key] = int(assign[s])
        r["v5_is_inner_es_for"] = list(inner_es_map[s])

    # Hard zero-leakage verification on outer folds AND every nested fold partition
    verify_zero_leakage(records, fold_key=fold_key)
    for f in range(n_folds):
        parts = get_v5_fold_partitions(records, f, fold_key=fold_key, use_inner_es_val=True)
        verify_zero_leakage(parts["train"] + parts["test"], fold_key=fold_key, train_recs=parts["train"], eval_recs=parts["test"])
        if parts["es_val"]:
            verify_zero_leakage(parts["train"] + parts["es_val"], fold_key=fold_key, train_recs=parts["train"], eval_recs=parts["es_val"])
            verify_zero_leakage(parts["es_val"] + parts["test"], fold_key=fold_key, train_recs=parts["es_val"], eval_recs=parts["test"])

    return records


def get_v5_fold_partitions(
    records: list[dict[str, Any]],
    fold: int,
    *,
    fold_key: str = "v5_fold",
    use_inner_es_val: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Return strictly isolated ``{"train", "es_val", "test"}`` partitions for outer ``fold``.

    ``test`` is ALWAYS all records with ``rec[fold_key] == fold`` (sealed outer test fold).
    When ``use_inner_es_val=True``, ``es_val`` is the deterministic session-disjoint inner
    early-stopping subset drawn strictly from ``rec[fold_key] != fold``, and ``train`` is the
    remainder of ``rec[fold_key] != fold``.
    """
    fold = int(fold)
    outer_test = [r for r in records if int(r[fold_key]) == fold]
    pool = [r for r in records if int(r[fold_key]) != fold]

    if use_inner_es_val:
        es_val = [r for r in pool if fold in (r.get("v5_is_inner_es_for") or ())]
        train = [r for r in pool if fold not in (r.get("v5_is_inner_es_for") or ())]
    else:
        es_val = []
        train = pool

    # Hard assertion: outer test NEVER leaks into train or es_val
    verify_zero_leakage(train + outer_test, fold_key=fold_key, train_recs=train, eval_recs=outer_test)
    if es_val:
        verify_zero_leakage(es_val + outer_test, fold_key=fold_key, train_recs=es_val, eval_recs=outer_test)
        verify_zero_leakage(train + es_val, fold_key=fold_key, train_recs=train, eval_recs=es_val)

    return {"train": train, "es_val": es_val, "test": outer_test}


# =============================================================================
# 4. In-Fold-Only Photometric Stats, Hard-Case Augmentation & Weighting
# =============================================================================

def _summarize_gray_frames(frames_list: list[np.ndarray]) -> dict[str, float] | None:
    if not frames_list:
        return None
    means, stds, p10s, p50s, p90s, sharps = [], [], [], [], [], []
    for arr in frames_list:
        arr_np = _to_numpy(arr)
        if arr_np is None or arr_np.size == 0:
            continue
        x = arr_np.astype(np.float32, copy=False)
        if x.max() > 1.5:
            x = x / 255.0
        x = np.clip(x, 0.0, 1.0)
        if x.ndim == 2:
            x = x[None, ...]
        means.append(float(x.mean()))
        stds.append(float(x.std()))
        q10, q50, q90 = np.percentile(x, [10.0, 50.0, 90.0])
        p10s.append(float(q10))
        p50s.append(float(q50))
        p90s.append(float(q90))
        if x.shape[-1] >= 2 and x.shape[-2] >= 2:
            gx = np.abs(x[..., :, 1:] - x[..., :, :-1]).mean()
            gy = np.abs(x[..., 1:, :] - x[..., :-1, :]).mean()
            sharps.append(float(0.5 * (gx + gy)))
    return {
        "count_clips": int(len(frames_list)),
        "mean": round(float(np.mean(means)), 5),
        "std": round(float(np.mean(stds)), 5),
        "p10": round(float(np.mean(p10s)), 5),
        "p50": round(float(np.mean(p50s)), 5),
        "p90": round(float(np.mean(p90s)), 5),
        "sharpness": round(float(np.mean(sharps)) if sharps else 0.032, 5),
    }


def fit_train_domain_photometric_stats(
    train_recs: list[dict[str, Any]],
    roi_cache: dict[str, np.ndarray],
    *,
    max_clips_per_group: int = 250,
    max_frames_per_clip: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute bright/dark & TOTAL/HEUR2 intensity/contrast profiles STRICTLY on ``train_recs``.

    NEVER touches any key in ``roi_cache`` that does not belong to ``train_recs``.
    Records ``train_sessions`` and ``has_empirical_dark`` for zero-leakage auditing.
    """
    rng = np.random.default_rng(int(seed))
    train_sessions = sorted({str(r["session_id"]) for r in train_recs})
    allowed_keys = {str(r["roi_key"]) for r in train_recs}

    by_light_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_ds_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        lk = str(r.get("lighting") or _infer_lighting(r.get("source_video", ""))).lower()
        ds = str(r.get("dataset") or "TOTAL")
        by_light_recs[lk].append(r)
        if lk != "dark":
            by_light_recs["all_bright_like"].append(r)
        by_ds_recs[ds].append(r)

    def _sample_group_frames(group_recs: list[dict[str, Any]]) -> list[np.ndarray]:
        if not group_recs:
            return []
        if len(group_recs) > max_clips_per_group:
            idxs = rng.choice(len(group_recs), size=max_clips_per_group, replace=False)
            picked = [group_recs[int(i)] for i in sorted(idxs)]
        else:
            picked = group_recs
        out_f: list[np.ndarray] = []
        for rec in picked:
            rk = str(rec["roi_key"])
            assert rk in allowed_keys, f"Photometric fit attempted to read non-train key: {rk}"
            if rk not in roi_cache:
                continue
            vid = roi_cache[rk]
            if vid is None or len(vid) == 0:
                continue
            t = len(vid)
            if t > max_frames_per_clip:
                f_idx = np.linspace(0, t - 1, max_frames_per_clip).round().astype(np.int64)
                out_f.append(vid[f_idx])
            else:
                out_f.append(vid)
        return out_f

    light_stats: dict[str, dict[str, float]] = {}
    for lk in ("bright", "dark", "unknown", "all_bright_like"):
        st = _summarize_gray_frames(_sample_group_frames(by_light_recs.get(lk, [])))
        if st is not None:
            light_stats[lk] = st

    ds_stats: dict[str, dict[str, float]] = {}
    for ds in ("TOTAL", "HEUR2"):
        st = _summarize_gray_frames(_sample_group_frames(by_ds_recs.get(ds, [])))
        if st is not None:
            ds_stats[ds] = st

    has_empirical_dark = bool("dark" in light_stats and light_stats["dark"]["count_clips"] >= 5)
    bright_ref = light_stats.get("bright") or light_stats.get("all_bright_like") or dict(_PHYSICS_BRIGHT_PRIOR)
    dark_ref = light_stats["dark"] if has_empirical_dark else dict(_PHYSICS_DARK_IR_PRIOR)

    return {
        "train_n_clips": len(train_recs),
        "train_n_roi_keys": len(allowed_keys),
        "train_sessions": train_sessions,
        "has_empirical_dark": has_empirical_dark,
        "by_lighting": light_stats,
        "by_dataset": ds_stats,
        "bright_ref": bright_ref,
        "dark_ref": dark_ref,
    }


def sample_v5_photometric_params(
    rec: dict[str, Any],
    train_stats: dict[str, Any],
    rng: np.random.Generator,
    *,
    force_mode: str | None = None,
) -> dict[str, Any]:
    """Sample calibrated domain-transfer photometric parameters for a single TRAINING clip.

    Returns a dict with keys:
      ``gamma_val``, ``brightness_shift``, ``contrast_scale``, ``blur_downscale``, ``noise_std``, ``mode``.
    Drop ``"mode"`` before passing ``**kwargs`` into ``build_v4_dual_roi_batch_gpu`` or
    ``build_v4_video_tube_gpu``.
    """
    lighting = str(rec.get("lighting") or _infer_lighting(rec.get("source_video", ""))).lower()
    dataset = str(rec.get("dataset") or "TOTAL")
    tags = rec.get("tags") or {}

    bright_ref = train_stats.get("bright_ref") or _PHYSICS_BRIGHT_PRIOR
    dark_ref = train_stats.get("dark_ref") or _PHYSICS_DARK_IR_PRIOR
    ds_stats = train_stats.get("by_dataset") or {}

    # Derive calibrated bright <-> dark contrast & luminance transfer anchors strictly from train_stats
    b_std = max(float(bright_ref.get("std", 0.15)), 0.05)
    d_std = max(float(dark_ref.get("std", 0.225)), 0.05)
    b_mean = float(bright_ref.get("mean", 0.59))
    d_mean = float(dark_ref.get("mean", 0.56))
    ir_contrast_ratio = float(np.clip(d_std / b_std, 1.15, 1.65))
    ir_mean_delta = float(np.clip(d_mean - b_mean, -0.14, 0.04))

    if force_mode is not None:
        mode = str(force_mode)
    else:
        u = float(rng.random())
        if lighting == "dark":
            if u < 0.45:
                mode = "dark_to_bright"
            elif u < 0.65:
                mode = "cross_domain_match"
            elif u < 0.90:
                mode = "mild_jitter"
            else:
                mode = "identity"
        else:
            # Bright or TOTAL bright-camera clips: prioritize Bright -> Dark IR synthesis on hard cases!
            if tags.get("is_cage_edge_rearing"):
                p_b2d, p_cd, p_mj = 0.55, 0.25, 0.15
            elif tags.get("is_static_head_turn") or tags.get("is_wall_hug_non_rearing"):
                p_b2d, p_cd, p_mj = 0.42, 0.28, 0.20
            elif tags.get("is_slow_other"):
                p_b2d, p_cd, p_mj = 0.30, 0.35, 0.25
            else:
                p_b2d, p_cd, p_mj = 0.22, 0.28, 0.30

            if u < p_b2d:
                mode = "bright_to_dark_ir"
            elif u < p_b2d + p_cd:
                mode = "cross_domain_match"
            elif u < p_b2d + p_cd + p_mj:
                mode = "mild_jitter"
            else:
                mode = "identity"

    if mode == "identity":
        return {
            "gamma_val": 1.0,
            "brightness_shift": 0.0,
            "contrast_scale": 1.0,
            "blur_downscale": None,
            "noise_std": 0.0,
            "mode": mode,
        }

    if mode == "bright_to_dark_ir":
        # Two physical IR dark-field sub-regimes:
        #   65% auto-gain IR specular dark-field (high contrast ~1.3-1.65x, deep shadows + bright walls)
        #   35% dim low-light IR (higher gamma, lower brightness, moderate-high contrast)
        if float(rng.random()) < 0.65:
            gamma_val = float(rng.uniform(1.08, 1.52))
            contrast_scale = float(rng.uniform(max(1.18, ir_contrast_ratio * 0.88), min(1.75, ir_contrast_ratio * 1.15)))
            brightness_shift = float(rng.uniform(ir_mean_delta - 0.08, ir_mean_delta + 0.05))
            noise_std = float(rng.uniform(0.014, 0.042))
            blur_downscale = float(rng.uniform(0.65, 0.92)) if rng.random() < 0.28 else None
        else:
            gamma_val = float(rng.uniform(1.35, 1.95))
            contrast_scale = float(rng.uniform(0.95, 1.45))
            brightness_shift = float(rng.uniform(-0.18, -0.04))
            noise_std = float(rng.uniform(0.018, 0.048))
            blur_downscale = float(rng.uniform(0.58, 0.88)) if rng.random() < 0.35 else None
        return {
            "gamma_val": round(gamma_val, 4),
            "brightness_shift": round(brightness_shift, 4),
            "contrast_scale": round(contrast_scale, 4),
            "blur_downscale": round(blur_downscale, 4) if blur_downscale is not None else None,
            "noise_std": round(noise_std, 4),
            "mode": mode,
        }

    if mode == "dark_to_bright":
        inv_c = float(np.clip(b_std / d_std, 0.58, 0.88))
        gamma_val = float(rng.uniform(0.60, 0.90))
        contrast_scale = float(rng.uniform(max(0.55, inv_c * 0.88), min(0.95, inv_c * 1.12)))
        brightness_shift = float(rng.uniform(max(-0.02, -ir_mean_delta - 0.03), min(0.14, -ir_mean_delta + 0.09)))
        noise_std = float(rng.uniform(0.0, 0.018)) if rng.random() < 0.45 else 0.0
        blur_downscale = float(rng.uniform(0.70, 0.94)) if rng.random() < 0.25 else None
        return {
            "gamma_val": round(gamma_val, 4),
            "brightness_shift": round(brightness_shift, 4),
            "contrast_scale": round(contrast_scale, 4),
            "blur_downscale": round(blur_downscale, 4) if blur_downscale is not None else None,
            "noise_std": round(noise_std, 4),
            "mode": mode,
        }

    if mode == "cross_domain_match":
        other_ds = "HEUR2" if dataset == "TOTAL" else "TOTAL"
        src_st = ds_stats.get(dataset) or bright_ref
        dst_st = ds_stats.get(other_ds) or bright_ref
        c_ratio = float(np.clip(float(dst_st.get("std", 0.15)) / max(float(src_st.get("std", 0.15)), 0.05), 0.72, 1.38))
        m_diff = float(np.clip(float(dst_st.get("mean", 0.58)) - float(src_st.get("mean", 0.58)), -0.12, 0.12))
        gamma_val = float(rng.uniform(0.78, 1.32))
        contrast_scale = float(rng.uniform(c_ratio * 0.85, c_ratio * 1.15))
        brightness_shift = float(rng.uniform(m_diff - 0.07, m_diff + 0.07))
        blur_downscale = float(rng.uniform(0.55, 0.90)) if rng.random() < 0.45 else None
        noise_std = float(rng.uniform(0.005, 0.030)) if rng.random() < 0.55 else 0.0
        return {
            "gamma_val": round(gamma_val, 4),
            "brightness_shift": round(brightness_shift, 4),
            "contrast_scale": round(contrast_scale, 4),
            "blur_downscale": round(blur_downscale, 4) if blur_downscale is not None else None,
            "noise_std": round(noise_std, 4),
            "mode": mode,
        }

    # mild_jitter
    return {
        "gamma_val": round(float(rng.uniform(0.80, 1.25)), 4),
        "brightness_shift": round(float(rng.uniform(-0.08, 0.08)), 4),
        "contrast_scale": round(float(rng.uniform(0.85, 1.18)), 4),
        "blur_downscale": round(float(rng.uniform(0.72, 0.94)), 4) if rng.random() < 0.20 else None,
        "noise_std": round(float(rng.uniform(0.0, 0.020)), 4) if rng.random() < 0.35 else 0.0,
        "mode": "mild_jitter",
    }


def compute_v5_hard_case_weights(
    train_recs: list[dict[str, Any]],
    *,
    class_power: float = 0.5,
    max_loss_weight: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute targeted oversampling probabilities & per-sample loss weights strictly on ``train_recs``.

    Returns ``(sample_probs: float64[N], loss_weights: float32[N])`` where:
      - ``sample_probs`` sums to 1.0 and boosts scarce hard cases (dark cage-edge rearing,
        bright cage-edge rearing, static head-turn, wall-hug non-rearing, and slow_other)
        alongside inverse-sqrt class & domain balancing.
      - ``loss_weights`` is clipped to ``[0.5, max_loss_weight]`` and boosts hard-case gradients
        without exploding variance.
    """
    n = len(train_recs)
    if n == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float32)

    cls_counts = [max(1, sum(1 for r in train_recs if bool(r.get("static_known", True)) and int(r["label_4way"]) == c)) for c in range(4)]
    inv_cls = [1.0 / (float(c) ** float(class_power)) for c in cls_counts]

    ds_counts = Counter(str(r.get("dataset", "TOTAL")) for r in train_recs)
    ds_inv = {k: 1.0 / (max(v, 1) ** 0.25) for k, v in ds_counts.items()}

    samp_w = np.zeros((n,), dtype=np.float64)
    loss_w = np.ones((n,), dtype=np.float32)

    for i, r in enumerate(train_recs):
        lbl = int(r["label_4way"])
        sk = bool(r.get("static_known", True))
        ds = str(r.get("dataset", "TOTAL"))
        tags = r.get("tags") or {}

        sw = (inv_cls[lbl] if sk else inv_cls[3] * 0.5) * ds_inv.get(ds, 1.0)
        lw = 1.0

        # Targeted scarce hard-case boosts (multiplicative, capped cleanly)
        if tags.get("is_dark_cage_edge_rearing"):
            sw *= 3.0
            lw *= 3.0
        elif tags.get("is_bright_cage_edge_rearing") or tags.get("is_cage_edge_rearing"):
            sw *= 2.2
            lw *= 2.4

        if tags.get("is_static_head_turn"):
            sw *= 2.4
            lw *= 2.6

        if tags.get("is_wall_hug_non_rearing"):
            sw *= 1.45
            lw *= 1.55

        if tags.get("is_slow_other"):
            sw *= 2.2
            lw *= 2.2

        samp_w[i] = max(sw, 1e-8)
        loss_w[i] = float(np.clip(lw, 0.5, float(max_loss_weight)))

    sample_probs = samp_w / samp_w.sum()
    return sample_probs, loss_w


# =============================================================================
# 5. Consistent Multimodal Feature/ROI & Vision Tube Augmentation Helpers
# =============================================================================

def mirror_v5_features(features: torch.Tensor) -> torch.Tensor:
    """Exact horizontal mirror on ``[T, 132]`` or ``[B, T, 132]`` V4/V5 features.

    Swaps left/right keypoints & velocities and negates signed lateral channels plus
    index 119 (``heading_radial_sin``) so features match LR-flipped visual embeddings exactly.
    """
    out = features.clone()
    has_b = out.ndim == 3
    if not has_b:
        out = out.unsqueeze(0)
    b, t, d = out.shape
    if d != FEATURE_DIM_V4:
        raise ValueError(f"Expected feature dim {FEATURE_DIM_V4}, got {d}")
    swap = _V3_KP_SWAP.tolist()
    neg = _V3_MIRROR_NEG_IDX.tolist()

    out[:, :, 0:14] = out[:, :, 0:14].view(b, t, 7, 2)[:, :, swap, :].reshape(b, t, 14)
    out[:, :, 14:21] = out[:, :, 14:21][:, :, swap]
    out[:, :, 21:28] = out[:, :, 21:28][:, :, swap]
    out[:, :, 28:42] = out[:, :, 28:42].view(b, t, 7, 2)[:, :, swap, :].reshape(b, t, 14)
    out[:, :, 42:49] = out[:, :, 42:49][:, :, swap]
    out[:, :, neg] *= -1.0
    out[:, :, 119] *= -1.0  # heading_radial_sin
    return out if has_b else out.squeeze(0)


def temporal_speed_warp_multimodal(
    features: torch.Tensor,
    vis_emb: torch.Tensor | None,
    mask: torch.Tensor,
    factor: float,
    *,
    min_len: int = 8,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Physically consistent joint temporal speed warp on ``(features, vis_emb, mask)``.

    Args:
      features: ``[T, 132]`` float tensor
      vis_emb: optional ``[T, D_vis]`` float tensor (aligned with ``features``)
      mask: ``[T]`` bool tensor (valid/detected frames)
      factor: speed factor (``> 1.0`` speeds up / shortens sequence; ``< 1.0`` slows down / lengthens)
      min_len: minimum output sequence length when ``T >= min_len``

    Resamples continuous features & visual embeddings via linear interpolation, binary mask
    channels via nearest-neighbor, rescales velocity/acceleration feature channels by ``factor``
    and ``factor**2``, updates ``stationary_body_index`` (idx 128), and strictly zeroes absent frames.
    """
    if features.ndim != 2 or features.shape[1] != FEATURE_DIM_V4:
        raise ValueError(f"Expected features shape [T, {FEATURE_DIM_V4}], got {tuple(features.shape)}")
    t_orig = int(features.shape[0])
    if vis_emb is not None and (vis_emb.ndim != 2 or int(vis_emb.shape[0]) != t_orig):
        raise ValueError(f"vis_emb shape {tuple(vis_emb.shape)} must match T={t_orig}")
    if mask.ndim != 1 or int(mask.shape[0]) != t_orig:
        raise ValueError(f"mask shape {tuple(mask.shape)} must match T={t_orig}")

    fac = float(factor)
    if fac <= 0.0:
        raise ValueError(f"factor must be > 0, got {fac}")

    if t_orig < 2 or abs(fac - 1.0) < 1e-3:
        f_out = features.float().clone()
        m_out = mask.bool().clone()
        v_out = vis_emb.float().clone() if vis_emb is not None else None
        f_out[~m_out] = 0.0
        if v_out is not None:
            v_out[~m_out] = 0.0
        return f_out, v_out, m_out

    new_t = max(min(min_len, t_orig), int(round(t_orig / fac)))
    if new_t == t_orig:
        new_t = max(2, t_orig - 1) if fac > 1.0 else (t_orig + 1)

    device = features.device
    f_in = features.float()
    m_in = mask.bool()

    # Linear interpolation for continuous features [1, D, T] -> [new_t, D]
    f_lin = F.interpolate(
        f_in.transpose(0, 1).unsqueeze(0),
        size=new_t,
        mode="linear",
        align_corners=False,
    ).squeeze(0).transpose(0, 1)

    # Nearest-neighbor for binary validity channels & frame mask
    nn_idx = torch.linspace(0, t_orig - 1, new_t, device=device).round().long().clamp(0, t_orig - 1)
    m_out = m_in[nn_idx]
    bin_idx = torch.as_tensor(_V5_BINARY_MASK_FEAT_IDX, device=device, dtype=torch.long)
    f_lin[:, bin_idx] = f_in[nn_idx][:, bin_idx]

    # Rescale time-derivative channels consistently with apparent speed change
    eff_fac = float(t_orig) / float(new_t)
    sp1 = torch.as_tensor(_V3_SPEED_POW1_IDX, device=device, dtype=torch.long)
    sp2 = torch.as_tensor(_V3_SPEED_POW2_IDX, device=device, dtype=torch.long)
    f_lin[:, sp1] = (f_lin[:, sp1] * eff_fac).clamp(-20.0, 20.0)
    f_lin[:, sp2] = (f_lin[:, sp2] * (eff_fac * eff_fac)).clamp(0.0, 5.0)

    # Recompute stationary_body_index (128) cleanly from warped center speeds (72, 78)
    speed_ok = m_out & (f_lin[:, 52] > 0.5) & (f_lin[:, 129] < 0.5)
    stat_recomp = torch.exp(-f_lin[:, 72].clamp_min(0.0) / 0.15) * torch.exp(-f_lin[:, 78].clamp_min(0.0) / 0.15)
    f_lin[:, 128] = torch.where(speed_ok, stat_recomp, torch.zeros_like(stat_recomp))

    # Zero absent frames strictly
    f_lin[~m_out] = 0.0

    v_out: torch.Tensor | None = None
    if vis_emb is not None:
        v_in = vis_emb.float()
        v_out = F.interpolate(
            v_in.transpose(0, 1).unsqueeze(0),
            size=new_t,
            mode="linear",
            align_corners=False,
        ).squeeze(0).transpose(0, 1)
        v_out[~m_out] = 0.0

    return f_lin, v_out, m_out


def apply_consistent_v5_multimodal_aug(
    features: torch.Tensor,
    vis_emb_normal: torch.Tensor,
    vis_emb_mirror: torch.Tensor,
    mask: torch.Tensor,
    rng: np.random.Generator,
    *,
    vis_emb_dark_synth: torch.Tensor | None = None,
    vis_emb_dark_synth_mirror: torch.Tensor | None = None,
    mirror_prob: float = 0.5,
    speed_prob: float = 0.5,
    speed_range: tuple[float, float] = (0.80, 1.25),
    dark_synth_prob: float = 0.35,
    noise_std: float = 0.01,
    max_t: int = 256,
) -> dict[str, Any]:
    """One-stop Stage-2 consistent multimodal augmentation (zero visual-kinematic mismatch).

    Guarantees:
      - Horizontal mirror flips BOTH ``features`` and chooses matching mirrored ``vis_emb``.
      - Optional ``dark_synth`` visual view mixing preserves exact mirror consistency.
      - Temporal speed warp resamples ``features``, ``vis_emb``, and ``mask`` jointly.
      - Random crop jitter slices all 3 tensors identically to ``<= max_t`` frames.
    """
    t_len = min(int(features.shape[0]), int(vis_emb_normal.shape[0]), int(mask.shape[0]))
    f = features[:t_len].float().clone()
    m = mask[:t_len].bool().clone()

    mirrored = bool(float(rng.random()) < float(mirror_prob))
    used_dark_synth = False
    if (
        vis_emb_dark_synth is not None
        and float(rng.random()) < float(dark_synth_prob)
    ):
        used_dark_synth = True
        if mirrored and vis_emb_dark_synth_mirror is not None:
            v = vis_emb_dark_synth_mirror[:t_len].float().clone()
        elif mirrored:
            # Never pair mirrored kinematics with un-mirrored visual embedding!
            mirrored = False
            v = vis_emb_dark_synth[:t_len].float().clone()
        else:
            v = vis_emb_dark_synth[:t_len].float().clone()
    else:
        v = (vis_emb_mirror[:t_len] if mirrored else vis_emb_normal[:t_len]).float().clone()

    if mirrored:
        f = mirror_v5_features(f)

    speed_factor = 1.0
    if t_len >= 12 and float(rng.random()) < float(speed_prob):
        speed_factor = float(rng.uniform(float(speed_range[0]), float(speed_range[1])))
        f, v, m = temporal_speed_warp_multimodal(f, v, m, speed_factor, min_len=8)

    # Consistent temporal crop jitter
    cur_t = int(f.shape[0])
    if max_t > 0 and cur_t > int(max_t):
        st = int(rng.integers(0, cur_t - int(max_t) + 1))
        en = st + int(max_t)
        f, v, m = f[st:en], v[st:en], m[st:en]

    # Mild masked Gaussian jitter on continuous kinematic features (never corrupt binary masks)
    if noise_std > 0.0 and float(rng.random()) < 0.65:
        noise = torch.from_numpy(rng.normal(0.0, float(noise_std), size=f.shape).astype(np.float32)).to(f.device)
        bin_idx = torch.as_tensor(_V5_BINARY_MASK_FEAT_IDX, device=f.device, dtype=torch.long)
        noise[:, bin_idx] = 0.0
        f = f + noise * m.unsqueeze(-1).float()

    f[~m] = 0.0
    v[~m] = 0.0
    return {
        "features": f,
        "vis_emb": v,
        "mask": m,
        "mirrored": mirrored,
        "speed_factor": round(speed_factor, 4),
        "used_dark_synth": used_dark_synth,
    }


def sample_v5_vision_tube_spatial_aug(
    rng: np.random.Generator,
    *,
    rotate_prob: float = 1.0,
    flip_h_prob: float = 0.5,
    flip_v_prob: float = 0.5,
    scale_range: tuple[float, float] = (0.90, 1.05),
    shift_max: float = 0.06,
    speed_range: tuple[float, float] = (0.80, 1.25),
) -> dict[str, Any]:
    """Sample wall-preserving spatial & temporal jitter parameters for Route 2 video tubes."""
    return {
        "rotate_deg": round(float(rng.uniform(0.0, 360.0)), 3) if float(rng.random()) < float(rotate_prob) else 0.0,
        "flip_h": bool(float(rng.random()) < float(flip_h_prob)),
        "flip_v": bool(float(rng.random()) < float(flip_v_prob)),
        "scale": round(float(rng.uniform(float(scale_range[0]), float(scale_range[1]))), 4),
        "shift_x": round(float(rng.uniform(-float(shift_max), float(shift_max))), 4),
        "shift_y": round(float(rng.uniform(-float(shift_max), float(shift_max))), 4),
        "speed_factor": round(float(rng.uniform(float(speed_range[0]), float(speed_range[1]))), 4),
    }


def apply_v5_tube_affine_jitter(
    tube: torch.Tensor,
    *,
    scale: float = 1.0,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> torch.Tensor:
    """Apply mild wall-preserving scale & translation jitter to a ``[4, T, H, W]`` or ``[B, 4, T, H, W]`` tube."""
    if abs(float(scale) - 1.0) < 1e-4 and abs(float(shift_x)) < 1e-4 and abs(float(shift_y)) < 1e-4:
        return tube
    has_b = tube.ndim == 5
    x = tube if has_b else tube.unsqueeze(0)
    b, c, t, h, w = x.shape
    inv_s = 1.0 / max(float(scale), 0.5)
    # Reshape [B, C, T, H, W] -> [B*T, C, H, W]
    x_bt = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    mat = torch.tensor(
        [[inv_s, 0.0, float(shift_x)], [0.0, inv_s, float(shift_y)]],
        device=x.device,
        dtype=torch.float32,
    ).unsqueeze(0).expand(b * t, -1, -1)
    grid = F.affine_grid(mat, size=x_bt.shape, align_corners=False)
    warped = F.grid_sample(x_bt.float(), grid, mode="bilinear", padding_mode="border", align_corners=False).to(x.dtype)
    out = warped.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
    return out if has_b else out.squeeze(0)


# =============================================================================
# 6. Leakage-Free OOF Probability Calibration, Fusion & Comprehensive V5 Eval
# =============================================================================

def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-12)


def apply_calibrated_decoding(
    probs_frame: np.ndarray,
    calib: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply temperature + 4-class logit bias (+ optional per-class thresholds) to ``[T, 4]`` probs.

    Returns ``(cal_probs: float64[T, 4], pred_frame: int64[T])``.
    """
    p_np = _to_numpy(probs_frame)
    p = np.asarray(p_np, dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    if p.shape[-1] != 4:
        raise ValueError(f"Expected probs_frame last dim 4, got {p.shape}")

    if calib is None:
        cal_p = np.clip(p, 0.0, 1.0)
        cal_p = cal_p / np.maximum(cal_p.sum(axis=-1, keepdims=True), 1e-12)
        return cal_p, np.argmax(cal_p, axis=-1).astype(np.int64)

    temp = max(float(calib.get("temperature", 1.0)), 1e-3)
    bias = np.asarray(calib.get("logit_bias", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    if bias.shape != (4,):
        raise ValueError(f"Expected logit_bias shape (4,), got {bias.shape}")

    logits = np.log(np.clip(p, 1e-6, 1.0)) / temp + bias[None, :]
    cal_p = _softmax_np(logits)
    pred = np.argmax(cal_p, axis=-1).astype(np.int64)

    thresholds = calib.get("class_thresholds")
    if isinstance(thresholds, dict):
        # Optional gating for target classes 0, 1, 2: if predicted target prob < threshold, fall back to other (3)
        for ci, cname in enumerate(CLASSES_4WAY_V5[:3]):
            thr = thresholds.get(cname)
            if thr is not None:
                below = (pred == ci) & (cal_p[:, ci] < float(thr))
                pred[below] = 3
    return cal_p, pred


def _clip_calibration_objective(
    log_p_clip: np.ndarray,
    y_true: np.ndarray,
    is_cer: np.ndarray,
    is_whnr: np.ndarray,
    is_sht: np.ndarray,
    is_slwo: np.ndarray,
    temp: float,
    bias: np.ndarray,
    *,
    fp_penalty_wall_hug: float,
    fp_penalty_static_ht: float,
    fp_penalty_slow_other: float,
    fn_penalty_cage_edge: float,
) -> float:
    logits = log_p_clip / temp + bias[None, :]
    pred = np.argmax(logits, axis=1)

    f1s = []
    for c in range(4):
        tp = int(((y_true == c) & (pred == c)).sum())
        fp = int(((y_true != c) & (pred == c)).sum())
        fn = int(((y_true == c) & (pred != c)).sum())
        f1s.append((2.0 * tp) / max(2.0 * tp + fp + fn, 1.0))

    macro3 = (f1s[0] + f1s[1] + f1s[2]) / 3.0
    other_f1 = f1s[3]

    cer_fn = float(((pred != 1) & is_cer).sum()) / max(int(is_cer.sum()), 1) if is_cer.any() else 0.0
    whnr_fp = float(((pred == 1) & is_whnr).sum()) / max(int(is_whnr.sum()), 1) if is_whnr.any() else 0.0
    sht_fp = float(((pred == 1) & is_sht).sum()) / max(int(is_sht.sum()), 1) if is_sht.any() else 0.0
    slwo_fp = float(((pred == 2) & is_slwo).sum()) / max(int(is_slwo.sum()), 1) if is_slwo.any() else 0.0
    reg = 0.005 * float(np.sum(bias ** 2))

    return (
        macro3
        + 0.15 * other_f1
        - fp_penalty_wall_hug * whnr_fp
        - fp_penalty_static_ht * sht_fp
        - fp_penalty_slow_other * slwo_fp
        - fn_penalty_cage_edge * cer_fn
        - reg
    )


def fit_logit_bias_and_thresholds(
    oof_records: list[dict[str, Any]],
    *,
    fp_penalty_wall_hug: float = 0.15,
    fp_penalty_static_ht: float = 0.15,
    fp_penalty_slow_other: float = 0.15,
    fn_penalty_cage_edge: float = 0.15,
    fit_folds: list[int] | None = None,
) -> dict[str, Any]:
    """Fit 4-class logit bias & temperature strictly on ``oof_records`` (NEVER on evaluated test fold).

    Optimizes ``macro_3target`` F1 + ``0.15 * other`` F1 minus hard-case FP/FN penalties using
    fast deterministic multi-scale coordinate ascent. Records ``fit_sessions`` and ``fit_folds``
    for zero-leakage verification.
    """
    if not oof_records:
        return {
            "temperature": 1.0,
            "logit_bias": [0.0, 0.0, 0.0, 0.0],
            "class_thresholds": None,
            "fit_clips": 0,
            "fit_sessions": [],
            "fit_folds": list(fit_folds) if fit_folds is not None else [],
            "objective_raw": 0.0,
            "objective_calibrated": 0.0,
        }

    clip_probs = np.stack(
        [np.asarray(_to_numpy(r["probs_frame"]), dtype=np.float64).mean(axis=0) for r in oof_records],
        axis=0,
    )
    log_p_clip = np.log(np.clip(clip_probs, 1e-6, 1.0))
    y_true = np.array([int(r["label_4way"]) for r in oof_records], dtype=np.int64)
    is_cer = np.array([bool(r.get("tags", {}).get("is_cage_edge_rearing", False)) for r in oof_records], dtype=bool)
    is_whnr = np.array([bool(r.get("tags", {}).get("is_wall_hug_non_rearing", False)) for r in oof_records], dtype=bool)
    is_sht = np.array([bool(r.get("tags", {}).get("is_static_head_turn", False)) for r in oof_records], dtype=bool)
    is_slwo = np.array([bool(r.get("tags", {}).get("is_slow_other", False)) for r in oof_records], dtype=bool)

    kw = dict(
        fp_penalty_wall_hug=float(fp_penalty_wall_hug),
        fp_penalty_static_ht=float(fp_penalty_static_ht),
        fp_penalty_slow_other=float(fp_penalty_slow_other),
        fn_penalty_cage_edge=float(fn_penalty_cage_edge),
    )

    zero_b = np.zeros((4,), dtype=np.float64)
    raw_obj = _clip_calibration_objective(log_p_clip, y_true, is_cer, is_whnr, is_sht, is_slwo, 1.0, zero_b, **kw)

    best_temp = 1.0
    best_bias = zero_b.copy()
    best_obj = raw_obj

    # Coarse-to-fine coordinate ascent over temperature + 3 free bias degrees (class 3 anchored at 0)
    for temp in (0.75, 1.0, 1.30, 1.65):
        b = np.zeros((4,), dtype=np.float64)
        cur = _clip_calibration_objective(log_p_clip, y_true, is_cer, is_whnr, is_sht, is_slwo, temp, b, **kw)
        for step_grid in (
            np.linspace(-1.6, 1.6, 17),
            np.linspace(-0.45, 0.45, 13),
            np.linspace(-0.14, 0.14, 15),
        ):
            for _round in range(2):
                changed = False
                for c in (0, 1, 2):
                    base_c = b[c]
                    local_best_v = base_c
                    local_best_obj = cur
                    for delta in step_grid:
                        cand_v = float(np.clip(base_c + delta, -2.5, 2.5))
                        b[c] = cand_v
                        sc = _clip_calibration_objective(
                            log_p_clip, y_true, is_cer, is_whnr, is_sht, is_slwo, temp, b, **kw
                        )
                        if sc > local_best_obj + 1e-9:
                            local_best_obj = sc
                            local_best_v = cand_v
                    b[c] = local_best_v
                    if local_best_obj > cur + 1e-9:
                        cur = local_best_obj
                        changed = True
                if not changed:
                    break
        if cur > best_obj + 1e-9:
            best_obj = cur
            best_temp = temp
            best_bias = b.copy()

    # Mean-center bias (softmax-invariant canonical form)
    best_bias = best_bias - best_bias.mean()

    fit_sessions = sorted({str(r["session_id"]) for r in oof_records if r.get("session_id")})
    if fit_folds is None:
        inferred = sorted({int(r["v5_fold"]) for r in oof_records if "v5_fold" in r and r["v5_fold"] is not None})
    else:
        inferred = sorted({int(x) for x in fit_folds})

    return {
        "temperature": round(float(best_temp), 4),
        "logit_bias": [round(float(x), 5) for x in best_bias.tolist()],
        "class_thresholds": None,
        "fit_clips": len(oof_records),
        "fit_sessions": fit_sessions,
        "fit_folds": inferred,
        "objective_raw": round(float(raw_obj), 5),
        "objective_calibrated": round(float(best_obj), 5),
    }


def fit_nested_oof_calibration(
    oof_records: list[dict[str, Any]],
    *,
    fold_key: str = "v5_fold",
    **fit_kwargs: Any,
) -> dict[str, Any]:
    """Strict nested out-of-fold calibration: for each fold ``f``, fit strictly on folds ``!= f``."""
    folds = sorted({int(r[fold_key]) for r in oof_records})
    per_fold_calibs: dict[int, dict[str, Any]] = {}
    calibrated_records: list[dict[str, Any]] = []

    for f in folds:
        fit_sub = [r for r in oof_records if int(r[fold_key]) != f]
        eval_sub = [r for r in oof_records if int(r[fold_key]) == f]
        fit_sess = {str(r["session_id"]) for r in fit_sub if r.get("session_id")}
        eval_sess = {str(r["session_id"]) for r in eval_sub if r.get("session_id")}
        assert fit_sess.isdisjoint(eval_sess), f"Calibration leakage on fold {f}: {fit_sess & eval_sess}"

        cal_f = fit_logit_bias_and_thresholds(
            fit_sub,
            fit_folds=[x for x in folds if x != f],
            **fit_kwargs,
        )
        assert set(cal_f["fit_sessions"]).isdisjoint(eval_sess), f"fit_sessions leaked into fold {f}"
        per_fold_calibs[int(f)] = cal_f

        for r in eval_sub:
            cal_p, _ = apply_calibrated_decoding(np.asarray(_to_numpy(r["probs_frame"]), dtype=np.float64), cal_f)
            rc = dict(r)
            rc["probs_frame_raw"] = r["probs_frame"]
            rc["probs_frame"] = cal_p
            calibrated_records.append(rc)

    deploy_calib = fit_logit_bias_and_thresholds(oof_records, fit_folds=folds, **fit_kwargs)
    deploy_calib["deploy_only_fit_on_all_oof"] = True

    return {
        "per_fold_calibs": per_fold_calibs,
        "deploy_calib": deploy_calib,
        "calibrated_records": calibrated_records,
    }


def _binary_metrics_v5(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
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


def _macro_avg_v5(cls_dict: dict[str, dict[str, Any]], names: tuple[str, ...]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for k in ("precision", "recall", "f1", "pr_auc", "roc_auc"):
        vals = [cls_dict[n][k] for n in names if n in cls_dict and cls_dict[n][k] is not None]
        out[k] = round(float(np.mean(vals)), 4) if vals else None
    return out


def _eval_decoded_records(decoded: list[dict[str, Any]]) -> dict[str, Any]:
    if not decoded:
        return {"clips": 0, "frames": 0}

    clip_y = np.array([int(r["label_4way"]) for r in decoded], dtype=np.int64)
    clip_probs = np.stack([r["_clip_prob"] for r in decoded], axis=0)
    clip_pred = np.array([int(r["_clip_pred"]) for r in decoded], dtype=np.int64)

    frame_y = np.concatenate([np.full((r["_frame_pred"].shape[0],), int(r["label_4way"]), dtype=np.int64) for r in decoded], axis=0)
    frame_p = np.concatenate([r["_frame_prob"] for r in decoded], axis=0)
    frame_pred = np.concatenate([r["_frame_pred"] for r in decoded], axis=0)

    def _pack(y: np.ndarray, p: np.ndarray, pr: np.ndarray) -> dict[str, Any]:
        cls_m = {
            name: _binary_metrics_v5((y == i).astype(np.int64), p[:, i], (pr == i).astype(np.int64))
            for i, name in enumerate(CLASSES_4WAY_V5)
        }
        cm = np.zeros((4, 4), dtype=np.int64)
        for ti in range(4):
            for pi in range(4):
                cm[ti, pi] = int(((y == ti) & (pr == pi)).sum())
        return {
            "classes": cls_m,
            "macro_3target": _macro_avg_v5(cls_m, ("grooming", "rear_climb", "static")),
            "macro_4way": _macro_avg_v5(cls_m, CLASSES_4WAY_V5),
            "confusion_matrix_4x4": cm.tolist(),
        }

    def _rate(subset_fn, is_err_fn) -> dict[str, Any]:
        sel = [r for r in decoded if subset_fn(r)]
        if not sel:
            return {"clips": 0, "error_clips": 0, "clip_rate": None, "frames": 0, "error_frames": 0, "frame_rate": None}
        err_c = sum(1 for r in sel if is_err_fn(int(r["_clip_pred"])))
        tot_f = sum(int(r["_frame_pred"].size) for r in sel)
        err_f = sum(int(sum(1 for x in r["_frame_pred"] if is_err_fn(int(x)))) for r in sel)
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
        "cage_edge_rearing_bright_fn_rate": _rate(
            lambda r: bool(
                r.get("tags", {}).get(
                    "is_bright_cage_edge_rearing",
                    r.get("tags", {}).get("is_cage_edge_rearing", False) and str(r.get("lighting", "")).lower() != "dark",
                )
            ),
            lambda p: p != 1,
        ),
        "cage_edge_rearing_dark_fn_rate": _rate(
            lambda r: bool(
                r.get("tags", {}).get(
                    "is_dark_cage_edge_rearing",
                    r.get("tags", {}).get("is_cage_edge_rearing", False) and str(r.get("lighting", "")).lower() == "dark",
                )
            ),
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
        "slow_other_to_static_fp_rate": _rate(
            lambda r: bool(r.get("tags", {}).get("is_slow_other", False)),
            lambda p: p == 2,
        ),
        "static_to_grooming_fp_rate": _rate(
            lambda r: int(r["label_4way"]) == 2,
            lambda p: p == 0,
        ),
        "static_to_rearing_fp_rate": _rate(
            lambda r: int(r["label_4way"]) == 2,
            lambda p: p == 1,
        ),
        "other_to_static_fp_rate": _rate(
            lambda r: int(r["label_4way"]) == 3,
            lambda p: p == 2,
        ),
    }

    lighting_split: dict[str, Any] = {}
    for lk in ("bright", "dark", "unknown"):
        sub = [r for r in decoded if str(r.get("lighting", "unknown")).lower() == lk]
        if sub:
            sy = np.array([int(r["label_4way"]) for r in sub], dtype=np.int64)
            sp = np.stack([r["_clip_prob"] for r in sub], axis=0)
            spr = np.array([int(r["_clip_pred"]) for r in sub], dtype=np.int64)
            lighting_split[lk] = {
                "clips": len(sub),
                "clip_level": _pack(sy, sp, spr),
            }

    domain_split: dict[str, Any] = {}
    domain_preds = {
        "TOTAL": lambda r: str(r.get("dataset", "")) == "TOTAL",
        "HEUR2": lambda r: str(r.get("dataset", "")) == "HEUR2",
        "v4_val_ood_clean": lambda r: bool(r.get("in_v4_val_ood_clean", False)),
        "v4_val_total_ood": lambda r: bool(r.get("in_v4_val_total_ood", False)),
    }
    for dname, dfn in domain_preds.items():
        sub = [r for r in decoded if dfn(r)]
        if sub:
            sy = np.array([int(r["label_4way"]) for r in sub], dtype=np.int64)
            sp = np.stack([r["_clip_prob"] for r in sub], axis=0)
            spr = np.array([int(r["_clip_pred"]) for r in sub], dtype=np.int64)
            domain_split[dname] = {
                "clips": len(sub),
                "clip_level": _pack(sy, sp, spr),
            }

    return {
        "clips": len(decoded),
        "frames": int(frame_y.size),
        "clip_level": _pack(clip_y, clip_probs, clip_pred),
        "frame_level": _pack(frame_y, frame_p, frame_pred),
        "hard_case_diagnostics": hard_cases,
        "lighting_split": lighting_split,
        "domain_split": domain_split,
    }


def evaluate_v5_predictions(
    clip_records: list[dict[str, Any]],
    calib: dict[str, Any] | None = None,
    *,
    per_fold_calibs: dict[int, dict[str, Any]] | None = None,
    fold_key: str = "v5_fold",
    strict_calib_isolation: bool = True,
) -> dict[str, Any]:
    """Evaluate V5 4-way predictions reporting BOTH raw ``argmax`` and calibrated metrics.

    Supports either a single held-out ``calib`` dict (e.g. fitted on OOF, applied to locked test)
    OR ``per_fold_calibs`` (strict nested OOF calibration keyed by ``fold_key``).
    When ``strict_calib_isolation=True``, asserts that no record's ``session_id`` appears in
    the ``fit_sessions`` of the calibration dict applied to it.
    """
    if not clip_records:
        return {"clips": 0, "raw": {"clips": 0}, "calibrated": None}

    def _decode_all(use_calib: bool) -> list[dict[str, Any]]:
        out = []
        for r in clip_records:
            pf = np.asarray(_to_numpy(r["probs_frame"]), dtype=np.float64)
            if pf.ndim == 1:
                pf = pf[None, :]
            c_use = None
            if use_calib:
                if per_fold_calibs is not None:
                    f = int(r[fold_key])
                    c_use = per_fold_calibs.get(f, per_fold_calibs.get(str(f)))  # type: ignore[arg-type]
                    if c_use is None:
                        raise KeyError(f"Missing calibration for {fold_key}={f}")
                else:
                    c_use = calib
                if strict_calib_isolation and c_use is not None and r.get("session_id"):
                    fit_s = set(c_use.get("fit_sessions") or ())
                    assert str(r["session_id"]) not in fit_s, (
                        f"Calibration leakage detected: session {r['session_id']} was in calib['fit_sessions']!"
                    )

            cal_p, frame_pr = apply_calibrated_decoding(pf, c_use)
            clip_p = cal_p.mean(axis=0)
            _, clip_pr_arr = apply_calibrated_decoding(clip_p[None, :], None if c_use is None else {"temperature": 1.0, "logit_bias": [0.0, 0.0, 0.0, 0.0], "class_thresholds": c_use.get("class_thresholds")})
            rec_d = dict(r)
            rec_d["_frame_prob"] = cal_p
            rec_d["_frame_pred"] = frame_pr
            rec_d["_clip_prob"] = clip_p
            rec_d["_clip_pred"] = int(clip_pr_arr[0])
            out.append(rec_d)
        return out

    raw_metrics = _eval_decoded_records(_decode_all(use_calib=False))
    cal_metrics = _eval_decoded_records(_decode_all(use_calib=True)) if (calib is not None or per_fold_calibs is not None) else None

    return {
        "clips": len(clip_records),
        "raw": raw_metrics,
        "calibrated": cal_metrics,
    }


def blend_route_probabilities(
    r1_probs: np.ndarray,
    r2_probs: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Blend Route 1 ``[T1, 4]`` and Route 2 ``[T2, 4]`` frame probabilities: ``alpha * R1 + (1-alpha) * R2``.

    If ``T1 != T2`` (e.g. 30 FPS vs 32-frame tube), linearly resamples ``r2_probs`` to match ``T1``.
    """
    p1 = np.asarray(_to_numpy(r1_probs), dtype=np.float64)
    p2 = np.asarray(_to_numpy(r2_probs), dtype=np.float64)
    if p1.ndim == 1:
        p1 = p1[None, :]
    if p2.ndim == 1:
        p2 = p2[None, :]
    t1, t2 = p1.shape[0], p2.shape[0]
    if t2 != t1:
        if t2 == 1:
            p2 = np.repeat(p2, t1, axis=0)
        else:
            x_old = np.linspace(0.0, 1.0, t2)
            x_new = np.linspace(0.0, 1.0, t1)
            p2 = np.stack([np.interp(x_new, x_old, p2[:, c]) for c in range(4)], axis=1)
    a = float(np.clip(alpha, 0.0, 1.0))
    blended = a * p1 + (1.0 - a) * p2
    blended = np.clip(blended, 0.0, 1.0)
    return blended / np.maximum(blended.sum(axis=-1, keepdims=True), 1e-12)


def fit_nested_fusion_and_calibration(
    r1_oof_records: list[dict[str, Any]],
    r2_oof_records: list[dict[str, Any]],
    *,
    fold_key: str = "v5_fold",
    alpha_grid: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 0.85, 1.0),
    **calib_kwargs: Any,
) -> dict[str, Any]:
    """Fit Route 1 + Route 2 fusion ``alpha`` and logit-bias calibration strictly via nested OOF.

    Aligns Route 1 & Route 2 records by ``roi_key`` (asserting identical ``label_4way``,
    ``session_id``, and ``fold_key``!). For each outer fold ``f``, picks the best ``(alpha_f, calib_f)``
    strictly on OOF folds ``!= f``, then evaluates once on fold ``f``.
    """
    r2_by_rk = {str(r["roi_key"]): r for r in r2_oof_records}
    aligned: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for r1 in r1_oof_records:
        rk = str(r1["roi_key"])
        if rk not in r2_by_rk:
            continue
        r2 = r2_by_rk[rk]
        assert int(r1["label_4way"]) == int(r2["label_4way"]), f"Label mismatch on roi_key={rk}"
        assert str(r1["session_id"]) == str(r2["session_id"]), f"Session mismatch on roi_key={rk}"
        assert int(r1[fold_key]) == int(r2[fold_key]), f"Fold mismatch on roi_key={rk}: R1={r1[fold_key]} vs R2={r2[fold_key]}"
        aligned.append((r1, r2))

    if not aligned:
        raise ValueError("No overlapping roi_key records between Route 1 and Route 2 OOF predictions")

    folds = sorted({int(r1[fold_key]) for r1, _ in aligned})
    per_fold_fusion: dict[int, dict[str, Any]] = {}
    nested_fused_raw: list[dict[str, Any]] = []
    per_fold_calibs: dict[int, dict[str, Any]] = {}

    def _make_fused_list(pairs: list[tuple[dict[str, Any], dict[str, Any]]], alpha: float) -> list[dict[str, Any]]:
        res = []
        for r1, r2 in pairs:
            rec = dict(r1)
            rec["probs_frame"] = blend_route_probabilities(r1["probs_frame"], r2["probs_frame"], alpha)
            res.append(rec)
        return res

    for f in folds:
        fit_pairs = [(r1, r2) for r1, r2 in aligned if int(r1[fold_key]) != f]
        eval_pairs = [(r1, r2) for r1, r2 in aligned if int(r1[fold_key]) == f]
        fit_sess = {str(r1["session_id"]) for r1, _ in fit_pairs}
        eval_sess = {str(r1["session_id"]) for r1, _ in eval_pairs}
        assert fit_sess.isdisjoint(eval_sess), f"Fusion leakage on fold {f}: {fit_sess & eval_sess}"

        best_alpha = 0.5
        best_calib = None
        best_obj = -float("inf")
        for alpha in alpha_grid:
            fused_fit = _make_fused_list(fit_pairs, float(alpha))
            cal = fit_logit_bias_and_thresholds(fused_fit, fit_folds=[x for x in folds if x != f], **calib_kwargs)
            if float(cal["objective_calibrated"]) > best_obj + 1e-9:
                best_obj = float(cal["objective_calibrated"])
                best_alpha = float(alpha)
                best_calib = cal

        assert best_calib is not None
        assert set(best_calib["fit_sessions"]).isdisjoint(eval_sess)
        per_fold_fusion[int(f)] = {"alpha": best_alpha, "calib": best_calib}
        per_fold_calibs[int(f)] = best_calib
        nested_fused_raw.extend(_make_fused_list(eval_pairs, best_alpha))

    # Deploy-only fit across all OOF folds (never used to evaluate nested_fused_raw!)
    best_dep_alpha = 0.5
    best_dep_calib = None
    best_dep_obj = -float("inf")
    for alpha in alpha_grid:
        fused_all = _make_fused_list(aligned, float(alpha))
        cal = fit_logit_bias_and_thresholds(fused_all, fit_folds=folds, **calib_kwargs)
        if float(cal["objective_calibrated"]) > best_dep_obj + 1e-9:
            best_dep_obj = float(cal["objective_calibrated"])
            best_dep_alpha = float(alpha)
            best_dep_calib = cal
    assert best_dep_calib is not None
    best_dep_calib["deploy_only_fit_on_all_oof"] = True

    eval_result = evaluate_v5_predictions(
        nested_fused_raw,
        per_fold_calibs=per_fold_calibs,
        fold_key=fold_key,
        strict_calib_isolation=True,
    )
    return {
        "n_aligned_clips": len(aligned),
        "per_fold_fusion": per_fold_fusion,
        "deploy_fusion": {
            "alpha": best_dep_alpha,
            "calib": best_dep_calib,
        },
        "nested_oof_records": nested_fused_raw,
        "per_fold_calibs": per_fold_calibs,
        "evaluation": eval_result,
    }
