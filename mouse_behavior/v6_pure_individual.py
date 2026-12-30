"""V6 Pure-Individual 4-Way Context-MIL Core Library.

Domain & architectural invariants (enforced by hard assertions & unit tests):
  1. Pure Individual 4-Way Decoupling (ZERO Social Negatives):
     - Strictly trains and evaluates on 4 mutually exclusive pure-individual classes:
         0: ``grooming``   (``Grooming``)
         1: ``rear_climb`` (``Rearing``, ``Climbing``, ``Rear/Climb``)
         2: ``static``     (``Static``)
         3: ``moving``     (``Moving`` — pure non-social locomotion)
     - Excludes ALL 7 social behaviors (``Approach``, ``Dispersal``,
       ``Snout-head_contact``, ``Snout-rear_contact``, ``Attack``, ``Chasing``,
       ``Group locomotion``) and all group states completely.
     - Applies human audit overrides (``reviews/v5_audit_206/v6_audit_overrides.json``:
       relabels + drops quarantined ``discard`` & ``other_unclassified``) BEFORE splitting,
       preserving ``roi_key`` for ROI `.mp4` lookup, and recomputes all per-clip hard-case
       tags using the updated ``label_4way``.
  2. Context-Rich vs Pure-Segment Handling:
     - ``v6_context_mil_loss`` combines:
         (a) Edge-Relaxed + Self-Guided Frame CE (for episodic G/R clips with ``T >= 24``,
             center ``[20%..80%]`` weight ``1.0``, outer margins decayed smoothly to ``0.25``,
             and post-warmup relaxation on non-core context frames with high ``static/moving``
             probability while keeping core frames strong; uniform ``1.0`` for short clips
             and steady-state ``static``/``moving``),
         (b) MIL Clip-Level CE via class-aware Soft Top-K / LogSumExp pooling over frame logits
             (``k = max(4, int(0.40 * T))`` for episodic G/R; sustained mean+p60 for S/M),
         (c) Weighted Soft-Dice + Truncated-MSE + MIL-weighted SupCon + hard-case weighting
             + optional 4-way KL KD.
     - ``apply_consistent_v6_multimodal_aug`` adds Dual-Scale Context/Core Crop augmentation
       (full context p=0.55, tight center-core 45%-75% p=0.35, offset-core p=0.10) alongside
       exact mirror + temporal speed warp + train-only ``dark_synth`` consistency.
     - ``sample_v6_vision_tube_indices`` + ``build_v6_eval_windows`` + ``aggregate_v6_window_probs``
       fix V5 Route 2's 2.13s single-crop truncation bug on long context-rich clips.
  3. Zero-Leakage Nested-OOF Decoding, Fusion & Calibration:
     - Evaluates BOTH standard clip-mean (apples-to-apples vs V5) AND Context-MIL clip decoding
       (nested-OOF tuned blend of clip-mean & top-K peak window probabilities on ``fold != f``).
     - Evaluates BOTH linear alpha fusion AND lightweight Nested-OOF Stacking Meta-Fusion
       (L2 LogisticRegression on 20 features ``[r1_mean, r1_peak, r2_mean, r2_peak, r1_ent,
       r2_ent, log_dur, kp_cov]``, strictly fitted on ``fold != f`` with session-disjoint checks).
  4. Deployment Social-Override Rule:
     - ``apply_social_priority_override`` suppresses individual events/frame outputs whenever
       an external social behavior event is active for that mouse.
"""
from __future__ import annotations

from collections import Counter
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torch import Tensor

from .features_v4 import FEATURE_DIM_V4
from .losses_v3 import masked_soft_dice_loss
from .models.v4_multimodal import masked_kl_4way_kd_loss, supcon_clip_loss
from .v5_splits_and_aug import (
    V4_META_COMPACT_DRIVE_ID,
    V4_ROI_TAR_DRIVE_ID,
    _V5_BINARY_MASK_FEAT_IDX,
    _infer_lighting,
    _to_numpy,
    apply_v5_tube_affine_jitter,
    assign_v5_isolated_splits,
    blend_route_probabilities,
    deduplicate_unified_records,
    fit_train_domain_photometric_stats,
    get_v5_fold_partitions,
    mirror_v5_features,
    sample_v5_photometric_params,
    sample_v5_vision_tube_spatial_aug,
    temporal_speed_warp_multimodal,
    verify_zero_leakage,
)

logger = logging.getLogger(__name__)

# =============================================================================
# 1. Pure-Individual 4-Way Constants & Schema
# =============================================================================

CLASSES_4WAY_V6: tuple[str, str, str, str] = ("grooming", "rear_climb", "static", "moving")
INDIVIDUAL_TARGET_CLASSES_V6: tuple[str, str, str] = ("grooming", "rear_climb", "static")
EPISODIC_CLASS_INDICES_V6: tuple[int, int] = (0, 1)  # grooming, rear_climb
STEADY_CLASS_INDICES_V6: tuple[int, int] = (2, 3)    # static, moving

CANONICAL_BEHAVIOR_BY_4WAY_V6: dict[int, str] = {
    0: "Grooming",
    1: "Rearing",
    2: "Static",
    3: "Moving",
}

PURE_INDIVIDUAL_BEHAVIOR_TO_4WAY_V6: dict[str, int] = {
    "Grooming": 0,
    "grooming": 0,
    "Rearing": 1,
    "rearing": 1,
    "Climbing": 1,
    "climbing": 1,
    "Rear/Climb": 1,
    "rear/climb": 1,
    "rear_climb": 1,
    "Static": 2,
    "static": 2,
    "Moving": 3,
    "moving": 3,
}

SOCIAL_BEHAVIORS_V6: frozenset[str] = frozenset(
    {
        "Approach",
        "Dispersal",
        "Snout-head_contact",
        "Snout-rear_contact",
        "Attack",
        "Chasing",
        "Group locomotion",
    }
)

EXCLUDED_GROUP_STATES_V6: frozenset[str] = frozenset(
    {
        "Huddling",
        "Social clustering",
        "Together",
        "Isolation",
    }
)

DEFAULT_V6_OVERRIDES_RELPATH = Path("reviews") / "v5_audit_206" / "v6_audit_overrides.json"


# =============================================================================
# 2. Human Audit Overrides, Pure-Individual Filtering & Hard-Case Tagging
# =============================================================================

def load_v6_audit_overrides(path: str | Path) -> dict[str, Any]:
    """Load `v6_audit_overrides.json` and validate expected lookup tables."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing V6 audit overrides file: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict JSON in {p}, got {type(data).__name__}")
    for key in ("by_sample_uid", "by_roi_key", "by_session_clip_id"):
        if key not in data or not isinstance(data[key], dict):
            raise ValueError(f"Missing or invalid lookup table '{key}' in {p}")
    return data


def _lookup_override_entry(rec: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any] | None:
    by_uid = overrides.get("by_sample_uid") or {}
    by_rk = overrides.get("by_roi_key") or {}
    by_sc = overrides.get("by_session_clip_id") or {}

    uid = str(rec.get("sample_uid") or "")
    if uid and uid in by_uid:
        return by_uid[uid]
    rk = str(rec.get("roi_key") or "")
    if rk and rk in by_rk:
        return by_rk[rk]
    sess = str(rec.get("session_id") or "")
    cid = str(rec.get("clip_id") or "")
    sc = f"{sess}::{cid}" if (sess and cid) else ""
    if sc and sc in by_sc:
        return by_sc[sc]
    return None


def apply_v6_audit_overrides(
    records: list[dict[str, Any]],
    overrides: dict[str, Any] | None,
    *,
    return_report: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply human audit overrides BEFORE filtering/splitting without mutating caller dicts.

    Rules:
      - Drops all ``quarantined=True`` entries (including ``discard`` with ``final_4way == -1``
        and ``other`` / ``other_unclassified`` clips).
      - Applies pure-individual relabels (``grooming=0``, ``rear_climb=1``, ``static=2``,
        ``moving=3``), updating ``label_4way`` & ``behavior`` while PRESERVING ``roi_key``
        unchanged so pre-built ``roi_v4/{roi_key}.mp4`` files remain 100% resolvable.
      - Keeps ``keep_original`` records intact with provenance annotation.
    """
    if overrides is None:
        copied = [{**r, "tags": dict(r.get("tags") or {})} for r in records]
        rep = {
            "overrides_supplied": False,
            "input_records": len(records),
            "matched_records": 0,
            "kept_original": 0,
            "relabels_applied": 0,
            "relabels_in_table_incl_other_dropped": 0,
            "dropped_discard": 0,
            "dropped_other_unclassified": 0,
            "dropped_quarantined_total": 0,
            "output_records": len(copied),
        }
        return (copied, rep) if return_report else copied

    out: list[dict[str, Any]] = []
    matched = 0
    kept_original = 0
    relabels_applied = 0
    dropped_discard = 0
    dropped_other_unclassified = 0
    dropped_quarantined_other = 0
    relabel_transitions: Counter[str] = Counter()
    matched_override_uids: set[str] = set()

    for r in records:
        rec = dict(r)
        rec["tags"] = dict(r.get("tags") or {})
        entry = _lookup_override_entry(rec, overrides)
        if entry is None:
            out.append(rec)
            continue

        matched += 1
        if entry.get("sample_uid"):
            matched_override_uids.add(str(entry["sample_uid"]))

        final_label = str(entry.get("final_label") or "").strip().lower()
        final_4way = int(entry.get("final_4way", -1))
        is_quarantined = bool(entry.get("quarantined", False))
        is_changed = bool(entry.get("changed", False))

        # Quarantine drop: discard (-1), other_unclassified ("other"/"other_unclassified"), or explicit quarantined flag
        if is_quarantined or final_label in ("discard", "other", "other_unclassified") or final_4way < 0:
            if final_label == "discard" or final_4way < 0:
                dropped_discard += 1
            elif final_label in ("other", "other_unclassified"):
                dropped_other_unclassified += 1
            else:
                dropped_quarantined_other += 1
            continue

        # Map valid pure-individual label
        if final_label in PURE_INDIVIDUAL_BEHAVIOR_TO_4WAY_V6:
            new_lbl = int(PURE_INDIVIDUAL_BEHAVIOR_TO_4WAY_V6[final_label])
        elif final_4way in CANONICAL_BEHAVIOR_BY_4WAY_V6:
            new_lbl = int(final_4way)
        else:
            raise ValueError(
                f"Unexpected non-quarantined override label for {rec.get('sample_uid')}: "
                f"final_label={final_label!r}, final_4way={final_4way!r}"
            )

        orig_beh = str(rec.get("behavior") or "")
        orig_lbl = int(rec["label_4way"])
        new_beh = CANONICAL_BEHAVIOR_BY_4WAY_V6[new_lbl]
        did_relabel = bool(is_changed or new_lbl != orig_lbl)

        rec["orig_behavior"] = orig_beh
        rec["orig_label_4way"] = orig_lbl
        rec["label_4way"] = new_lbl
        rec["behavior"] = new_beh
        rec["static_known"] = True
        rec["v6_audit_override"] = {
            "applied": True,
            "action": str(entry.get("action") or ""),
            "orig_behavior": orig_beh,
            "orig_label_4way": orig_lbl,
            "new_behavior": new_beh,
            "new_label_4way": new_lbl,
            "changed": did_relabel,
            "audit_idx": int(entry.get("idx", -1)),
        }
        if did_relabel:
            relabels_applied += 1
            relabel_transitions[f"{orig_beh}->{new_beh}"] += 1
        else:
            kept_original += 1
        out.append(rec)

    total_quarantined = dropped_discard + dropped_other_unclassified + dropped_quarantined_other
    rep = {
        "overrides_supplied": True,
        "overrides_total_entries": len(overrides.get("by_sample_uid") or {}),
        "input_records": len(records),
        "matched_records": matched,
        "unmatched_override_entries": max(0, len(overrides.get("by_sample_uid") or {}) - len(matched_override_uids)),
        "kept_original": kept_original,
        "relabels_applied": relabels_applied,
        "relabels_in_table_incl_other_dropped": relabels_applied + dropped_other_unclassified,
        "relabel_transitions": dict(sorted(relabel_transitions.items())),
        "dropped_discard": dropped_discard,
        "dropped_other_unclassified": dropped_other_unclassified,
        "dropped_quarantined_other": dropped_quarantined_other,
        "dropped_quarantined_total": total_quarantined,
        "output_records": len(out),
    }
    return (out, rep) if return_report else out


def filter_pure_individual_records(
    records: list[dict[str, Any]],
    *,
    return_report: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep STRICTLY the 4 mutually exclusive pure-individual classes (ZERO social negatives)."""
    kept: list[dict[str, Any]] = []
    dropped_social: Counter[str] = Counter()
    dropped_other: Counter[str] = Counter()

    for r in records:
        beh = str(r.get("behavior") or "").strip()
        if beh in SOCIAL_BEHAVIORS_V6:
            dropped_social[beh] += 1
            continue
        if beh in EXCLUDED_GROUP_STATES_V6 or beh not in PURE_INDIVIDUAL_BEHAVIOR_TO_4WAY_V6:
            dropped_other[beh or "<empty>"] += 1
            continue
        lbl = int(PURE_INDIVIDUAL_BEHAVIOR_TO_4WAY_V6[beh])
        rec = dict(r)
        rec["tags"] = dict(r.get("tags") or {})
        rec["label_4way"] = lbl
        rec["behavior"] = CANONICAL_BEHAVIOR_BY_4WAY_V6[lbl]
        rec["static_known"] = True
        kept.append(rec)

    # Hard invariant: ZERO social records in V6!
    for r in kept:
        assert r["behavior"] not in SOCIAL_BEHAVIORS_V6, f"Social record leaked into V6: {r['behavior']}"
        assert int(r["label_4way"]) in (0, 1, 2, 3), f"Invalid V6 label_4way: {r['label_4way']}"

    by_class = {
        CLASSES_4WAY_V6[c]: sum(1 for r in kept if int(r["label_4way"]) == c)
        for c in range(4)
    }
    rep = {
        "input_records": len(records),
        "output_records": len(kept),
        "dropped_social_total": int(sum(dropped_social.values())),
        "dropped_social_by_behavior": dict(sorted(dropped_social.items())),
        "dropped_non_individual_other_total": int(sum(dropped_other.values())),
        "dropped_non_individual_other": dict(sorted(dropped_other.items())),
        "pure_individual_by_class": by_class,
        "social_records_remaining": 0,
    }
    return (kept, rep) if return_report else kept


def _infer_clip_is_cage_edge(rec: dict[str, Any]) -> bool:
    tags = rec.get("tags") or {}
    if "is_cage_edge" in tags:
        return bool(tags["is_cage_edge"])
    # Per-clip fallback strictly from features_v4[:, 117] (radial_dist_norm)
    f4 = _to_numpy(rec.get("features_v4"))
    if f4 is not None and f4.ndim == 2 and f4.shape[0] >= 1 and f4.shape[1] >= FEATURE_DIM_V4:
        f4_f = f4.astype(np.float32, copy=False)
        bd = _to_numpy(rec.get("box_detected"))
        valid = np.asarray(bd[: f4_f.shape[0]], dtype=bool) if (bd is not None and len(bd) >= f4_f.shape[0]) else np.ones((f4_f.shape[0],), dtype=bool)
        if valid.any():
            return bool(float(np.median(f4_f[valid, 117])) > 0.72)
    return bool(tags.get("is_cage_edge_rearing") or tags.get("is_wall_hug_non_rearing"))


def _infer_clip_is_head_turn(rec: dict[str, Any]) -> bool:
    """Recompute per-clip head-turn kinematic signal (for Static head-turn hard-case tagging).

    Uses exact V4 feature thresholds:
      p80(|head_turn_angle_deg| > 40 deg) OR p80(head_turn_bending_idx > 0.14)
    on frames with valid head-body keypoints (``features_v4[:, 67] > 0.5``).
    Falls back to pre-existing ``tags['is_static_head_turn']`` only if kinematic head-body
    channels are unavailable AND the clip was originally Static.
    """
    f4 = _to_numpy(rec.get("features_v4"))
    if f4 is not None and f4.ndim == 2 and f4.shape[0] >= 3 and f4.shape[1] >= FEATURE_DIM_V4:
        f4_f = f4.astype(np.float32, copy=False)
        t_len = f4_f.shape[0]
        valid = f4_f[:, 67] > 0.5  # hb_ok mask
        bd = _to_numpy(rec.get("box_detected"))
        if bd is not None and len(bd) >= t_len:
            valid = valid & np.asarray(bd[:t_len], dtype=bool)
        if int(valid.sum()) >= 3:
            ang_deg = f4_f[valid, 125] * 180.0
            bend = f4_f[valid, 126]
            p80_ang = float(np.percentile(ang_deg, 80.0))
            p80_bend = float(np.percentile(bend, 80.0))
            return bool((p80_ang > 40.0) or (p80_bend > 0.14))

    tags = rec.get("tags") or {}
    orig_lbl = int(rec.get("orig_label_4way", rec["label_4way"]))
    if orig_lbl == 2:
        return bool(tags.get("is_static_head_turn", False))
    return False


def compute_clip_kp_coverage(rec: dict[str, Any]) -> float:
    """Compute per-clip fraction of detected frames with valid keypoints in [0, 1]."""
    if rec.get("kp_coverage") is not None:
        return float(np.clip(float(rec["kp_coverage"]), 0.0, 1.0))
    bd = _to_numpy(rec.get("box_detected"))
    obs = _to_numpy(rec.get("observation_mask"))
    km = _to_numpy(rec.get("kp_mask"))
    if obs is not None:
        kp_ok = np.asarray(obs, dtype=bool)
    elif km is not None:
        km_a = np.asarray(km, dtype=bool)
        kp_ok = km_a.any(axis=-1) if km_a.ndim >= 2 else km_a
    else:
        return 1.0
    if bd is not None:
        bd_a = np.asarray(bd, dtype=bool)
        t = min(len(bd_a), len(kp_ok))
        denom = int(bd_a[:t].sum())
        if denom <= 0:
            return 0.0
        return float(np.clip((bd_a[:t] & kp_ok[:t]).sum() / float(denom), 0.0, 1.0))
    if len(kp_ok) == 0:
        return 0.0
    return float(np.clip(kp_ok.mean(), 0.0, 1.0))


def recompute_v6_hard_case_tags(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recompute ALL per-clip hard-case tags strictly using updated V6 ``label_4way``.

    Zero cross-clip quantiles/statistics. Updates:
      - ``is_cage_edge``
      - ``is_cage_edge_rearing``
      - ``is_wall_hug_non_rearing``
      - ``is_static_head_turn``
      - ``is_dark_cage_edge_rearing``
      - ``is_bright_cage_edge_rearing``
      - ``is_hard_case``
      - clears stale ``is_slow_other`` (False in Pure-Individual V6).
    Also ensures ``kp_coverage`` is cached on every record.
    """
    for r in records:
        lbl = int(r["label_4way"])
        lighting = str(r.get("lighting") or _infer_lighting(r.get("source_video", ""))).lower()
        r["lighting"] = lighting

        is_edge = _infer_clip_is_cage_edge(r)
        is_cer = bool(lbl == 1 and is_edge)
        is_whnr = bool(lbl in (0, 2, 3) and is_edge)
        is_sht = bool(lbl == 2 and _infer_clip_is_head_turn(r))
        is_dark_cer = bool(is_cer and lighting == "dark")
        is_bright_cer = bool(is_cer and lighting != "dark")
        is_hard = bool(is_cer or is_sht or (lbl == 2 and is_edge))

        tags = dict(r.get("tags") or {})
        tags["is_cage_edge"] = is_edge
        tags["is_cage_edge_rearing"] = is_cer
        tags["is_wall_hug_non_rearing"] = is_whnr
        tags["is_static_head_turn"] = is_sht
        tags["is_dark_cage_edge_rearing"] = is_dark_cer
        tags["is_bright_cage_edge_rearing"] = is_bright_cer
        tags["is_slow_other"] = False
        tags["is_hard_case"] = is_hard
        r["tags"] = tags
        r["kp_coverage"] = round(compute_clip_kp_coverage(r), 4)
    return records


def verify_v6_zero_leakage(
    records: list[dict[str, Any]],
    fold_key: str = "v6_fold",
    *,
    train_recs: list[dict[str, Any]] | None = None,
    eval_recs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Hard-assert V6 pure-individual purity (0 social records) AND strict session-disjoint zero leakage."""
    for r in records:
        beh = str(r.get("behavior") or "")
        assert beh not in SOCIAL_BEHAVIORS_V6, f"V6 purity violation: social behavior {beh!r} found!"
        assert beh not in EXCLUDED_GROUP_STATES_V6, f"V6 purity violation: group state {beh!r} found!"
        assert int(r["label_4way"]) in (0, 1, 2, 3), f"Invalid V6 label_4way={r['label_4way']}"
        assert bool(r.get("static_known", True)), f"V6 pure-individual record must have static_known=True: {r.get('sample_uid')}"

    rep = verify_zero_leakage(records, fold_key=fold_key, train_recs=train_recs, eval_recs=eval_recs)
    rep["social_records"] = 0
    rep["classes_4way"] = list(CLASSES_4WAY_V6)
    return rep


def assign_v6_isolated_splits(
    records: list[dict[str, Any]],
    n_folds: int = 3,
    seed: int = 42,
    fold_key: str = "v6_fold",
) -> list[dict[str, Any]]:
    """Assign deterministic stratified session-disjoint 3-fold splits + inner ES val for V6.

    Mirrors ``v6_fold`` onto ``v5_fold`` and ``v6_is_inner_es_for`` onto ``v5_is_inner_es_for``
    so Route 1, Route 2, and Fusion share identical zero-leakage partitions.
    """
    records = assign_v5_isolated_splits(records, n_folds=n_folds, seed=seed, fold_key=fold_key)
    for r in records:
        r["v5_fold"] = int(r[fold_key])
        r["v6_fold"] = int(r[fold_key])
        r["v6_is_inner_es_for"] = list(r.get("v5_is_inner_es_for") or ())
    verify_v6_zero_leakage(records, fold_key=fold_key)
    return records


def get_v6_fold_partitions(
    records: list[dict[str, Any]],
    fold: int,
    *,
    fold_key: str = "v6_fold",
    use_inner_es_val: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Return strictly isolated ``{'train', 'es_val', 'test'}`` partitions for V6 outer fold ``fold``."""
    parts = get_v5_fold_partitions(records, fold, fold_key=fold_key, use_inner_es_val=use_inner_es_val)
    verify_v6_zero_leakage(parts["train"] + parts["test"], fold_key=fold_key, train_recs=parts["train"], eval_recs=parts["test"])
    if parts["es_val"]:
        verify_v6_zero_leakage(parts["train"] + parts["es_val"], fold_key=fold_key, train_recs=parts["train"], eval_recs=parts["es_val"])
        verify_v6_zero_leakage(parts["es_val"] + parts["test"], fold_key=fold_key, train_recs=parts["es_val"], eval_recs=parts["test"])
    return parts


def prepare_v6_pure_individual_corpus(
    raw_records: list[dict[str, Any]],
    *,
    overrides: dict[str, Any] | None = None,
    overrides_path: str | Path | None = None,
    n_folds: int = 3,
    seed: int = 42,
    fold_key: str = "v6_fold",
    require_features_v4: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Shared deterministic V6 corpus preparation pipeline used identically by Setup, Route 1, and Route 2.

    Order of operations (guaranteed zero-leakage & 100% ROI-key preservation):
      1. Deduplicate TOTAL + HEUR2 (``deduplicate_unified_records``)
      2. Apply human audit overrides (``apply_v6_audit_overrides``)
      3. Exclude ALL 7 social classes & group states (``filter_pure_individual_records``)
      4. Recompute per-clip hard-case tags using updated ``label_4way`` (``recompute_v6_hard_case_tags``)
      5. Assign deterministic 3-fold session-disjoint splits + inner ES val (``assign_v6_isolated_splits``)
      6. Hard-assert purity + zero leakage (``verify_v6_zero_leakage``)
    """
    if overrides is None and overrides_path is not None:
        overrides = load_v6_audit_overrides(overrides_path)

    deduped, dedup_rep = deduplicate_unified_records(
        raw_records,
        require_features_v4=require_features_v4,
        drop_label_conflicts=True,
        return_report=True,
    )
    overridden, override_rep = apply_v6_audit_overrides(deduped, overrides, return_report=True)
    pure_recs, filter_rep = filter_pure_individual_records(overridden, return_report=True)
    pure_recs = recompute_v6_hard_case_tags(pure_recs)
    pure_recs = assign_v6_isolated_splits(pure_recs, n_folds=n_folds, seed=seed, fold_key=fold_key)
    leak_rep = verify_v6_zero_leakage(pure_recs, fold_key=fold_key)

    hard_tag_counts = {
        "cage_edge_rearing": sum(1 for r in pure_recs if r["tags"].get("is_cage_edge_rearing")),
        "dark_cage_edge_rearing": sum(1 for r in pure_recs if r["tags"].get("is_dark_cage_edge_rearing")),
        "bright_cage_edge_rearing": sum(1 for r in pure_recs if r["tags"].get("is_bright_cage_edge_rearing")),
        "wall_hug_non_rearing": sum(1 for r in pure_recs if r["tags"].get("is_wall_hug_non_rearing")),
        "static_head_turn": sum(1 for r in pure_recs if r["tags"].get("is_static_head_turn")),
        "hard_case_total": sum(1 for r in pure_recs if r["tags"].get("is_hard_case")),
    }
    report = {
        "schema": "v6_pure_individual_corpus_v1",
        "classes_4way": list(CLASSES_4WAY_V6),
        "n_pure_individual_records": len(pure_recs),
        "n_unique_sessions": len({r["session_id"] for r in pure_recs}),
        "dedup_report": dedup_rep,
        "override_report": override_rep,
        "filter_report": filter_rep,
        "hard_tag_counts": hard_tag_counts,
        "zero_leakage_report": leak_rep,
    }
    return pure_recs, report


# =============================================================================
# 3. In-Fold-Only V6 Hard-Case Sample Weighting
# =============================================================================

def compute_v6_hard_case_weights(
    train_recs: list[dict[str, Any]],
    *,
    class_power: float = 0.5,
    max_loss_weight: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute targeted oversampling probabilities & per-sample loss weights strictly on ``train_recs``."""
    n = len(train_recs)
    if n == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float32)

    cls_counts = [max(1, sum(1 for r in train_recs if int(r["label_4way"]) == c)) for c in range(4)]
    inv_cls = [1.0 / (float(c) ** float(class_power)) for c in cls_counts]

    ds_counts = Counter(str(r.get("dataset", "TOTAL")) for r in train_recs)
    ds_inv = {k: 1.0 / (max(v, 1) ** 0.25) for k, v in ds_counts.items()}

    samp_w = np.zeros((n,), dtype=np.float64)
    loss_w = np.ones((n,), dtype=np.float32)

    for i, r in enumerate(train_recs):
        lbl = int(r["label_4way"])
        ds = str(r.get("dataset", "TOTAL"))
        tags = r.get("tags") or {}

        sw = inv_cls[lbl] * ds_inv.get(ds, 1.0)
        lw = 1.0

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

        samp_w[i] = max(sw, 1e-8)
        loss_w[i] = float(np.clip(lw, 0.5, float(max_loss_weight)))

    sample_probs = samp_w / samp_w.sum()
    return sample_probs, loss_w


# =============================================================================
# 4. Context-Aware MIL + Edge-Relaxed Loss & Dual-Scale Augmentation
# =============================================================================

def compute_v6_edge_relaxed_frame_weights(
    logits: Tensor,
    labels_4way: Tensor,
    frame_mask: Tensor,
    *,
    epoch: int = 1,
    warmup_epochs: int = 4,
    edge_min_len: int = 24,
    edge_margin_frac: float = 0.20,
    edge_floor: float = 0.25,
    mil_topk_frac: float = 0.40,
    mil_topk_min: int = 4,
    context_relax_strength: float = 0.70,
) -> Tensor:
    """Compute per-frame supervision weights ``[B, T]`` (detached) for Context-Rich vs Pure-Segment clips.

    Rules:
      - Steady-state classes (``static=2``, ``moving=3``) OR short clips (valid length ``< edge_min_len``):
        uniform ``1.0`` across all valid frames.
      - Episodic classes (``grooming=0``, ``rear_climb=1``) with valid length ``>= edge_min_len``:
        * Center ``[edge_margin_frac .. 1 - edge_margin_frac]`` (default ``[20%..80%]``): base prior ``1.0``.
        * Outer margins smoothly cosine-decayed down to ``edge_floor`` (default ``0.25``).
        * After ``warmup_epochs`` (``epoch > warmup_epochs``): self-guided relaxation using detached
          probabilities relaxes non-core frames with high ``static + moving`` context probability,
          while keeping the top ``k_core = max(mil_topk_min, int(mil_topk_frac * L))`` target-core
          frames strongly weighted (``>= max(w_pos, 0.85)``).
        * Per-clip normalized so valid frames have mean weight ``1.0`` (balanced gradient scale).
    """
    bsz, t_len, _ = logits.shape
    device = logits.device
    weights = torch.zeros((bsz, t_len), device=device, dtype=torch.float32)
    mask_b = frame_mask.bool()
    use_self_guided = int(epoch) > int(warmup_epochs)

    with torch.no_grad():
        probs_det = F.softmax(logits.detach().float(), dim=-1) if use_self_guided else None

        for b in range(bsz):
            v_idx = torch.nonzero(mask_b[b], as_tuple=False).squeeze(-1)
            l_val = int(v_idx.numel())
            if l_val == 0:
                continue
            y_b = int(labels_4way[b].item())
            if y_b not in EPISODIC_CLASS_INDICES_V6 or l_val < int(edge_min_len):
                weights[b, v_idx] = 1.0
                continue

            # Relative position u in [0, 1] along valid frames
            u = torch.linspace(0.0, 1.0, l_val, device=device, dtype=torch.float32)
            m_frac = max(float(edge_margin_frac), 1e-4)
            floor_v = float(np.clip(edge_floor, 0.05, 1.0))

            w_pos = torch.ones((l_val,), device=device, dtype=torch.float32)
            left = u < m_frac
            if bool(left.any().item()):
                t_l = (u[left] / m_frac).clamp(0.0, 1.0)
                w_pos[left] = floor_v + (1.0 - floor_v) * 0.5 * (1.0 - torch.cos(math.pi * t_l))
            right = u > (1.0 - m_frac)
            if bool(right.any().item()):
                t_r = ((1.0 - u[right]) / m_frac).clamp(0.0, 1.0)
                w_pos[right] = floor_v + (1.0 - floor_v) * 0.5 * (1.0 - torch.cos(math.pi * t_r))

            if use_self_guided and probs_det is not None:
                p_v = probs_det[b, v_idx]  # [L, 4]
                p_ctx = (p_v[:, 2] + p_v[:, 3]).clamp(0.0, 1.0)
                p_tgt = p_v[:, y_b]

                k_core = min(l_val, max(int(mil_topk_min), int(round(float(mil_topk_frac) * l_val))))
                core_score = p_tgt + 0.25 * w_pos
                _, core_idx = torch.topk(core_score, k=k_core, largest=True, sorted=False)
                is_core = torch.zeros((l_val,), device=device, dtype=torch.bool)
                is_core[core_idx] = True

                relax = (1.0 - float(context_relax_strength) * p_ctx).clamp(0.15, 1.0)
                w_eff = torch.where(is_core, torch.maximum(w_pos, torch.full_like(w_pos, 0.85)), w_pos * relax)
            else:
                w_eff = w_pos

            # Normalize valid frame weights per clip to mean 1.0 so episodic clips keep balanced loss scale
            w_eff = w_eff / w_eff.mean().clamp_min(1e-6)
            weights[b, v_idx] = w_eff

    return weights


def compute_v6_mil_clip_logits(
    logits: Tensor,
    frame_mask: Tensor,
    *,
    mil_topk_frac: float = 0.40,
    mil_topk_min: int = 4,
    mil_tau: float = 1.0,
    steady_topk_frac: float = 0.60,
) -> Tensor:
    """Class-aware differentiable MIL pooling ``[B, T, 4] -> [B, 4]`` (label-agnostic!).

    - Episodic channels ``0 (grooming), 1 (rear_climb)``:
      Smooth Soft Top-K / LogSumExp pooling over top ``k = max(mil_topk_min, int(mil_topk_frac * L))``
      frames: ``(logsumexp(z_top / tau) - log(k)) * tau``.
    - Steady-state channels ``2 (static), 3 (moving)``:
      Sustained pooling: ``0.5 * mean(z) + 0.5 * mean(topk(z, k=max(1, int(0.60 * L))))``.
    """
    bsz, _, num_cls = logits.shape
    if num_cls != 4:
        raise ValueError(f"Expected 4 classes in V6 MIL pooling, got {num_cls}")
    logits_f = logits.float()
    mask_b = frame_mask.bool()
    tau = max(float(mil_tau), 0.1)

    clip_logits_list: list[Tensor] = []
    for b in range(bsz):
        v_idx = torch.nonzero(mask_b[b], as_tuple=False).squeeze(-1)
        l_val = int(v_idx.numel())
        if l_val == 0:
            clip_logits_list.append(logits_f[b].mean(dim=0))
            continue
        z_v = logits_f[b, v_idx]  # [L, 4]
        k_ep = min(l_val, max(int(mil_topk_min), int(round(float(mil_topk_frac) * l_val))))
        k_st = min(l_val, max(1, int(round(float(steady_topk_frac) * l_val))))

        # Episodic channels 0, 1: Soft Top-K LogSumExp
        ep_top = torch.topk(z_v[:, :2], k=k_ep, dim=0, largest=True).values  # [k_ep, 2]
        ep_pool = (torch.logsumexp(ep_top / tau, dim=0) - math.log(float(k_ep))) * tau  # [2]

        # Steady-state channels 2, 3: Sustained mean + p60 top-k mean
        st_mean = z_v[:, 2:].mean(dim=0)  # [2]
        st_top = torch.topk(z_v[:, 2:], k=k_st, dim=0, largest=True).values.mean(dim=0)  # [2]
        st_pool = 0.5 * st_mean + 0.5 * st_top  # [2]

        clip_logits_list.append(torch.cat([ep_pool, st_pool], dim=0))

    return torch.stack(clip_logits_list, dim=0)


def v6_context_mil_loss(
    logits: Tensor,
    embed: Tensor,
    labels_4way: Tensor,
    frame_mask: Tensor,
    sample_weight: Tensor,
    *,
    class_weights: Tensor | None = None,
    epoch: int = 1,
    warmup_epochs: int = 4,
    teacher_probs: Tensor | None = None,
    kd_weight: float = 0.0,
    kd_temp: float = 2.0,
    supcon_weight: float = 0.10,
    tmse_weight: float = 0.08,
    edge_min_len: int = 24,
    edge_margin_frac: float = 0.20,
    edge_floor: float = 0.25,
    mil_topk_frac: float = 0.40,
    mil_topk_min: int = 4,
    mil_tau: float = 1.0,
    context_relax_strength: float = 0.70,
    return_components: bool = False,
) -> Tensor | tuple[Tensor, dict[str, float]]:
    """V6 Context-Aware MIL + Edge-Relaxed Joint Loss for Pure-Individual 4-way models.

    Always computes numerically sensitive LogSumExp / CE / SupCon terms in FP32 so it is
    100% safe under A100 BF16 and T4 FP16 autocast.
    """
    logits_f = logits.float()
    embed_f = embed.float()
    mask_b = frame_mask.bool()
    sw_f = sample_weight.float()
    cw_f = class_weights.float() if class_weights is not None else None
    bsz, t_len, _ = logits_f.shape

    # (a) Edge-Relaxed + Self-Guided per-frame CE
    w_frame = compute_v6_edge_relaxed_frame_weights(
        logits_f,
        labels_4way,
        mask_b,
        epoch=epoch,
        warmup_epochs=warmup_epochs,
        edge_min_len=edge_min_len,
        edge_margin_frac=edge_margin_frac,
        edge_floor=edge_floor,
        mil_topk_frac=mil_topk_frac,
        mil_topk_min=mil_topk_min,
        context_relax_strength=context_relax_strength,
    )
    if bool(mask_b.any().item()):
        y_ft = labels_4way[:, None].expand(bsz, t_len)[mask_b]
        z_ft = logits_f[mask_b]
        w_ft = (w_frame * sw_f[:, None])[mask_b]
        ce_vec = F.cross_entropy(z_ft, y_ft, weight=cw_f, label_smoothing=0.03, reduction="none")
        loss_frame_ce = (ce_vec * w_ft).sum() / w_ft.sum().clamp_min(1e-6)
    else:
        loss_frame_ce = logits_f.sum() * 0.0

    # (b) Class-Aware MIL Clip-Level CE via Soft Top-K / LogSumExp pooling
    clip_logits = compute_v6_mil_clip_logits(
        logits_f,
        mask_b,
        mil_topk_frac=mil_topk_frac,
        mil_topk_min=mil_topk_min,
        mil_tau=mil_tau,
    )
    clip_ce_vec = F.cross_entropy(clip_logits, labels_4way, weight=cw_f, label_smoothing=0.03, reduction="none")
    loss_mil_clip = (clip_ce_vec * sw_f).sum() / sw_f.sum().clamp_min(1e-6)

    # (c) Edge-weighted Soft-Dice on 3 target classes (G/R/S)
    t3 = F.one_hot(labels_4way.clamp(0, 3), num_classes=4)[..., :3].to(logits_f.dtype)
    t3 = t3[:, None, :].expand(bsz, t_len, 3)
    m3 = mask_b[:, :, None].expand(bsz, t_len, 3)
    sw3 = (w_frame * sw_f[:, None])[:, :, None].expand(bsz, t_len, 3)
    loss_dice = masked_soft_dice_loss(logits_f[..., :3], t3, m3, sample_weight=sw3)

    # (d) Temporal smoothness (Truncated MSE over adjacent observed frame log-probs)
    if t_len >= 2:
        pair_m = mask_b[:, 1:] & mask_b[:, :-1]
        if bool(pair_m.any().item()):
            lp = F.log_softmax(logits_f, dim=-1)
            diff = (lp[:, 1:, :] - lp[:, :-1, :]).abs().clamp(max=4.0)
            loss_tmse = (diff * diff)[pair_m.unsqueeze(-1).expand_as(diff)].mean()
        else:
            loss_tmse = logits_f.sum() * 0.0
    else:
        loss_tmse = logits_f.sum() * 0.0

    # (e) MIL-attention-weighted Clip SupCon (focuses episodic embeddings on core behavior frames!)
    w_emb = (w_frame * mask_b.float()).unsqueeze(-1)
    denom = w_emb.sum(dim=1).clamp_min(1e-6)
    clip_emb = (embed_f * w_emb).sum(dim=1) / denom
    if bsz >= 2:
        loss_sc = supcon_clip_loss(clip_emb, labels_4way, temperature=0.18)
    else:
        loss_sc = logits_f.sum() * 0.0

    total = (
        0.40 * loss_frame_ce
        + 0.35 * loss_mil_clip
        + 0.12 * loss_dice
        + float(tmse_weight) * loss_tmse
        + float(supcon_weight) * loss_sc
    )

    loss_kd_val = 0.0
    if teacher_probs is not None and float(kd_weight) > 0.0:
        loss_kd = masked_kl_4way_kd_loss(logits_f, teacher_probs.float(), mask_b, temperature=kd_temp)
        loss_kd_val = float(loss_kd.detach().item())
        total = (1.0 - float(kd_weight)) * total + float(kd_weight) * loss_kd

    if return_components:
        return total, {
            "total": float(total.detach().item()),
            "frame_ce": float(loss_frame_ce.detach().item()),
            "mil_clip_ce": float(loss_mil_clip.detach().item()),
            "dice": float(loss_dice.detach().item()),
            "tmse": float(loss_tmse.detach().item()),
            "supcon": float(loss_sc.detach().item()),
            "kd": loss_kd_val,
        }
    return total


def apply_consistent_v6_multimodal_aug(
    features: Tensor,
    vis_emb_normal: Tensor,
    vis_emb_mirror: Tensor,
    mask: Tensor,
    rng: np.random.Generator,
    *,
    vis_emb_dark_synth: Tensor | None = None,
    vis_emb_dark_synth_mirror: Tensor | None = None,
    mirror_prob: float = 0.5,
    speed_prob: float = 0.5,
    speed_range: tuple[float, float] = (0.80, 1.25),
    dark_synth_prob: float = 0.35,
    full_context_prob: float = 0.55,
    center_core_prob: float = 0.35,
    core_frac_range: tuple[float, float] = (0.45, 0.75),
    min_crop_len: int = 12,
    noise_std: float = 0.01,
    max_t: int = 256,
) -> dict[str, Any]:
    """V6 Stage-2 Dual-Scale Context/Core + Consistent Multimodal Augmentation (in-train-fold ONLY).

    Combines:
      - Exact mirror + ``dark_synth`` visual/kinematic consistency (never mismatches flipped/unflipped)
      - Physically consistent joint temporal speed warp
      - Dual-Scale Context/Core Crop augmentation:
          * ``p=0.55``: Full context clip (preserves walk-in -> behavior -> walk-out context)
          * ``p=0.35``: Tight center-core window (``45%–75%`` of clip, simulating pure-segment crops!)
          * ``p=0.10``: Offset-core window (``60%–85%`` of clip, teaching off-center localization!)
      - Masked Gaussian jitter on continuous kinematic features only (never corrupts binary masks).
    """
    t_len = min(int(features.shape[0]), int(vis_emb_normal.shape[0]), int(mask.shape[0]))
    f = features[:t_len].float().clone()
    m = mask[:t_len].bool().clone()

    mirrored = bool(float(rng.random()) < float(mirror_prob))
    used_dark_synth = False
    if vis_emb_dark_synth is not None and float(rng.random()) < float(dark_synth_prob):
        used_dark_synth = True
        if mirrored and vis_emb_dark_synth_mirror is not None:
            v = vis_emb_dark_synth_mirror[:t_len].float().clone()
        elif mirrored:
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

    # Dual-Scale Context / Core Crop (consistent across features, vis_emb, and mask)
    cur_t = int(f.shape[0])
    crop_mode = "full_context"
    u_crop = float(rng.random())
    if cur_t >= max(int(min_crop_len) + 6, 20):
        if u_crop < float(full_context_prob):
            crop_mode = "full_context"
        elif u_crop < float(full_context_prob) + float(center_core_prob):
            crop_mode = "center_core"
            frac = float(rng.uniform(float(core_frac_range[0]), float(core_frac_range[1])))
            crop_len = max(int(min_crop_len), min(cur_t, int(round(cur_t * frac))))
            # Center around 45%..55% of clip
            center_f = float(rng.uniform(0.45, 0.55)) * cur_t
            st = int(np.clip(round(center_f - 0.5 * crop_len), 0, max(0, cur_t - crop_len)))
            en = st + crop_len
            if bool(m[st:en].any().item()):
                f, v, m = f[st:en], v[st:en], m[st:en]
        else:
            crop_mode = "offset_core"
            frac = float(rng.uniform(0.60, 0.85))
            crop_len = max(int(min_crop_len), min(cur_t, int(round(cur_t * frac))))
            st = int(rng.integers(0, max(1, cur_t - crop_len + 1)))
            en = st + crop_len
            if bool(m[st:en].any().item()):
                f, v, m = f[st:en], v[st:en], m[st:en]

    # Cap max sequence length cleanly while keeping center preference
    cur_t = int(f.shape[0])
    if max_t > 0 and cur_t > int(max_t):
        st = int(rng.integers(0, cur_t - int(max_t) + 1))
        en = st + int(max_t)
        f, v, m = f[st:en], v[st:en], m[st:en]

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
        "crop_mode": crop_mode,
    }


# =============================================================================
# 5. Route 2 Dual-Mode Tube Sampling & Multi-Window Sliding Evaluation
# =============================================================================

def sample_v6_vision_tube_indices(
    t_roi: int,
    num_frames: int,
    base_stride: int,
    rng: np.random.Generator,
    *,
    speed_factor: float = 1.0,
    full_span_prob: float = 0.50,
) -> tuple[np.ndarray, str]:
    """Dual-mode Route 2 training tube sampling fixing V5's 2.13s single-crop truncation bug.

    - ``full_span`` (``p = 0.50``): Adaptive full-clip span evenly covering start -> end in
      ``num_frames`` frames (with mild <= 5% endpoint jitter), so long context-rich clips are
      seen end-to-end without truncating off-center rearing/grooming cores.
    - ``local_core`` (``p = 0.50``): Tight local window centered in ``[15%..85%]`` of clip
      with temporal speed jitter ``speed_factor``, simulating pure-segment crops & high-detail motion.
    """
    t_roi = max(1, int(t_roi))
    nf = max(1, int(num_frames))
    if t_roi <= 1:
        return np.zeros((nf,), dtype=np.int64), "full_span"

    if float(rng.random()) < float(full_span_prob):
        # Adaptive full-clip span covering [~0 .. ~t_roi-1]
        jitter = max(0, int(round(0.05 * (t_roi - 1))))
        st = int(rng.integers(0, jitter + 1)) if jitter > 0 else 0
        en = int((t_roi - 1) - (int(rng.integers(0, jitter + 1)) if jitter > 0 else 0))
        if en <= st:
            st, en = 0, t_roi - 1
        pos = np.round(np.linspace(float(st), float(en), nf)).astype(np.int64)
        return np.clip(pos, 0, t_roi - 1), "full_span"

    # Tight local window centered in [15%..85%]
    eff_step = max(0.5, float(base_stride) * float(speed_factor))
    eff_span = max(1, int(round((nf - 1) * eff_step))) + 1
    if t_roi <= eff_span:
        # Clip is shorter than or equal to local window: span full clip smoothly
        pos = np.round(np.linspace(0.0, float(t_roi - 1), nf)).astype(np.int64)
        return np.clip(pos, 0, t_roi - 1), "local_core"

    center = float(rng.uniform(0.15, 0.85)) * float(t_roi - 1)
    st_f = float(np.clip(center - 0.5 * (eff_span - 1), 0.0, float(t_roi - eff_span)))
    pos = np.round(st_f + np.arange(nf, dtype=np.float64) * eff_step).astype(np.int64)
    return np.clip(pos, 0, t_roi - 1), "local_core"


def build_v6_eval_windows(
    t_roi: int,
    *,
    num_frames: int = 32,
    base_stride: int = 1,
    max_local_windows: int = 3,
) -> list[tuple[np.ndarray, str]]:
    """Deterministic multi-window evaluation plan covering 100% of any clip length.

    - Short/medium clips (``t_roi <= (num_frames - 1) * base_stride + 1``):
      1 clean adaptive full-span tube (zero truncation, zero wasted compute).
    - Long context-rich clips (``t_roi > span``):
      1 adaptive full-clip span tube PLUS up to ``max_local_windows`` (2 or 3) evenly spaced
      local sliding windows covering start, middle, and end cleanly!
    """
    t_roi = max(1, int(t_roi))
    nf = max(1, int(num_frames))
    bs = max(1, int(base_stride))
    span = (nf - 1) * bs + 1

    full_idx = np.clip(np.round(np.linspace(0.0, float(t_roi - 1), nf)).astype(np.int64), 0, t_roi - 1)
    if t_roi <= span:
        return [(full_idx, "full_span")]

    windows: list[tuple[np.ndarray, str]] = [(full_idx, "full_span")]
    n_local = 2 if (t_roi <= int(round(1.65 * span))) else max(2, int(max_local_windows))
    max_start = max(0, t_roi - span)
    starts = np.round(np.linspace(0.0, float(max_start), n_local)).astype(np.int64)
    # Deduplicate starts while preserving order
    seen_st: set[int] = set()
    for wi, st in enumerate(starts.tolist()):
        if st in seen_st:
            continue
        seen_st.add(st)
        idx = np.clip(st + np.arange(nf, dtype=np.int64) * bs, 0, t_roi - 1)
        windows.append((idx, f"local_{wi}"))
    return windows


def aggregate_v6_window_probs(
    t_roi: int,
    window_indices_list: list[np.ndarray],
    window_probs_list: list[np.ndarray],
    *,
    det_mask_roi: np.ndarray | None = None,
    window_weights: list[float] | None = None,
) -> np.ndarray:
    """Scatter & average multi-window ``[num_frames, 4]`` predictions onto the full ``[t_roi, 4]`` clip timeline."""
    t_roi = max(1, int(t_roi))
    acc = np.zeros((t_roi, 4), dtype=np.float64)
    wt = np.zeros((t_roi,), dtype=np.float64)
    w_list = window_weights if window_weights is not None else [1.0] * len(window_indices_list)

    for idx_arr, prob_arr, w_win in zip(window_indices_list, window_probs_list, w_list):
        idx_np = np.asarray(idx_arr, dtype=np.int64).reshape(-1)
        p_np = np.asarray(prob_arr, dtype=np.float64)
        if p_np.ndim == 1:
            p_np = p_np[None, :]
        l_k = min(len(idx_np), p_np.shape[0])
        ww = float(w_win)
        for k in range(l_k):
            ti = int(np.clip(idx_np[k], 0, t_roi - 1))
            acc[ti] += p_np[k] * ww
            wt[ti] += ww

    obs = np.flatnonzero(wt > 1e-8)
    out = np.zeros((t_roi, 4), dtype=np.float64)
    if obs.size > 0:
        out[obs] = acc[obs] / wt[obs, None]
        if obs.size < t_roi:
            all_t = np.arange(t_roi, dtype=np.float64)
            for c in range(4):
                out[:, c] = np.interp(all_t, obs.astype(np.float64), out[obs, c])
    else:
        out[:, :] = 0.25

    out = np.clip(out, 0.0, 1.0)
    out /= np.maximum(out.sum(axis=-1, keepdims=True), 1e-12)

    if det_mask_roi is not None:
        dm = np.asarray(det_mask_roi, dtype=bool)[:t_roi]
        if dm.any():
            return out[dm].astype(np.float32)
    return out.astype(np.float32)


# =============================================================================
# 6. Context-MIL Clip Decoding, Nested-OOF Calibration & Stacking Meta-Fusion
# =============================================================================

def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-12)


def compute_v6_frame_peak_probs(
    probs_frame: np.ndarray,
    *,
    peak_frac: float = 0.35,
    peak_min_frames: int = 4,
    class_aware_steady: bool = True,
) -> np.ndarray:
    """Compute per-class peak/sustained frame probability summary ``[4]`` from ``[T, 4]``."""
    p = np.asarray(_to_numpy(probs_frame), dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    t_len = p.shape[0]
    if t_len == 0:
        return np.full((4,), 0.25, dtype=np.float64)
    k_ep = min(t_len, max(int(peak_min_frames), int(round(float(peak_frac) * t_len))))
    k_st = min(t_len, max(1, int(round(0.60 * t_len))))

    out = np.zeros((4,), dtype=np.float64)
    for c in range(4):
        col = np.sort(p[:, c])
        if c in EPISODIC_CLASS_INDICES_V6 or not class_aware_steady:
            out[c] = float(col[-k_ep:].mean())
        else:
            out[c] = 0.5 * float(col.mean()) + 0.5 * float(col[-k_st:].mean())
    return out


def compute_v6_clip_scores(
    probs_frame: np.ndarray,
    mil_cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Decode clip-level 4-way probabilities ``[4]`` via standard clip-mean OR Context-MIL blend.

    When ``mil_cfg is None`` or ``beta <= 0``: returns exact clip-mean ``probs_frame.mean(axis=0)``.
    Otherwise blends ``(1 - beta) * p_mean + beta * p_peak`` for episodic classes (``0, 1``)
    and ``(1 - beta_steady) * p_mean + beta_steady * p_sustained`` for steady classes (``2, 3``),
    then renormalizes to sum to 1.0.
    """
    p = np.asarray(_to_numpy(probs_frame), dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    p_mean = np.clip(p.mean(axis=0), 0.0, 1.0)
    p_mean /= max(float(p_mean.sum()), 1e-12)
    if not mil_cfg:
        return p_mean

    beta = float(np.clip(mil_cfg.get("mil_beta", 0.0), 0.0, 1.0))
    if beta <= 1e-6:
        return p_mean
    beta_steady = float(np.clip(mil_cfg.get("mil_beta_steady", 0.25 * beta), 0.0, 1.0))
    peak_frac = float(np.clip(mil_cfg.get("peak_frac", 0.35), 0.10, 1.0))
    peak_min = int(mil_cfg.get("peak_min_frames", 4))

    p_peak = compute_v6_frame_peak_probs(
        p, peak_frac=peak_frac, peak_min_frames=peak_min, class_aware_steady=True
    )
    blended = np.zeros((4,), dtype=np.float64)
    for c in range(4):
        b_c = beta if c in EPISODIC_CLASS_INDICES_V6 else beta_steady
        blended[c] = (1.0 - b_c) * p_mean[c] + b_c * p_peak[c]
    blended = np.clip(blended, 1e-6, 1.0)
    return blended / max(float(blended.sum()), 1e-12)


def apply_v6_calibrated_decoding(
    probs_frame: np.ndarray,
    calib: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply V6 temperature + 4-class logit bias (+ optional thresholds) to ``[T, 4]`` probs."""
    p = np.asarray(_to_numpy(probs_frame), dtype=np.float64)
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
        for ci, cname in enumerate(INDIVIDUAL_TARGET_CLASSES_V6):
            thr = thresholds.get(cname)
            if thr is not None:
                below = (pred == ci) & (cal_p[:, ci] < float(thr))
                pred[below] = 3
    return cal_p, pred


def _v6_calibration_objective(
    scaled_log_p: np.ndarray,
    y_true: np.ndarray,
    is_cer: np.ndarray,
    is_whnr: np.ndarray,
    is_sht: np.ndarray,
    bias: np.ndarray,
    *,
    n_cer: int,
    n_whnr: int,
    n_sht: int,
    fp_penalty_wall_hug: float,
    fp_penalty_static_ht: float,
    fn_penalty_cage_edge: float,
) -> float:
    pred = np.argmax(scaled_log_p + bias[None, :], axis=1)
    cm = np.bincount(y_true * 4 + pred, minlength=16).reshape(4, 4)
    tp = np.diag(cm).astype(np.float64)
    col_sum = cm.sum(axis=0).astype(np.float64)
    row_sum = cm.sum(axis=1).astype(np.float64)
    f1 = (2.0 * tp) / np.maximum(row_sum + col_sum, 1.0)

    macro3 = float(f1[0] + f1[1] + f1[2]) / 3.0
    moving_f1 = float(f1[3])

    cer_fn = float((pred[is_cer] != 1).sum()) / n_cer if n_cer > 0 else 0.0
    whnr_fp = float((pred[is_whnr] == 1).sum()) / n_whnr if n_whnr > 0 else 0.0
    sht_fp = float((pred[is_sht] == 1).sum()) / n_sht if n_sht > 0 else 0.0
    reg = 0.005 * float(bias[0] * bias[0] + bias[1] * bias[1] + bias[2] * bias[2] + bias[3] * bias[3])

    return (
        macro3
        + 0.20 * moving_f1
        - fp_penalty_wall_hug * whnr_fp
        - fp_penalty_static_ht * sht_fp
        - fn_penalty_cage_edge * cer_fn
        - reg
    )


def fit_v6_logit_bias_and_mil(
    oof_records: list[dict[str, Any]],
    *,
    tune_mil: bool = False,
    mil_beta_grid: tuple[float, ...] = (0.0, 0.25, 0.45, 0.65),
    peak_frac_grid: tuple[float, ...] = (0.25, 0.35, 0.45),
    fp_penalty_wall_hug: float = 0.15,
    fp_penalty_static_ht: float = 0.15,
    fn_penalty_cage_edge: float = 0.15,
    fit_folds: list[int] | None = None,
    fold_key: str = "v6_fold",
) -> dict[str, Any]:
    """Fit V6 temperature + 4-class logit bias (+ optional Context-MIL decoding params) strictly on ``oof_records``."""
    if not oof_records:
        return {
            "temperature": 1.0,
            "logit_bias": [0.0, 0.0, 0.0, 0.0],
            "class_thresholds": None,
            "mil_beta": 0.0,
            "mil_beta_steady": 0.0,
            "peak_frac": 0.35,
            "fit_clips": 0,
            "fit_sessions": [],
            "fit_folds": list(fit_folds) if fit_folds is not None else [],
            "objective_raw": 0.0,
            "objective_calibrated": 0.0,
        }

    y_true = np.array([int(r["label_4way"]) for r in oof_records], dtype=np.int64)
    is_cer = np.array([bool(r.get("tags", {}).get("is_cage_edge_rearing", False)) for r in oof_records], dtype=bool)
    is_whnr = np.array([bool(r.get("tags", {}).get("is_wall_hug_non_rearing", False)) for r in oof_records], dtype=bool)
    is_sht = np.array([bool(r.get("tags", {}).get("is_static_head_turn", False)) for r in oof_records], dtype=bool)
    n_cer = int(is_cer.sum())
    n_whnr = int(is_whnr.sum())
    n_sht = int(is_sht.sum())
    kw = dict(
        n_cer=n_cer,
        n_whnr=n_whnr,
        n_sht=n_sht,
        fp_penalty_wall_hug=float(fp_penalty_wall_hug),
        fp_penalty_static_ht=float(fp_penalty_static_ht),
        fn_penalty_cage_edge=float(fn_penalty_cage_edge),
    )

    frame_list = [np.asarray(_to_numpy(r["probs_frame"]), dtype=np.float64) for r in oof_records]
    mean_probs = np.stack([compute_v6_clip_scores(pf, None) for pf in frame_list], axis=0)
    log_p_mean = np.log(np.clip(mean_probs, 1e-6, 1.0))
    zero_b = np.zeros((4,), dtype=np.float64)
    raw_obj = _v6_calibration_objective(log_p_mean, y_true, is_cer, is_whnr, is_sht, zero_b, **kw)

    def _coord_ascent(log_p_clip: np.ndarray, temps: tuple[float, ...], grids: tuple[np.ndarray, ...]) -> tuple[float, float, np.ndarray]:
        b_temp = 1.0
        b_bias = zero_b.copy()
        b_obj = _v6_calibration_objective(log_p_clip, y_true, is_cer, is_whnr, is_sht, zero_b, **kw)
        for temp in temps:
            scaled = log_p_clip / float(temp)
            b = np.zeros((4,), dtype=np.float64)
            cur = _v6_calibration_objective(scaled, y_true, is_cer, is_whnr, is_sht, b, **kw)
            for step_grid in grids:
                for _round in range(2):
                    changed = False
                    for c in (0, 1, 2):
                        base_c = b[c]
                        local_best_v = base_c
                        local_best_obj = cur
                        for delta in step_grid:
                            cand_v = float(np.clip(base_c + delta, -2.5, 2.5))
                            b[c] = cand_v
                            sc = _v6_calibration_objective(scaled, y_true, is_cer, is_whnr, is_sht, b, **kw)
                            if sc > local_best_obj + 1e-9:
                                local_best_obj = sc
                                local_best_v = cand_v
                        b[c] = local_best_v
                        if local_best_obj > cur + 1e-9:
                            cur = local_best_obj
                            changed = True
                    if not changed:
                        break
            if cur > b_obj + 1e-9:
                b_obj = cur
                b_temp = float(temp)
                b_bias = b.copy()
        return b_obj, b_temp, b_bias

    full_grids = (
        np.linspace(-1.6, 1.6, 17),
        np.linspace(-0.45, 0.45, 13),
        np.linspace(-0.14, 0.14, 15),
    )
    fast_grids = (np.linspace(-1.4, 1.4, 11),)

    # Precompute clip probabilities for candidate MIL configs (fast screening -> fine refine on top-3 + mean)
    if tune_mil:
        # Cache peak probs once per peak_frac (avoids recomputing frame sorting for each beta!)
        peaks_by_pf = {
            float(pf_v): np.stack(
                [compute_v6_frame_peak_probs(pf, peak_frac=float(pf_v), class_aware_steady=True) for pf in frame_list],
                axis=0,
            )
            for pf_v in peak_frac_grid
        }
        cand_logps: list[tuple[float, float, np.ndarray]] = [(0.0, 0.35, log_p_mean)]
        for pf_v in peak_frac_grid:
            p_pk = peaks_by_pf[float(pf_v)]
            for b_v in mil_beta_grid:
                bv = float(b_v)
                if bv <= 0.0:
                    continue
                bs = 0.25 * bv
                bl = np.empty_like(mean_probs)
                bl[:, :2] = (1.0 - bv) * mean_probs[:, :2] + bv * p_pk[:, :2]
                bl[:, 2:] = (1.0 - bs) * mean_probs[:, 2:] + bs * p_pk[:, 2:]
                bl = np.clip(bl, 1e-6, 1.0)
                bl /= np.maximum(bl.sum(axis=-1, keepdims=True), 1e-12)
                cand_logps.append((bv, float(pf_v), np.log(bl)))

        # Fast screen all MIL candidates, then refine top-3 + mean baseline with full multi-temp coordinate ascent
        screened = []
        for idx_c, (bv, pfv, lp_c) in enumerate(cand_logps):
            sc_fast, _, _ = _coord_ascent(lp_c, (1.0,), fast_grids)
            screened.append((sc_fast, idx_c, bv, pfv, lp_c))
        screened.sort(key=lambda x: -x[0])
        refine_idxs = {0} | {x[1] for x in screened[:3]}
        refine_list = [cand_logps[i] for i in sorted(refine_idxs)]
    else:
        refine_list = [(0.0, 0.35, log_p_mean)]

    best_temp = 1.0
    best_bias = zero_b.copy()
    best_mil_beta = 0.0
    best_peak_frac = 0.35
    best_obj = raw_obj

    for bv, pfv, lp_c in refine_list:
        cur_obj, cur_t, cur_b = _coord_ascent(lp_c, (0.75, 1.0, 1.30, 1.65), full_grids)
        if cur_obj > best_obj + 1e-9:
            best_obj = cur_obj
            best_temp = cur_t
            best_bias = cur_b
            best_mil_beta = bv
            best_peak_frac = pfv

    best_bias = best_bias - best_bias.mean()
    fit_sessions = sorted({str(r["session_id"]) for r in oof_records if r.get("session_id")})
    if fit_folds is None:
        inferred = sorted({int(r[fold_key]) for r in oof_records if fold_key in r and r[fold_key] is not None})
    else:
        inferred = sorted({int(x) for x in fit_folds})

    return {
        "temperature": round(float(best_temp), 4),
        "logit_bias": [round(float(x), 5) for x in best_bias.tolist()],
        "class_thresholds": None,
        "mil_beta": round(float(best_mil_beta), 4),
        "mil_beta_steady": round(float(0.25 * best_mil_beta), 4),
        "peak_frac": round(float(best_peak_frac), 4),
        "fit_clips": len(oof_records),
        "fit_sessions": fit_sessions,
        "fit_folds": inferred,
        "objective_raw": round(float(raw_obj), 5),
        "objective_calibrated": round(float(best_obj), 5),
    }


def fit_v6_nested_oof_calibration(
    oof_records: list[dict[str, Any]],
    *,
    fold_key: str = "v6_fold",
    tune_mil: bool = False,
    **fit_kwargs: Any,
) -> dict[str, Any]:
    """Strict nested out-of-fold V6 calibration (+ optional Context-MIL decoding tuning on ``fold != f``)."""
    folds = sorted({int(r[fold_key]) for r in oof_records})
    per_fold_calibs: dict[int, dict[str, Any]] = {}

    for f in folds:
        fit_sub = [r for r in oof_records if int(r[fold_key]) != f]
        eval_sub = [r for r in oof_records if int(r[fold_key]) == f]
        fit_sess = {str(r["session_id"]) for r in fit_sub if r.get("session_id")}
        eval_sess = {str(r["session_id"]) for r in eval_sub if r.get("session_id")}
        assert fit_sess.isdisjoint(eval_sess), f"V6 calibration leakage on fold {f}: {fit_sess & eval_sess}"

        cal_f = fit_v6_logit_bias_and_mil(
            fit_sub,
            tune_mil=tune_mil,
            fit_folds=[x for x in folds if x != f],
            fold_key=fold_key,
            **fit_kwargs,
        )
        assert set(cal_f["fit_sessions"]).isdisjoint(eval_sess), f"fit_sessions leaked into fold {f}"
        per_fold_calibs[int(f)] = cal_f

    deploy_calib = fit_v6_logit_bias_and_mil(
        oof_records, tune_mil=tune_mil, fit_folds=folds, fold_key=fold_key, **fit_kwargs
    )
    deploy_calib["deploy_only_fit_on_all_oof"] = True

    return {
        "per_fold_calibs": per_fold_calibs,
        "deploy_calib": deploy_calib,
        "tune_mil": bool(tune_mil),
    }


# =============================================================================
# 7. Comprehensive V6 Pure-Individual Evaluation
# =============================================================================

def _binary_metrics_v6(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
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


def _macro_avg_v6(cls_dict: dict[str, dict[str, Any]], names: tuple[str, ...]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for k in ("precision", "recall", "f1", "pr_auc", "roc_auc"):
        vals = [cls_dict[n][k] for n in names if n in cls_dict and cls_dict[n][k] is not None]
        out[k] = round(float(np.mean(vals)), 4) if vals else None
    return out


def _eval_v6_decoded_records(decoded: list[dict[str, Any]]) -> dict[str, Any]:
    if not decoded:
        return {"clips": 0, "frames": 0}

    clip_y = np.array([int(r["label_4way"]) for r in decoded], dtype=np.int64)
    clip_probs = np.stack([r["_clip_prob"] for r in decoded], axis=0)
    clip_pred = np.array([int(r["_clip_pred"]) for r in decoded], dtype=np.int64)

    frame_y = np.concatenate(
        [np.full((r["_frame_pred"].shape[0],), int(r["label_4way"]), dtype=np.int64) for r in decoded],
        axis=0,
    )
    frame_p = np.concatenate([r["_frame_prob"] for r in decoded], axis=0)
    frame_pred = np.concatenate([r["_frame_pred"] for r in decoded], axis=0)

    def _pack(y: np.ndarray, p: np.ndarray, pr: np.ndarray) -> dict[str, Any]:
        cls_m = {
            name: _binary_metrics_v6((y == i).astype(np.int64), p[:, i], (pr == i).astype(np.int64))
            for i, name in enumerate(CLASSES_4WAY_V6)
        }
        cm = np.zeros((4, 4), dtype=np.int64)
        for ti in range(4):
            for pi in range(4):
                cm[ti, pi] = int(((y == ti) & (pr == pi)).sum())
        return {
            "classes": cls_m,
            "macro_3target": _macro_avg_v6(cls_m, INDIVIDUAL_TARGET_CLASSES_V6),
            "macro_4way": _macro_avg_v6(cls_m, CLASSES_4WAY_V6),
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
        "static_to_grooming_fp_rate": _rate(
            lambda r: int(r["label_4way"]) == 2,
            lambda p: p == 0,
        ),
        "static_to_rearing_fp_rate": _rate(
            lambda r: int(r["label_4way"]) == 2,
            lambda p: p == 1,
        ),
        "moving_to_static_fp_rate": _rate(
            lambda r: int(r["label_4way"]) == 3,
            lambda p: p == 2,
        ),
        "moving_to_rearing_fp_rate": _rate(
            lambda r: int(r["label_4way"]) == 3,
            lambda p: p == 1,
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


def evaluate_v6_predictions(
    clip_records: list[dict[str, Any]],
    calib: dict[str, Any] | None = None,
    *,
    per_fold_calibs: dict[int, dict[str, Any]] | None = None,
    fold_key: str = "v6_fold",
    decoding_mode: str = "mean",
    strict_calib_isolation: bool = True,
) -> dict[str, Any]:
    """Evaluate V6 4-way Pure-Individual predictions reporting BOTH raw and calibrated metrics.

    ``decoding_mode``:
      - ``"mean"``: standard clip-mean decoding (direct apples-to-apples vs V5).
      - ``"context_mil"``: Context-MIL clip decoding (uses per-fold/calib ``mil_beta`` &
        ``peak_frac`` for calibrated decoding, and default ``mil_beta=0.45, peak_frac=0.35``
        for raw Context-MIL reference!).
    """
    if not clip_records:
        return {"clips": 0, "decoding_mode": decoding_mode, "raw": {"clips": 0}, "calibrated": None}

    use_mil = str(decoding_mode).lower() == "context_mil"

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
                        raise KeyError(f"Missing V6 calibration for {fold_key}={f}")
                else:
                    c_use = calib
                if strict_calib_isolation and c_use is not None and r.get("session_id"):
                    fit_s = set(c_use.get("fit_sessions") or ())
                    assert str(r["session_id"]) not in fit_s, (
                        f"V6 calibration leakage detected: session {r['session_id']} was in calib['fit_sessions']!"
                    )

            # Frame-level probabilities
            cal_frame_p, frame_pr = apply_v6_calibrated_decoding(pf, c_use)

            # Clip-level aggregation BEFORE logit-bias/temperature if MIL, then apply calib cleanly
            if use_mil:
                mil_cfg = (
                    c_use
                    if (c_use is not None and "mil_beta" in c_use)
                    else {"mil_beta": 0.45, "mil_beta_steady": 0.1125, "peak_frac": 0.35}
                )
                raw_clip_p = compute_v6_clip_scores(pf, mil_cfg)
                clip_p_arr, clip_pr_arr = apply_v6_calibrated_decoding(raw_clip_p[None, :], c_use)
                clip_p = clip_p_arr[0]
                clip_pr = int(clip_pr_arr[0])
            else:
                if c_use is not None:
                    raw_clip_p = compute_v6_clip_scores(pf, None)
                    clip_p_arr, clip_pr_arr = apply_v6_calibrated_decoding(raw_clip_p[None, :], c_use)
                    clip_p = clip_p_arr[0]
                    clip_pr = int(clip_pr_arr[0])
                else:
                    clip_p = compute_v6_clip_scores(pf, None)
                    clip_pr = int(np.argmax(clip_p))

            rec_d = dict(r)
            rec_d["_frame_prob"] = cal_frame_p
            rec_d["_frame_pred"] = frame_pr
            rec_d["_clip_prob"] = clip_p
            rec_d["_clip_pred"] = clip_pr
            out.append(rec_d)
        return out

    raw_metrics = _eval_v6_decoded_records(_decode_all(use_calib=False))
    cal_metrics = (
        _eval_v6_decoded_records(_decode_all(use_calib=True))
        if (calib is not None or per_fold_calibs is not None)
        else None
    )
    return {
        "clips": len(clip_records),
        "decoding_mode": decoding_mode,
        "raw": raw_metrics,
        "calibrated": cal_metrics,
    }


# =============================================================================
# 8. V6 Linear Alpha Fusion & Nested-OOF Stacking Meta-Fusion
# =============================================================================

def align_v6_oof_pair(
    r1_recs: list[dict[str, Any]],
    r2_recs: list[dict[str, Any]],
    *,
    fold_key: str = "v6_fold",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Align Route 1 & Route 2 OOF records strictly by ``roi_key`` asserting identical labels/sessions/folds."""
    m1 = {str(r["roi_key"]): r for r in r1_recs}
    m2 = {str(r["roi_key"]): r for r in r2_recs}
    if set(m1.keys()) != set(m2.keys()):
        only1 = sorted(set(m1.keys()) - set(m2.keys()))
        only2 = sorted(set(m2.keys()) - set(m1.keys()))
        raise ValueError(
            f"V6 Route 1 and Route 2 OOF roi_key mismatch: r1_only={len(only1)} ({only1[:3]}), "
            f"r2_only={len(only2)} ({only2[:3]})"
        )
    keys = sorted(m1.keys())
    a1, a2 = [], []
    for rk in keys:
        x1, x2 = m1[rk], m2[rk]
        assert int(x1[fold_key]) == int(x2[fold_key]), f"Fold mismatch on {rk}: {x1[fold_key]} vs {x2[fold_key]}"
        assert int(x1["label_4way"]) == int(x2["label_4way"]), f"Label mismatch on {rk}: {x1['label_4way']} vs {x2['label_4way']}"
        assert str(x1["session_id"]) == str(x2["session_id"]), f"Session mismatch on {rk}"
        a1.append(x1)
        a2.append(x2)
    return a1, a2


def fit_v6_nested_linear_fusion(
    r1_oof_records: list[dict[str, Any]],
    r2_oof_records: list[dict[str, Any]],
    *,
    fold_key: str = "v6_fold",
    alpha_grid: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0),
    tune_mil: bool = True,
    **calib_kwargs: Any,
) -> dict[str, Any]:
    """Fit V6 Route 1 + Route 2 linear alpha fusion + calibration (+ optional Context-MIL) strictly via nested OOF."""
    a1, a2 = align_v6_oof_pair(r1_oof_records, r2_oof_records, fold_key=fold_key)
    pairs = list(zip(a1, a2))
    folds = sorted({int(r1[fold_key]) for r1, _ in pairs})

    def _blend_pairs(sub_pairs: list[tuple[dict[str, Any], dict[str, Any]]], alpha: float) -> list[dict[str, Any]]:
        out = []
        for r1, r2 in sub_pairs:
            rec = dict(r1)
            rec["probs_frame"] = blend_route_probabilities(r1["probs_frame"], r2["probs_frame"], alpha)
            out.append(rec)
        return out

    per_fold_fusion: dict[int, dict[str, Any]] = {}
    per_fold_calibs_mean: dict[int, dict[str, Any]] = {}
    per_fold_calibs_mil: dict[int, dict[str, Any]] = {}
    nested_fused_mean: list[dict[str, Any]] = []
    nested_fused_mil: list[dict[str, Any]] = []

    for f in folds:
        fit_pairs = [(r1, r2) for r1, r2 in pairs if int(r1[fold_key]) != f]
        eval_pairs = [(r1, r2) for r1, r2 in pairs if int(r1[fold_key]) == f]
        fit_sess = {str(r1["session_id"]) for r1, _ in fit_pairs}
        eval_sess = {str(r1["session_id"]) for r1, _ in eval_pairs}
        assert fit_sess.isdisjoint(eval_sess), f"V6 linear fusion leakage on fold {f}: {fit_sess & eval_sess}"

        # 1) Standard clip-mean alpha + calib fit (cache blended lists once per alpha)
        blended_by_alpha = {float(a): _blend_pairs(fit_pairs, float(a)) for a in alpha_grid}
        mean_scored: list[tuple[float, float, dict[str, Any]]] = []
        for alpha in alpha_grid:
            af = float(alpha)
            cal = fit_v6_logit_bias_and_mil(
                blended_by_alpha[af],
                tune_mil=False,
                fit_folds=[x for x in folds if x != f],
                fold_key=fold_key,
                **calib_kwargs,
            )
            mean_scored.append((float(cal["objective_calibrated"]), af, cal))
        mean_scored.sort(key=lambda x: -x[0])
        _, best_a_mean, best_c_mean = mean_scored[0]
        assert set(best_c_mean["fit_sessions"]).isdisjoint(eval_sess)
        per_fold_calibs_mean[int(f)] = best_c_mean
        nested_fused_mean.extend(_blend_pairs(eval_pairs, best_a_mean))

        # 2) Context-MIL alpha + mil_beta + peak_frac + calib fit
        if tune_mil:
            cand_alphas = {x[1] for x in mean_scored[:6]}
            if 0.0 in blended_by_alpha:
                cand_alphas.add(0.0)
            if 1.0 in blended_by_alpha:
                cand_alphas.add(1.0)
            best_a_mil, best_c_mil, best_obj_mil = best_a_mean, best_c_mean, -float("inf")
            for af in sorted(cand_alphas):
                cal = fit_v6_logit_bias_and_mil(
                    blended_by_alpha[af],
                    tune_mil=True,
                    fit_folds=[x for x in folds if x != f],
                    fold_key=fold_key,
                    **calib_kwargs,
                )
                if float(cal["objective_calibrated"]) > best_obj_mil + 1e-9:
                    best_obj_mil = float(cal["objective_calibrated"])
                    best_a_mil = af
                    best_c_mil = cal
            assert best_c_mil is not None
            assert set(best_c_mil["fit_sessions"]).isdisjoint(eval_sess)
            per_fold_calibs_mil[int(f)] = best_c_mil
            nested_fused_mil.extend(_blend_pairs(eval_pairs, best_a_mil))
        else:
            best_a_mil, best_c_mil = best_a_mean, best_c_mean
            per_fold_calibs_mil[int(f)] = best_c_mean
            nested_fused_mil.extend(_blend_pairs(eval_pairs, best_a_mean))

        per_fold_fusion[int(f)] = {
            "alpha_mean": round(best_a_mean, 4),
            "alpha_context_mil": round(best_a_mil, 4),
            "calib_mean": best_c_mean,
            "calib_context_mil": best_c_mil,
        }

    # Deploy-only fits across all OOF folds (never used to evaluate nested OOF records!)
    blended_all_by_alpha = {float(a): _blend_pairs(pairs, float(a)) for a in alpha_grid}
    dep_mean_scored: list[tuple[float, float, dict[str, Any]]] = []
    for alpha in alpha_grid:
        af = float(alpha)
        cal = fit_v6_logit_bias_and_mil(
            blended_all_by_alpha[af], tune_mil=False, fit_folds=folds, fold_key=fold_key, **calib_kwargs
        )
        dep_mean_scored.append((float(cal["objective_calibrated"]), af, cal))
    dep_mean_scored.sort(key=lambda x: -x[0])
    _, dep_a_mean, dep_c_mean = dep_mean_scored[0]
    dep_c_mean["fusion_alpha"] = round(dep_a_mean, 4)
    dep_c_mean["deploy_only_fit_on_all_oof"] = True

    dep_a_mil, dep_c_mil, dep_obj_mil = dep_a_mean, dep_c_mean, -float("inf")
    if tune_mil:
        dep_cand_alphas = {x[1] for x in dep_mean_scored[:6]}
        if 0.0 in blended_all_by_alpha:
            dep_cand_alphas.add(0.0)
        if 1.0 in blended_all_by_alpha:
            dep_cand_alphas.add(1.0)
        for af in sorted(dep_cand_alphas):
            cal = fit_v6_logit_bias_and_mil(
                blended_all_by_alpha[af], tune_mil=True, fit_folds=folds, fold_key=fold_key, **calib_kwargs
            )
            if float(cal["objective_calibrated"]) > dep_obj_mil + 1e-9:
                dep_obj_mil = float(cal["objective_calibrated"])
                dep_a_mil = af
                dep_c_mil = cal
        assert dep_c_mil is not None
        dep_c_mil["fusion_alpha"] = round(dep_a_mil, 4)
        dep_c_mil["deploy_only_fit_on_all_oof"] = True

    return {
        "n_aligned_clips": len(pairs),
        "per_fold_fusion": per_fold_fusion,
        "per_fold_calibs_mean": per_fold_calibs_mean,
        "per_fold_calibs_mil": per_fold_calibs_mil,
        "nested_oof_records_mean": nested_fused_mean,
        "nested_oof_records_mil": nested_fused_mil,
        "deploy_fusion_mean": {"alpha": round(dep_a_mean, 4), "calib": dep_c_mean},
        "deploy_fusion_mil": {"alpha": round(dep_a_mil, 4), "calib": dep_c_mil},
    }


def _mean_normalized_entropy(probs_frame: np.ndarray) -> float:
    p = np.asarray(_to_numpy(probs_frame), dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    p_c = np.clip(p, 1e-6, 1.0)
    p_c = p_c / np.maximum(p_c.sum(axis=-1, keepdims=True), 1e-12)
    ent = -np.sum(p_c * np.log(p_c), axis=-1) / math.log(4.0)
    return float(np.clip(ent.mean(), 0.0, 1.0))


STACKING_FEATURE_NAMES_V6: tuple[str, ...] = (
    "r1_mean_grooming",
    "r1_mean_rear_climb",
    "r1_mean_static",
    "r1_mean_moving",
    "r1_peak_grooming",
    "r1_peak_rear_climb",
    "r1_peak_static",
    "r1_peak_moving",
    "r2_mean_grooming",
    "r2_mean_rear_climb",
    "r2_mean_static",
    "r2_mean_moving",
    "r2_peak_grooming",
    "r2_peak_rear_climb",
    "r2_peak_static",
    "r2_peak_moving",
    "r1_ent",
    "r2_ent",
    "log_dur",
    "kp_cov",
)


def extract_v6_stacking_features(
    r1_rec: dict[str, Any],
    r2_rec: dict[str, Any],
    *,
    peak_frac: float = 0.35,
) -> np.ndarray:
    """Extract the 20-dim stacking meta-feature vector for one clip:
    ``[r1_mean(4), r1_peak(4), r2_mean(4), r2_peak(4), r1_ent(1), r2_ent(1), log_dur(1), kp_cov(1)]``.
    """
    p1 = np.asarray(_to_numpy(r1_rec["probs_frame"]), dtype=np.float64)
    p2 = np.asarray(_to_numpy(r2_rec["probs_frame"]), dtype=np.float64)
    if p1.ndim == 1:
        p1 = p1[None, :]
    if p2.ndim == 1:
        p2 = p2[None, :]

    r1_mean = compute_v6_clip_scores(p1, None)
    r1_peak = compute_v6_frame_peak_probs(p1, peak_frac=peak_frac, class_aware_steady=True)
    r2_mean = compute_v6_clip_scores(p2, None)
    r2_peak = compute_v6_frame_peak_probs(p2, peak_frac=peak_frac, class_aware_steady=True)
    r1_ent = _mean_normalized_entropy(p1)
    r2_ent = _mean_normalized_entropy(p2)

    n_frames = int(r1_rec.get("n_frames") or r2_rec.get("n_frames") or p1.shape[0])
    log_dur = math.log1p(max(n_frames, 1) / 30.0)
    kp_cov = compute_clip_kp_coverage(r1_rec if r1_rec.get("kp_coverage") is not None else r2_rec)

    vec = np.concatenate(
        [
            r1_mean,
            r1_peak,
            r2_mean,
            r2_peak,
            np.array([r1_ent, r2_ent, log_dur, kp_cov], dtype=np.float64),
        ],
        axis=0,
    )
    return vec.astype(np.float64)


def predict_v6_stacking_proba(
    feat_matrix: np.ndarray,
    model_dict: dict[str, Any],
) -> np.ndarray:
    """Pure-NumPy inference for a serialized V6 L2 LogisticRegression stacking meta-model."""
    x = np.asarray(feat_matrix, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    mean = np.asarray(model_dict["scaler_mean"], dtype=np.float64)
    scale = np.asarray(model_dict["scaler_scale"], dtype=np.float64)
    coef = np.asarray(model_dict["coef"], dtype=np.float64)        # [4, 20]
    intercept = np.asarray(model_dict["intercept"], dtype=np.float64)  # [4]

    xs = (x - mean[None, :]) / np.where(np.abs(scale) > 1e-8, scale, 1.0)[None, :]
    logits = xs @ coef.T + intercept[None, :]
    return _softmax_np(logits)


def _fit_one_stacking_logreg(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    c_val: float,
    peak_frac: float,
    fit_sessions: list[str],
    fit_folds: list[int],
) -> dict[str, Any]:
    scaler = StandardScaler()
    x_s = scaler.fit_transform(x_tr)
    clf = LogisticRegression(C=float(c_val), max_iter=1000, solver="lbfgs", random_state=42)
    clf.fit(x_s, y_tr)

    # Map coef/intercept cleanly onto canonical 4-class slots [0, 1, 2, 3]
    coef_full = np.zeros((4, x_tr.shape[1]), dtype=np.float64)
    inter_full = np.full((4,), -10.0, dtype=np.float64)
    classes = list(clf.classes_)
    if len(classes) == 2:
        # Binary fallback (only occurs in tiny synthetic fixtures)
        c0, c1 = int(classes[0]), int(classes[1])
        coef_full[c1] = clf.coef_[0]
        coef_full[c0] = -clf.coef_[0]
        inter_full[c1] = float(clf.intercept_[0])
        inter_full[c0] = -float(clf.intercept_[0])
    else:
        for row_i, cls_id in enumerate(classes):
            coef_full[int(cls_id)] = clf.coef_[row_i]
            inter_full[int(cls_id)] = float(clf.intercept_[row_i])

    return {
        "schema": "v6_stacking_logreg_v1",
        "feature_names": list(STACKING_FEATURE_NAMES_V6),
        "C": float(c_val),
        "peak_frac": float(peak_frac),
        "scaler_mean": [round(float(v), 6) for v in scaler.mean_.tolist()],
        "scaler_scale": [round(float(v), 6) for v in scaler.scale_.tolist()],
        "coef": [[round(float(v), 6) for v in row] for row in coef_full.tolist()],
        "intercept": [round(float(v), 6) for v in inter_full.tolist()],
        "fit_clips": int(len(y_tr)),
        "fit_sessions": list(fit_sessions),
        "fit_folds": list(fit_folds),
    }


def fit_v6_nested_stacking_fusion(
    r1_oof_records: list[dict[str, Any]],
    r2_oof_records: list[dict[str, Any]],
    *,
    fold_key: str = "v6_fold",
    c_grid: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0),
    peak_frac: float = 0.35,
    **calib_kwargs: Any,
) -> dict[str, Any]:
    """Lightweight Nested-OOF Stacking Meta-Fusion (L2 LogisticRegression) strictly fitted on ``fold != f``.

    For each outer fold ``f``:
      1. Asserts strict session disjointness between ``fold != f`` and ``fold == f``.
      2. Selects regularization ``C`` using inner leave-one-fold-out CV strictly inside ``fold != f``
         (never peeks at fold ``f``!).
      3. Fits L2 LogisticRegression on ``fold != f`` and predicts clip probabilities on fold ``f``.
      4. Also fits nested-OOF logit calibration strictly on inner OOF stacking predictions from ``fold != f``.
    """
    a1, a2 = align_v6_oof_pair(r1_oof_records, r2_oof_records, fold_key=fold_key)
    pairs = list(zip(a1, a2))
    folds = sorted({int(r1[fold_key]) for r1, _ in pairs})

    x_all = np.stack([extract_v6_stacking_features(r1, r2, peak_frac=peak_frac) for r1, r2 in pairs], axis=0)
    y_all = np.array([int(r1["label_4way"]) for r1, _ in pairs], dtype=np.int64)
    f_all = np.array([int(r1[fold_key]) for r1, _ in pairs], dtype=np.int64)

    def _select_best_c_inner(fit_idxs: np.ndarray) -> float:
        inner_folds = sorted({int(f_all[i]) for i in fit_idxs})
        if len(inner_folds) < 2:
            return float(c_grid[len(c_grid) // 2])
        best_c = float(c_grid[0])
        best_macro3 = -1.0
        for c_val in c_grid:
            oof_p = np.zeros((len(fit_idxs), 4), dtype=np.float64)
            ok = True
            for inf in inner_folds:
                tr_loc = [j for j, gi in enumerate(fit_idxs) if int(f_all[gi]) != inf]
                va_loc = [j for j, gi in enumerate(fit_idxs) if int(f_all[gi]) == inf]
                tr_g = fit_idxs[tr_loc]
                va_g = fit_idxs[va_loc]
                if len(np.unique(y_all[tr_g])) < 2:
                    ok = False
                    break
                md = _fit_one_stacking_logreg(
                    x_all[tr_g], y_all[tr_g], c_val=c_val, peak_frac=peak_frac, fit_sessions=[], fit_folds=[]
                )
                oof_p[va_loc] = predict_v6_stacking_proba(x_all[va_g], md)
            if not ok:
                continue
            pred = np.argmax(oof_p, axis=1)
            y_sub = y_all[fit_idxs]
            f1s = []
            for c_i in range(3):
                tp = int(((y_sub == c_i) & (pred == c_i)).sum())
                fp = int(((y_sub != c_i) & (pred == c_i)).sum())
                fn = int(((y_sub == c_i) & (pred != c_i)).sum())
                f1s.append((2.0 * tp) / max(2.0 * tp + fp + fn, 1.0))
            m3 = float(np.mean(f1s))
            if m3 > best_macro3 + 1e-9:
                best_macro3 = m3
                best_c = float(c_val)
        return best_c

    per_fold_models: dict[int, dict[str, Any]] = {}
    per_fold_calibs: dict[int, dict[str, Any]] = {}
    nested_oof_records: list[dict[str, Any]] = []

    for f in folds:
        fit_idxs = np.flatnonzero(f_all != f)
        eval_idxs = np.flatnonzero(f_all == f)
        fit_sess = sorted({str(pairs[int(i)][0]["session_id"]) for i in fit_idxs})
        eval_sess = {str(pairs[int(i)][0]["session_id"]) for i in eval_idxs}
        assert set(fit_sess).isdisjoint(eval_sess), f"V6 stacking leakage on fold {f}: {set(fit_sess) & eval_sess}"

        best_c = _select_best_c_inner(fit_idxs)
        model_f = _fit_one_stacking_logreg(
            x_all[fit_idxs],
            y_all[fit_idxs],
            c_val=best_c,
            peak_frac=peak_frac,
            fit_sessions=fit_sess,
            fit_folds=[x for x in folds if x != f],
        )
        assert set(model_f["fit_sessions"]).isdisjoint(eval_sess)
        per_fold_models[int(f)] = model_f

        # Build inner-OOF stacking predictions strictly inside fit_idxs for leakage-free calibration
        inner_folds = sorted({int(f_all[i]) for i in fit_idxs})
        fit_stack_recs: list[dict[str, Any]] = []
        if len(inner_folds) >= 2:
            for inf in inner_folds:
                tr_g = np.array([i for i in fit_idxs if int(f_all[i]) != inf], dtype=np.int64)
                va_g = np.array([i for i in fit_idxs if int(f_all[i]) == inf], dtype=np.int64)
                if len(np.unique(y_all[tr_g])) >= 2:
                    md_in = _fit_one_stacking_logreg(
                        x_all[tr_g], y_all[tr_g], c_val=best_c, peak_frac=peak_frac, fit_sessions=[], fit_folds=[]
                    )
                    p_va = predict_v6_stacking_proba(x_all[va_g], md_in)
                else:
                    p_va = predict_v6_stacking_proba(x_all[va_g], model_f)
                for loc_k, gi in enumerate(va_g):
                    rc = dict(pairs[int(gi)][0])
                    rc["probs_frame"] = p_va[loc_k : loc_k + 1]
                    fit_stack_recs.append(rc)
        else:
            p_fit = predict_v6_stacking_proba(x_all[fit_idxs], model_f)
            for loc_k, gi in enumerate(fit_idxs):
                rc = dict(pairs[int(gi)][0])
                rc["probs_frame"] = p_fit[loc_k : loc_k + 1]
                fit_stack_recs.append(rc)

        cal_f = fit_v6_logit_bias_and_mil(
            fit_stack_recs,
            tune_mil=False,
            fit_folds=[x for x in folds if x != f],
            fold_key=fold_key,
            **calib_kwargs,
        )
        assert set(cal_f["fit_sessions"]).isdisjoint(eval_sess)
        per_fold_calibs[int(f)] = cal_f

        p_eval = predict_v6_stacking_proba(x_all[eval_idxs], model_f)
        for loc_k, gi in enumerate(eval_idxs):
            r1 = pairs[int(gi)][0]
            rc = dict(r1)
            # Store clip-level stacking probability as [1, 4] (explicitly marked clip-level stacking!)
            rc["probs_frame"] = p_eval[loc_k : loc_k + 1]
            rc["is_clip_level_stacking"] = True
            nested_oof_records.append(rc)

    # Deploy-only stacking model fitted on all OOF folds (never used to score nested_oof_records!)
    dep_c = _select_best_c_inner(np.arange(len(pairs), dtype=np.int64))
    all_sess = sorted({str(r1["session_id"]) for r1, _ in pairs})
    deploy_model = _fit_one_stacking_logreg(
        x_all, y_all, c_val=dep_c, peak_frac=peak_frac, fit_sessions=all_sess, fit_folds=folds
    )
    deploy_model["deploy_only_fit_on_all_oof"] = True
    deploy_calib = fit_v6_logit_bias_and_mil(
        nested_oof_records, tune_mil=False, fit_folds=folds, fold_key=fold_key, **calib_kwargs
    )
    deploy_calib["deploy_only_fit_on_all_oof"] = True

    return {
        "n_aligned_clips": len(pairs),
        "feature_names": list(STACKING_FEATURE_NAMES_V6),
        "per_fold_models": per_fold_models,
        "per_fold_calibs": per_fold_calibs,
        "nested_oof_records": nested_oof_records,
        "deploy_model": deploy_model,
        "deploy_calib": deploy_calib,
    }


# =============================================================================
# 9. Deployment Social Priority Override (Social Suppresses Individual Output)
# =============================================================================

def _extract_social_event_list(social_payload: Any) -> list[dict[str, Any]]:
    if social_payload is None:
        return []
    if isinstance(social_payload, list):
        return [e for e in social_payload if isinstance(e, dict)]
    if isinstance(social_payload, dict):
        for k in ("events", "social_events", "group_events"):
            val = social_payload.get(k)
            if isinstance(val, list):
                return [e for e in val if isinstance(e, dict)]
    raise ValueError("Unsupported social_events JSON structure: expected list or dict with 'events' list.")


def apply_social_priority_override(
    individual_probs: np.ndarray,
    box_det: np.ndarray,
    timestamps: np.ndarray,
    mouse_ids: list[int],
    social_payload: Any,
) -> dict[str, Any]:
    """Enforce user-confirmed deployment rule: active social behaviors suppress individual output.

    Args:
      individual_probs: ``[N_mice, T, 4]`` float probabilities (grooming, rear_climb, static, moving)
      box_det: ``[N_mice, T]`` bool observed/detected mask
      timestamps: ``[T]`` float seconds
      mouse_ids: list of length ``N_mice`` mapping index ``mi`` -> integer track/mouse ID
      social_payload: parsed JSON from ``--social-events <json>`` (supports Group v3 format
        ``{"events": [{"behavior", "mouse_ids", "start_frame", "end_frame"}]}`` as well as
        ``mouse_id``, ``end_frame_exclusive``, or ``start_time``/``end_time`` intervals).

    Returns dict with:
      - ``effective_valid_mask``: ``[N_mice, T]`` bool (``box_det & ~social_active``)
      - ``social_active_mask``: ``[N_mice, T]`` bool
      - ``active_social_labels``: dict ``(mi, t) -> sorted list[str]``
      - ``suppressed_frames_total``: int (observed frames overridden by active social events)
      - ``social_events_parsed``: int
    """
    n_mice, t_total = box_det.shape
    ts = np.asarray(timestamps, dtype=np.float64)
    id_to_idx = {int(mid): i for i, mid in enumerate(mouse_ids)}

    social_active = np.zeros((n_mice, t_total), dtype=bool)
    active_labels: dict[tuple[int, int], set[str]] = {}
    ev_list = _extract_social_event_list(social_payload)

    for ev in ev_list:
        beh = str(ev.get("behavior") or ev.get("label") or "Social").strip()
        mids_raw = ev.get("mouse_ids")
        if mids_raw is None and ev.get("mouse_id") is not None:
            mids_raw = [ev["mouse_id"]]
        if not mids_raw:
            continue

        # Resolve [st, en) frame range cleanly
        if "start_frame" in ev and ("end_frame_exclusive" in ev or "end_frame" in ev):
            st = int(ev["start_frame"])
            if "end_frame_exclusive" in ev:
                en = int(ev["end_frame_exclusive"])
            else:
                # Group v3 uses inclusive end_frame (start_frame <= f <= end_frame)
                en = int(ev["end_frame"]) + 1
        elif "start_time" in ev and "end_time" in ev and t_total > 0:
            st_t = float(ev["start_time"])
            en_t = float(ev["end_time"])
            in_span = np.flatnonzero((ts >= st_t - 1e-6) & (ts <= en_t + 1e-6))
            if in_span.size == 0:
                continue
            st = int(in_span[0])
            en = int(in_span[-1]) + 1
        else:
            continue

        st = max(0, min(t_total, st))
        en = max(st, min(t_total, en))
        if en <= st:
            continue

        for raw_mid in mids_raw:
            mi = id_to_idx.get(int(raw_mid))
            if mi is None:
                continue
            social_active[mi, st:en] = True
            for ti in range(st, en):
                active_labels.setdefault((mi, ti), set()).add(beh)

    obs_mask = np.asarray(box_det, dtype=bool)
    effective_valid = obs_mask & (~social_active)
    suppressed_obs = int((obs_mask & social_active).sum())

    # Zero out suppressed individual probabilities for downstream safety
    eff_probs = np.asarray(individual_probs, dtype=np.float32).copy()
    eff_probs[social_active] = 0.0

    return {
        "effective_probs": eff_probs,
        "effective_valid_mask": effective_valid,
        "social_active_mask": social_active,
        "active_social_labels": {k: sorted(v) for k, v in active_labels.items()},
        "suppressed_frames_total": suppressed_obs,
        "social_events_parsed": len(ev_list),
    }


__all__ = [
    "CANONICAL_BEHAVIOR_BY_4WAY_V6",
    "CLASSES_4WAY_V6",
    "DEFAULT_V6_OVERRIDES_RELPATH",
    "EPISODIC_CLASS_INDICES_V6",
    "EXCLUDED_GROUP_STATES_V6",
    "INDIVIDUAL_TARGET_CLASSES_V6",
    "PURE_INDIVIDUAL_BEHAVIOR_TO_4WAY_V6",
    "SOCIAL_BEHAVIORS_V6",
    "STACKING_FEATURE_NAMES_V6",
    "STEADY_CLASS_INDICES_V6",
    "V4_META_COMPACT_DRIVE_ID",
    "V4_ROI_TAR_DRIVE_ID",
    "aggregate_v6_window_probs",
    "align_v6_oof_pair",
    "apply_consistent_v6_multimodal_aug",
    "apply_social_priority_override",
    "apply_v5_tube_affine_jitter",
    "apply_v6_audit_overrides",
    "apply_v6_calibrated_decoding",
    "assign_v6_isolated_splits",
    "blend_route_probabilities",
    "build_v6_eval_windows",
    "compute_clip_kp_coverage",
    "compute_v6_clip_scores",
    "compute_v6_edge_relaxed_frame_weights",
    "compute_v6_frame_peak_probs",
    "compute_v6_hard_case_weights",
    "compute_v6_mil_clip_logits",
    "evaluate_v6_predictions",
    "extract_v6_stacking_features",
    "filter_pure_individual_records",
    "fit_train_domain_photometric_stats",
    "fit_v6_logit_bias_and_mil",
    "fit_v6_nested_linear_fusion",
    "fit_v6_nested_oof_calibration",
    "fit_v6_nested_stacking_fusion",
    "get_v6_fold_partitions",
    "load_v6_audit_overrides",
    "mirror_v5_features",
    "predict_v6_stacking_proba",
    "prepare_v6_pure_individual_corpus",
    "recompute_v6_hard_case_tags",
    "sample_v5_photometric_params",
    "sample_v5_vision_tube_spatial_aug",
    "sample_v6_vision_tube_indices",
    "v6_context_mil_loss",
    "verify_v6_zero_leakage",
]
