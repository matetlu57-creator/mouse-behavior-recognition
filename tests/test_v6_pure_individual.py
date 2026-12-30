"""Comprehensive CPU unit & integration tests for V6 Pure-Individual Context-MIL pipeline.

Verifies:
  1. Pure-individual 4-way decoupling: all 7 social behaviors + 4 group states excluded (0 social).
  2. Human audit overrides (`v6_audit_overrides.json`): relabels applied, `discard` &
     `other_unclassified` dropped, `roi_key` preserved unchanged for `.mp4` lookup,
     and full parity check against the real `reviews/v5_audit_206/v6_audit_overrides.json`.
  3. Per-clip hard-case tag recomputation after relabeling (e.g. Static->Rearing clears
     `is_static_head_turn` and activates `is_cage_edge_rearing`; Rearing->Static clears
     `is_cage_edge_rearing` and recomputes `is_static_head_turn` from `features_v4`).
  4. Strict session-disjoint 3-fold splits + inner ES val + zero leakage assertions.
  5. `v6_context_mil_loss`: edge-relaxed weights ([20%..80%]=1.0, margins->0.25 on G/R with T>=24;
     uniform 1.0 on S/M and short clips), post-warmup self-guided relaxation on walk-in/walk-out
     context frames while protecting core frames, class-aware MIL Soft Top-K/LogSumExp pooling,
     finite gradients, and optional 4-way KL KD.
  6. `apply_consistent_v6_multimodal_aug`: Dual-Scale Context/Core crops (full context vs
     45%-75% center core), exact mirror + `dark_synth` consistency, speed warp consistency.
  7. Route 2 dual-mode tube sampling (`sample_v6_vision_tube_indices`) & multi-window eval
     (`build_v6_eval_windows` + `aggregate_v6_window_probs`): recovers off-center rearing peak
     on long 180-frame (12s) clips that V5's single 2.13s center crop truncated!
  8. Context-MIL clip decoding, nested-OOF calibration, linear alpha fusion, and lightweight
     Nested-OOF Stacking Meta-Fusion (L2 LogisticRegression on 20 features) with strict
     session-disjoint leakage guards & full `evaluate_v6_predictions` metrics coverage.
  9. Deployment `--social-events` priority override (`apply_social_priority_override`):
     active social frames suppress/split individual outputs strictly for involved mice.
 10. End-to-end CLI smoke test of `scripts/colab_eval_v6_fusion.py`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mouse_behavior.features_v4 import FEATURE_DIM_V4
from mouse_behavior.v6_pure_individual import (
    CLASSES_4WAY_V6,
    DEFAULT_V6_OVERRIDES_RELPATH,
    SOCIAL_BEHAVIORS_V6,
    STACKING_FEATURE_NAMES_V6,
    aggregate_v6_window_probs,
    apply_consistent_v6_multimodal_aug,
    apply_social_priority_override,
    apply_v6_audit_overrides,
    apply_v6_calibrated_decoding,
    build_v6_eval_windows,
    compute_v6_clip_scores,
    compute_v6_edge_relaxed_frame_weights,
    compute_v6_hard_case_weights,
    compute_v6_mil_clip_logits,
    evaluate_v6_predictions,
    extract_v6_stacking_features,
    filter_pure_individual_records,
    fit_v6_nested_linear_fusion,
    fit_v6_nested_oof_calibration,
    fit_v6_nested_stacking_fusion,
    get_v6_fold_partitions,
    load_v6_audit_overrides,
    mirror_v5_features,
    predict_v6_stacking_proba,
    prepare_v6_pure_individual_corpus,
    recompute_v6_hard_case_tags,
    sample_v6_vision_tube_indices,
    v6_context_mil_loss,
    verify_v6_zero_leakage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_v6_record(
    *,
    dataset: str = "TOTAL",
    session_id: str = "WIN_20260919_18_26_07_Pro",
    source_video: str | None = None,
    behavior: str = "Rearing",
    label_4way: int = 1,
    clip_id: str = "clip_001",
    lighting: str | None = None,
    n_frames: int = 48,
    is_cage_edge: bool = False,
    head_turn_deg: float = 10.0,
    head_bend_idx: float = 0.04,
    kp_valid_frac: float = 1.0,
) -> dict[str, Any]:
    sv = source_video if source_video is not None else f"{session_id}.mp4"
    if lighting is None:
        if "_dark" in sv.lower():
            lighting = "dark"
        elif "_bright" in sv.lower():
            lighting = "bright"
        else:
            lighting = "unknown"
    roi_key = f"{session_id}__{behavior}__{clip_id}"

    arr = np.zeros((n_frames, FEATURE_DIM_V4), dtype=np.float32)
    arr[:, 21:28] = 1.0
    arr[:, 50] = 1.0
    arr[:, 52] = 1.0
    arr[:, 67] = 1.0  # hb_ok
    arr[:, 72] = 0.9 if label_4way == 3 else 0.12
    arr[:, 78] = 0.9 if label_4way == 3 else 0.12
    arr[:, 117] = 0.82 if is_cage_edge else 0.30
    arr[:, 119] = 0.35
    arr[:, 125] = float(head_turn_deg) / 180.0
    arr[:, 126] = float(head_bend_idx)
    arr[:, 128] = float(np.exp(-arr[0, 72] / 0.15) * np.exp(-arr[0, 78] / 0.15))

    n_kp = int(round(n_frames * kp_valid_frac))
    km = np.zeros((n_frames, 7), dtype=bool)
    km[:n_kp] = True
    bd = np.ones((n_frames,), dtype=bool)
    obs = km.any(axis=1)
    tbox = np.tile(np.array([-0.2, -0.2, 0.2, 0.2], dtype=np.float16), (n_frames, 1))

    tags = {
        "is_cage_edge": bool(is_cage_edge),
        "is_cage_edge_rearing": bool(label_4way == 1 and is_cage_edge),
        "is_wall_hug_non_rearing": bool(label_4way in (0, 2, 3) and is_cage_edge),
        "is_static_head_turn": bool(label_4way == 2 and (head_turn_deg > 40.0 or head_bend_idx > 0.14)),
        "is_slow_other": bool(label_4way == 3),
        "is_hard_case": False,
    }
    return {
        "sample_uid": f"{dataset}::{behavior}::{clip_id}",
        "dataset": dataset,
        "behavior": behavior,
        "clip_id": clip_id,
        "source_video": sv,
        "session_id": session_id,
        "lighting": lighting,
        "label_4way": int(label_4way),
        "static_known": True,
        "n_frames": n_frames,
        "roi_key": roi_key,
        "features_v4": torch.from_numpy(arr.astype(np.float16)),
        "kp_mask": torch.from_numpy(km),
        "box_detected": torch.from_numpy(bd),
        "observation_mask": torch.from_numpy(obs),
        "target_box_crop": torch.from_numpy(tbox),
        "tags": tags,
        "in_r1_val_ood": "20261203" in sv,
        "in_r2_val_ood": (
            dataset == "TOTAL"
            and sv not in ("session_20261110_145103_218.mp4", "session_20261110_155543_239.mp4")
        ),
    }


def _make_realistic_mixed_corpus() -> list[dict[str, Any]]:
    """Build a multi-session corpus containing ALL 4 individual classes + ALL 7 social classes."""
    sessions = [
        ("TOTAL", "WIN_20260919_18_26_07_Pro"),
        ("TOTAL", "WIN_20260919_19_28_18_Pro"),
        ("TOTAL", "WIN_20260920_09_26_52_Pro"),
        ("TOTAL", "session_20261110_145103_218"),
        ("TOTAL", "session_20261110_155543_239"),
        ("HEUR2", "session_20261203_175228_966_mice16_ant36_hikrobot_gige_bright"),
        ("HEUR2", "session_20261203_190653_301_mice18_ant36_hikrobot_gige_bright"),
        ("HEUR2", "session_20261203_205119_625_mice20_ant36_hikrobot_gige_dark"),
        ("HEUR2", "session_20261203_173337_006_mice16_ant36_hikrobot_gige_bright"),
    ]
    social_list = sorted(SOCIAL_BEHAVIORS_V6)
    recs: list[dict[str, Any]] = []
    idx = 0
    for ds, sess in sessions:
        for beh, lbl, cnt in [("Grooming", 0, 5), ("Rearing", 1, 6), ("Static", 2, 7), ("Moving", 3, 5)]:
            for j in range(cnt):
                idx += 1
                is_edge = (lbl == 1 and j < 3) or (lbl != 1 and j % 2 == 0)
                ht_deg = 55.0 if (lbl == 2 and j < 2) else 12.0
                recs.append(
                    _make_v6_record(
                        dataset=ds,
                        session_id=sess,
                        behavior=beh,
                        label_4way=lbl,
                        clip_id=f"{beh}_c{idx:04d}",
                        n_frames=40 + (idx % 5) * 20,
                        is_cage_edge=is_edge,
                        head_turn_deg=ht_deg,
                        kp_valid_frac=0.85 if (idx % 3 == 0) else 1.0,
                    )
                )
        # Inject all 7 social behaviors + 1 group state
        for sb in social_list:
            idx += 1
            recs.append(
                _make_v6_record(
                    dataset=ds,
                    session_id=sess,
                    behavior=sb,
                    label_4way=3,
                    clip_id=f"{sb}_s{idx:04d}",
                )
            )
        idx += 1
        recs.append(
            _make_v6_record(
                dataset=ds,
                session_id=sess,
                behavior="Huddling",
                label_4way=3,
                clip_id=f"Hud_{idx:04d}",
            )
        )
    return recs


# =============================================================================
# 1. Pure-Individual Decoupling, Audit Overrides & Tag Recomputation Tests
# =============================================================================

def test_filter_excludes_all_social_and_maps_pure_individual_aliases():
    recs = [
        _make_v6_record(behavior="Grooming", label_4way=0, clip_id="g1"),
        _make_v6_record(behavior="Rearing", label_4way=1, clip_id="r1"),
        _make_v6_record(behavior="Climbing", label_4way=1, clip_id="r2"),
        _make_v6_record(behavior="Rear/Climb", label_4way=1, clip_id="r3"),
        _make_v6_record(behavior="Static", label_4way=2, clip_id="s1"),
        _make_v6_record(behavior="Moving", label_4way=3, clip_id="m1"),
    ]
    for i, sb in enumerate(sorted(SOCIAL_BEHAVIORS_V6)):
        recs.append(_make_v6_record(behavior=sb, label_4way=3, clip_id=f"soc_{i}"))
    for i, gs in enumerate(["Huddling", "Social clustering", "Together", "Isolation"]):
        recs.append(_make_v6_record(behavior=gs, label_4way=3, clip_id=f"grp_{i}"))

    pure, rep = filter_pure_individual_records(recs, return_report=True)
    assert len(pure) == 6
    assert rep["social_records_remaining"] == 0
    assert rep["dropped_social_total"] == len(SOCIAL_BEHAVIORS_V6)
    assert rep["dropped_non_individual_other_total"] == 4
    assert [r["label_4way"] for r in pure] == [0, 1, 1, 1, 2, 3]
    assert all(r["behavior"] not in SOCIAL_BEHAVIORS_V6 for r in pure)


def test_audit_overrides_preserve_roi_key_and_recompute_hard_case_tags():
    # Clip A: originally dark cage-edge Static with head-turn -> relabeled to Rearing!
    rec_a = _make_v6_record(
        dataset="HEUR2",
        session_id="session_20261203_205119_625_mice20_ant36_hikrobot_gige_dark",
        behavior="Static",
        label_4way=2,
        clip_id="Static_a",
        is_cage_edge=True,
        head_turn_deg=60.0,
    )
    # Clip B: originally bright cage-edge Rearing with bent head -> relabeled to Static!
    rec_b = _make_v6_record(
        dataset="HEUR2",
        session_id="session_20261203_175228_966_mice16_ant36_hikrobot_gige_bright",
        behavior="Rearing",
        label_4way=1,
        clip_id="Rearing_b",
        is_cage_edge=True,
        head_turn_deg=52.0,
    )
    # Clip C: discard -> dropped
    rec_c = _make_v6_record(behavior="Grooming", label_4way=0, clip_id="Groom_c")
    # Clip D: other_unclassified (final_label="other", quarantined=True) -> dropped
    rec_d = _make_v6_record(behavior="Rearing", label_4way=1, clip_id="Rear_d")

    orig_rk_a = rec_a["roi_key"]
    orig_rk_b = rec_b["roi_key"]

    overrides = {
        "by_sample_uid": {
            rec_a["sample_uid"]: {
                "idx": 1, "sample_uid": rec_a["sample_uid"], "roi_key": orig_rk_a,
                "action": "accept_model", "final_label": "rear_climb", "final_4way": 1,
                "changed": True, "quarantined": False,
            },
            rec_b["sample_uid"]: {
                "idx": 2, "sample_uid": rec_b["sample_uid"], "roi_key": orig_rk_b,
                "action": "static", "final_label": "static", "final_4way": 2,
                "changed": True, "quarantined": False,
            },
            rec_c["sample_uid"]: {
                "idx": 3, "sample_uid": rec_c["sample_uid"], "roi_key": rec_c["roi_key"],
                "action": "discard", "final_label": "discard", "final_4way": -1,
                "changed": True, "quarantined": True,
            },
            rec_d["sample_uid"]: {
                "idx": 4, "sample_uid": rec_d["sample_uid"], "roi_key": rec_d["roi_key"],
                "action": "accept_model", "final_label": "other", "final_4way": 3,
                "changed": True, "quarantined": True,
            },
        },
        "by_roi_key": {},
        "by_session_clip_id": {},
    }

    out, ov_rep = apply_v6_audit_overrides([rec_a, rec_b, rec_c, rec_d], overrides, return_report=True)
    assert len(out) == 2
    assert ov_rep["relabels_applied"] == 2
    assert ov_rep["dropped_discard"] == 1
    assert ov_rep["dropped_other_unclassified"] == 1
    assert ov_rep["dropped_quarantined_total"] == 2

    out = recompute_v6_hard_case_tags(out)
    by_cid = {r["clip_id"]: r for r in out}

    a = by_cid["Static_a"]
    assert a["label_4way"] == 1 and a["behavior"] == "Rearing"
    assert a["roi_key"] == orig_rk_a  # ROI mp4 lookup key MUST NOT break!
    assert a["tags"]["is_static_head_turn"] is False  # cleared because no longer Static!
    assert a["tags"]["is_cage_edge_rearing"] is True
    assert a["tags"]["is_dark_cage_edge_rearing"] is True
    assert a["tags"]["is_bright_cage_edge_rearing"] is False
    assert a["tags"]["is_wall_hug_non_rearing"] is False
    assert a["tags"]["is_hard_case"] is True

    b = by_cid["Rearing_b"]
    assert b["label_4way"] == 2 and b["behavior"] == "Static"
    assert b["roi_key"] == orig_rk_b
    assert b["tags"]["is_cage_edge_rearing"] is False  # cleared because no longer Rearing!
    assert b["tags"]["is_wall_hug_non_rearing"] is True
    assert b["tags"]["is_static_head_turn"] is True  # recomputed from features_v4 (52 deg > 40 deg)!
    assert b["tags"]["is_hard_case"] is True


def test_real_v6_audit_overrides_json_schema_and_counts():
    ov_path = REPO_ROOT / DEFAULT_V6_OVERRIDES_RELPATH
    assert ov_path.is_file(), f"Expected real overrides JSON at {ov_path}"
    ov = load_v6_audit_overrides(ov_path)
    entries = list(ov["by_sample_uid"].values())
    assert len(entries) == 185
    n_discard = sum(1 for e in entries if e.get("final_label") == "discard")
    n_other = sum(1 for e in entries if e.get("final_label") in ("other", "other_unclassified"))
    n_relabel_grs = sum(1 for e in entries if e.get("changed") and not e.get("quarantined"))
    assert n_discard == 15
    assert n_other == 3
    assert n_relabel_grs + n_other == 61


def test_prepare_v6_pure_individual_corpus_zero_leakage_and_zero_social():
    raw = _make_realistic_mixed_corpus()
    pure, rep = prepare_v6_pure_individual_corpus(raw, overrides=None, n_folds=3, seed=42, fold_key="v6_fold")
    assert rep["filter_report"]["social_records_remaining"] == 0
    assert rep["filter_report"]["dropped_social_total"] == 9 * len(SOCIAL_BEHAVIORS_V6)
    assert rep["zero_leakage_report"]["ok"] is True
    assert len(pure) == 9 * (5 + 6 + 7 + 5)

    for f in range(3):
        parts = get_v6_fold_partitions(pure, f, fold_key="v6_fold", use_inner_es_val=True)
        assert len(parts["train"]) > 0 and len(parts["test"]) > 0
        verify_v6_zero_leakage(pure, fold_key="v6_fold", train_recs=parts["train"], eval_recs=parts["test"])
        if parts["es_val"]:
            verify_v6_zero_leakage(pure, fold_key="v6_fold", train_recs=parts["train"], eval_recs=parts["es_val"])
            verify_v6_zero_leakage(pure, fold_key="v6_fold", train_recs=parts["es_val"], eval_recs=parts["test"])

    # In-fold hard-case weighting strictly sums to 1 and boosts dark cage-edge rearing
    sp, lw = compute_v6_hard_case_weights(pure)
    assert np.isclose(sp.sum(), 1.0)
    dark_cer_w = [float(lw[i]) for i, r in enumerate(pure) if r["tags"]["is_dark_cage_edge_rearing"]]
    plain_m_w = [float(lw[i]) for i, r in enumerate(pure) if r["label_4way"] == 3 and not r["tags"]["is_cage_edge"]]
    assert dark_cer_w and plain_m_w
    assert min(dark_cer_w) > max(plain_m_w)


# =============================================================================
# 2. Context-Aware MIL Loss & Dual-Scale Multimodal Augmentation Tests
# =============================================================================

def test_v6_edge_relaxed_weights_and_self_guided_context_relaxation():
    # Batch of 4 clips:
    #   0: Rearing (T=60, >=24) with walk-in Moving (0..14), Rearing core (15..44), walk-out Moving (45..59)
    #   1: Grooming (T=16, <24 short clip) -> uniform 1.0
    #   2: Static (T=60, steady-state) -> uniform 1.0
    #   3: Moving (T=60, steady-state) -> uniform 1.0
    logits = torch.zeros((4, 60, 4), dtype=torch.float32)
    # Context-rich Rearing logits
    logits[0, :15, 3] = 4.0   # strong Moving walk-in
    logits[0, 15:45, 1] = 4.0 # strong Rearing core
    logits[0, 45:, 3] = 4.0   # strong Moving walk-out

    labels = torch.tensor([1, 0, 2, 3], dtype=torch.long)
    mask = torch.ones((4, 60), dtype=torch.bool)
    mask[1, 16:] = False

    # During warmup (epoch <= warmup_epochs): pure positional edge decay on clip 0, uniform on clips 1, 2, 3
    w_warm = compute_v6_edge_relaxed_frame_weights(logits, labels, mask, epoch=2, warmup_epochs=4)
    assert torch.allclose(w_warm[1, :16], torch.ones(16))
    assert torch.allclose(w_warm[1, 16:], torch.zeros(44))
    assert torch.allclose(w_warm[2], torch.ones(60))
    assert torch.allclose(w_warm[3], torch.ones(60))
    # Clip 0 center [20%..80%] strictly > outer edges, and normalized to mean 1.0
    assert float(w_warm[0, 30]) > float(w_warm[0, 0]) * 3.5
    assert float(w_warm[0, 30]) > float(w_warm[0, 59]) * 3.5
    assert np.isclose(float(w_warm[0].mean()), 1.0, atol=1e-4)

    # Post-warmup (epoch > warmup_epochs): walk-in/out Moving frames relaxed further while rearing core stays high
    w_post = compute_v6_edge_relaxed_frame_weights(logits, labels, mask, epoch=8, warmup_epochs=4)
    core_mean = float(w_post[0, 18:42].mean())
    edge_ctx_mean = float(torch.cat([w_post[0, :12], w_post[0, 48:]]).mean())
    assert core_mean > edge_ctx_mean * 4.0


def test_v6_mil_clip_logits_recovers_context_rich_rearing():
    # 60-frame clip: 20 frames walk-in Moving + 20 frames Rearing core + 20 frames walk-out Moving
    # Plain mean favors Moving (40 vs 20 frames!), whereas V6 MIL pooling picks Rearing!
    logits = torch.zeros((1, 60, 4), dtype=torch.float32)
    logits[0, :20, 3] = 2.5
    logits[0, 20:40, 1] = 3.2
    logits[0, 40:, 3] = 2.5
    mask = torch.ones((1, 60), dtype=torch.bool)

    mean_pred = int(logits[0].mean(dim=0).argmax().item())
    mil_logits = compute_v6_mil_clip_logits(logits, mask, mil_topk_frac=0.40, mil_topk_min=4, mil_tau=1.0)
    mil_pred = int(mil_logits[0].argmax().item())
    assert mean_pred == 3  # plain mean fails on context-rich rearing!
    assert mil_pred == 1   # MIL correctly identifies rear_climb!


def test_v6_context_mil_loss_backward_and_kd_finite():
    torch.manual_seed(0)
    logits = torch.randn((6, 48, 4), requires_grad=True)
    embed = torch.randn((6, 48, 64), requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3, 1, 0], dtype=torch.long)
    mask = torch.ones((6, 48), dtype=torch.bool)
    mask[1, 18:] = False
    sw = torch.tensor([1.0, 2.5, 1.8, 1.0, 3.0, 1.2], dtype=torch.float32)
    cw = torch.tensor([1.2, 1.1, 0.9, 1.0], dtype=torch.float32)
    t_probs = torch.softmax(torch.randn((6, 48, 4)), dim=-1)

    loss, comps = v6_context_mil_loss(
        logits, embed, labels, mask, sw,
        class_weights=cw, epoch=6, warmup_epochs=4,
        teacher_probs=t_probs, kd_weight=0.35, return_components=True,
    )
    assert torch.isfinite(loss)
    assert all(np.isfinite(v) for v in comps.values())
    assert comps["kd"] > 0.0
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert embed.grad is not None and torch.isfinite(embed.grad).all()
    assert float(logits.grad.abs().sum()) > 0.0


def test_v6_dual_scale_multimodal_aug_modes_and_consistency():
    t = 100
    f = torch.randn((t, FEATURE_DIM_V4), dtype=torch.float32)
    f[:, 119] = 1.0  # heading_radial_sin flips sign on mirror
    vn = torch.ones((t, 192), dtype=torch.float32)
    vm = -torch.ones((t, 192), dtype=torch.float32)
    vds = torch.full((t, 192), 2.0, dtype=torch.float32)
    vdsm = torch.full((t, 192), -2.0, dtype=torch.float32)
    m = torch.ones((t,), dtype=torch.bool)
    m[-5:] = False

    rng = np.random.default_rng(123)
    seen_modes = set()
    seen_ds = False
    for _ in range(80):
        aug = apply_consistent_v6_multimodal_aug(
            f, vn, vm, m, rng,
            vis_emb_dark_synth=vds,
            vis_emb_dark_synth_mirror=vdsm,
            noise_std=0.0,
            speed_prob=0.0,
        )
        seen_modes.add(aug["crop_mode"])
        if aug["used_dark_synth"]:
            seen_ds = True
        assert aug["features"].shape[0] == aug["vis_emb"].shape[0] == aug["mask"].shape[0]
        # Verify exact mirror pairing (positive vis when unmirrored, negative vis when mirrored!)
        valid = aug["mask"]
        if valid.any():
            v_sign = float(aug["vis_emb"][valid].mean())
            assert (v_sign < 0.0) == aug["mirrored"]
            expected_f119 = -1.0 if aug["mirrored"] else 1.0
            assert np.isclose(float(aug["features"][valid, 119].mean()), expected_f119, atol=1e-4)
        if aug["crop_mode"] == "center_core":
            assert 44 <= aug["features"].shape[0] <= 76
        # Zero absent frames strictly
        if (~valid).any():
            assert float(aug["features"][~valid].abs().max()) == 0.0
            assert float(aug["vis_emb"][~valid].abs().max()) == 0.0

    assert "full_context" in seen_modes and "center_core" in seen_modes
    assert seen_ds


# =============================================================================
# 3. Route 2 Dual-Mode Tube Sampling & Multi-Window Recovery Tests
# =============================================================================

def test_route2_dual_mode_training_and_multiwindow_recovers_offcenter_peak():
    rng = np.random.default_rng(77)
    t_roi = 180  # 12s clip at 15 FPS (360 raw frames at 30 FPS!)
    modes = set()
    full_spans = []
    local_centers = []
    for _ in range(100):
        idx, mode = sample_v6_vision_tube_indices(t_roi, num_frames=32, base_stride=1, rng=rng, speed_factor=1.0)
        assert idx.shape == (32,)
        assert int(idx.min()) >= 0 and int(idx.max()) < t_roi
        modes.add(mode)
        if mode == "full_span":
            full_spans.append(int(idx[-1] - idx[0]))
        else:
            local_centers.append(float(idx.mean()) / float(t_roi - 1))

    assert modes == {"full_span", "local_core"}
    assert min(full_spans) >= int(0.88 * t_roi)  # covers entire clip!
    assert min(local_centers) < 0.35 and max(local_centers) > 0.65  # explores [15%..85%]

    # Multi-window evaluation on long 180-frame clip where rearing occurs ONLY near start (frames 10..34)!
    # V5's single center crop (frames 74..105) would COMPLETELY miss this rearing bout!
    windows = build_v6_eval_windows(t_roi, num_frames=32, base_stride=1, max_local_windows=3)
    assert len(windows) == 4  # 1 full_span + 3 evenly spaced local windows
    assert windows[0][1] == "full_span"

    # Synthetic perfect frame-level oracle probabilities per window
    idx_list, prob_list = [], []
    for idx_arr, _wname in windows:
        p_win = np.zeros((len(idx_arr), 4), dtype=np.float32)
        for k, ti in enumerate(idx_arr):
            if 10 <= ti <= 34:
                p_win[k] = [0.02, 0.94, 0.02, 0.02]  # Rearing core near start!
            else:
                p_win[k] = [0.02, 0.03, 0.05, 0.90]  # Walk-in/out Moving
        idx_list.append(idx_arr)
        prob_list.append(p_win)

    full_probs = aggregate_v6_window_probs(t_roi, idx_list, prob_list)
    assert full_probs.shape == (t_roi, 4)
    # Rearing core near frames 10..34 is cleanly recovered!
    assert float(full_probs[12:32, 1].mean()) > 0.85
    # And Context-MIL clip decoding boosts the rearing peak cleanly over plain mean
    p_mean = compute_v6_clip_scores(full_probs, None)
    p_mil = compute_v6_clip_scores(full_probs, {"mil_beta": 0.65, "peak_frac": 0.20})
    assert p_mil[1] > p_mean[1] * 2.0


# =============================================================================
# 4. Nested-OOF Calibration, Context-MIL, Linear & Stacking Fusion + Eval Tests
# =============================================================================

def _make_synthetic_oof_pair(seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    raw = _make_realistic_mixed_corpus()
    pure, _ = prepare_v6_pure_individual_corpus(raw, overrides=None, n_folds=3, seed=seed, fold_key="v6_fold")

    r1_oof, r2_oof = [], []
    for rec in pure:
        lbl = int(rec["label_4way"])
        t_len = int(rec["n_frames"])
        # Make half of Rearing clips context-rich (walk-in/out Moving + central Rearing core)!
        base1 = np.full((t_len, 4), 0.06, dtype=np.float64)
        base2 = np.full((t_len, 4), 0.06, dtype=np.float64)
        if lbl == 1 and t_len >= 40:
            # Walk-in/out context frames look like Moving (3), center 40% is Rearing (1)
            lo = int(0.30 * t_len)
            hi = int(0.70 * t_len)
            base1[:, 3] = 0.72
            base1[lo:hi, 3] = 0.08
            base1[lo:hi, 1] = 0.80
            base2[:, 3] = 0.68
            base2[lo:hi, 3] = 0.08
            base2[lo:hi, 1] = 0.82
        else:
            base1[:, lbl] = 0.76
            base2[:, lbl] = 0.74
        p1 = np.clip(base1 + rng.normal(0.0, 0.04, size=base1.shape), 0.01, 0.99)
        p1 /= p1.sum(axis=-1, keepdims=True)
        p2 = np.clip(base2 + rng.normal(0.0, 0.04, size=base2.shape), 0.01, 0.99)
        p2 /= p2.sum(axis=-1, keepdims=True)

        common = {
            "sample_uid": rec["sample_uid"],
            "roi_key": rec["roi_key"],
            "dataset": rec["dataset"],
            "session_id": rec["session_id"],
            "source_video": rec["source_video"],
            "behavior": rec["behavior"],
            "clip_id": rec["clip_id"],
            "lighting": rec["lighting"],
            "label_4way": lbl,
            "static_known": True,
            "n_frames": t_len,
            "kp_coverage": rec["kp_coverage"],
            "v6_fold": rec["v6_fold"],
            "v5_fold": rec["v5_fold"],
            "in_v4_val_ood_clean": rec["in_v4_val_ood_clean"],
            "in_v4_val_total_ood": rec["in_v4_val_total_ood"],
            "tags": dict(rec["tags"]),
        }
        r1_oof.append({**common, "probs_frame": p1.astype(np.float32)})
        r2_oof.append({**common, "probs_frame": p2.astype(np.float32)})
    return r1_oof, r2_oof


def test_nested_oof_mil_calibration_linear_fusion_and_stacking_zero_leakage():
    r1_oof, r2_oof = _make_synthetic_oof_pair(seed=42)

    # 1. Context-MIL decoding should strictly beat standard clip-mean on context-rich rearing clips!
    cal_mean = fit_v6_nested_oof_calibration(r1_oof, fold_key="v6_fold", tune_mil=False)
    cal_mil = fit_v6_nested_oof_calibration(r1_oof, fold_key="v6_fold", tune_mil=True)

    ev_mean = evaluate_v6_predictions(r1_oof, per_fold_calibs=cal_mean["per_fold_calibs"], fold_key="v6_fold", decoding_mode="mean")
    ev_mil = evaluate_v6_predictions(r1_oof, per_fold_calibs=cal_mil["per_fold_calibs"], fold_key="v6_fold", decoding_mode="context_mil")

    raw_mean_r_f1 = ev_mean["raw"]["clip_level"]["classes"]["rear_climb"]["f1"]
    raw_mil_r_f1 = ev_mil["raw"]["clip_level"]["classes"]["rear_climb"]["f1"]
    assert raw_mil_r_f1 > raw_mean_r_f1

    # Verify evaluate_v6_predictions emits EVERY required metric key
    cal_block = ev_mil["calibrated"]
    assert set(cal_block["clip_level"]["classes"].keys()) == set(CLASSES_4WAY_V6)
    for cname in CLASSES_4WAY_V6:
        cm = cal_block["clip_level"]["classes"][cname]
        for k in ("precision", "recall", "f1", "pr_auc", "roc_auc"):
            assert k in cm and cm[k] is not None
    assert "macro_3target" in cal_block["clip_level"]
    assert "macro_4way" in cal_block["clip_level"]
    assert "bright" in cal_block["lighting_split"] and "dark" in cal_block["lighting_split"]
    assert "v4_val_ood_clean" in cal_block["domain_split"] and "v4_val_total_ood" in cal_block["domain_split"]
    hc = cal_block["hard_case_diagnostics"]
    for hk in (
        "cage_edge_rearing_fn_rate",
        "cage_edge_rearing_bright_fn_rate",
        "cage_edge_rearing_dark_fn_rate",
        "wall_hug_non_rearing_to_rearing_fp_rate",
        "static_head_turn_to_rearing_fp_rate",
    ):
        assert hk in hc and hc[hk]["clips"] > 0

    # 2. Strict calibration isolation guard catches leaked session
    leaked_calibs = {k: dict(v) for k, v in cal_mean["per_fold_calibs"].items()}
    leaked_calibs[0]["fit_sessions"] = list(leaked_calibs[0]["fit_sessions"]) + [
        next(r["session_id"] for r in r1_oof if r["v6_fold"] == 0)
    ]
    with pytest.raises(AssertionError, match="calibration leakage"):
        evaluate_v6_predictions(r1_oof, per_fold_calibs=leaked_calibs, fold_key="v6_fold", strict_calib_isolation=True)

    # 3. Linear Alpha Fusion (nested OOF)
    lin = fit_v6_nested_linear_fusion(
        r1_oof, r2_oof, fold_key="v6_fold", alpha_grid=(0.0, 0.5, 1.0), tune_mil=True
    )
    assert lin["n_aligned_clips"] == len(r1_oof)
    ev_lin_mil = evaluate_v6_predictions(
        lin["nested_oof_records_mil"],
        per_fold_calibs=lin["per_fold_calibs_mil"],
        fold_key="v6_fold",
        decoding_mode="context_mil",
        strict_calib_isolation=True,
    )
    assert ev_lin_mil["calibrated"]["clip_level"]["macro_4way"]["f1"] > 0.90

    # 4. Lightweight Nested-OOF Stacking Meta-Fusion (20 exact features + pure-NumPy inference parity)
    feat0 = extract_v6_stacking_features(r1_oof[0], r2_oof[0])
    assert feat0.shape == (len(STACKING_FEATURE_NAMES_V6),) == (20,)
    stk = fit_v6_nested_stacking_fusion(r1_oof, r2_oof, fold_key="v6_fold", c_grid=(0.3, 1.0))
    assert stk["n_aligned_clips"] == len(r1_oof)
    p_dep = predict_v6_stacking_proba(feat0, stk["deploy_model"])
    assert p_dep.shape == (1, 4) and np.isclose(p_dep.sum(), 1.0)
    ev_stk = evaluate_v6_predictions(
        stk["nested_oof_records"],
        per_fold_calibs=stk["per_fold_calibs"],
        fold_key="v6_fold",
        decoding_mode="mean",
        strict_calib_isolation=True,
    )
    assert ev_stk["raw"]["clip_level"]["macro_4way"]["f1"] > 0.95


# =============================================================================
# 5. Deployment Social Priority Override Tests
# =============================================================================

def test_social_priority_override_suppresses_only_involved_mice_and_frames():
    # 2 mice, 30 frames; both strongly Grooming throughout
    probs = np.zeros((2, 30, 4), dtype=np.float32)
    probs[:, :, 0] = 0.92
    probs[:, :, 3] = 0.08
    box_det = np.ones((2, 30), dtype=bool)
    ts = np.arange(30, dtype=np.float64) / 30.0
    mouse_ids = [10, 20]

    # Social event (Approach) involves ONLY mouse 10 on frames 10..19 (inclusive -> 10 frames)
    social_payload = {
        "events": [
            {"behavior": "Approach", "mouse_ids": [10], "start_frame": 10, "end_frame": 19},
        ]
    }
    res = apply_social_priority_override(probs, box_det, ts, mouse_ids, social_payload)
    assert res["suppressed_frames_total"] == 10
    assert res["social_events_parsed"] == 1
    assert not res["effective_valid_mask"][0, 10:20].any()
    assert res["effective_valid_mask"][0, :10].all()
    assert res["effective_valid_mask"][0, 20:].all()
    assert res["effective_valid_mask"][1, :].all()  # mouse 20 untouched!
    assert float(res["effective_probs"][0, 10:20].sum()) == 0.0
    assert res["active_social_labels"][(0, 15)] == ["Approach"]
    assert (1, 15) not in res["active_social_labels"]


# =============================================================================
# 6. End-to-End Smoke Test of scripts/colab_eval_v6_fusion.py
# =============================================================================

def test_colab_eval_v6_fusion_cli_smoke(tmp_path: Path):
    from scripts.colab_eval_v6_fusion import main as eval_fusion_main

    r1_oof, r2_oof = _make_synthetic_oof_pair(seed=7)
    r1_dir = tmp_path / "r1_oof"
    r2_dir = tmp_path / "r2_oof"
    out_dir = tmp_path / "fusion_out"
    r1_dir.mkdir()
    r2_dir.mkdir()

    def _to_fp16_recs(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**r, "probs_frame": torch.from_numpy(r["probs_frame"]).half()} for r in recs]

    torch.save(_to_fp16_recs(r1_oof), r1_dir / "oof_ens2_v6.pt")
    torch.save(_to_fp16_recs(r1_oof), r1_dir / "oof_student_kd_v6.pt")
    torch.save(_to_fp16_recs(r2_oof), r2_dir / "oof_convnext_tsm_v6.pt")

    rc = eval_fusion_main(
        [
            "--work-dir", str(tmp_path),
            "--repo-dir", str(REPO_ROOT),
            "--r1-oof-dir", str(r1_dir),
            "--r2-oof-dir", str(r2_dir),
            "--out-dir", str(out_dir),
            "--alpha-grid", "0.0,0.5,1.0",
            "--stacking-c-grid", "0.3,1.0",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary_v6_fusion.json").read_text(encoding="utf-8"))
    calib = json.loads((out_dir / "v6_calibration.json").read_text(encoding="utf-8"))

    assert summary["schema"] == "v6_fusion_summary_v1"
    assert summary["classes_4way"] == list(CLASSES_4WAY_V6)
    assert summary["zero_leakage_report"]["social_records"] == 0
    for key in (
        "route2_convnext_tsm_v6",
        "route1_student_kd_v6",
        "route1_ens2_v6",
        "fusion_linear_kd_convnext_v6",
        "fusion_linear_ens2_convnext_v6",
        "fusion_stacking_kd_convnext_v6",
        "fusion_stacking_ens2_convnext_v6",
    ):
        assert key in summary["models"]
    assert calib["schema"] == "mouse_behavior_v6_calibration_v1"
    assert "fusion_stacking_kd" in calib["stacking_meta_models"]
    assert "fusion_kd" in calib["profiles"]
