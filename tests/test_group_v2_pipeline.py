"""Unit tests for group v2 invariant features, models, and video rule decoder."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pytest
import torch

from mouse_behavior.group_data import Resampled10HzClip, TARGET_HZ
from mouse_behavior.group_features import (
    EDGE_FEAT_DIM,
    HYPER_FEAT_DIM,
    NODE_FEAT_DIM,
    extract_subgroup_tensors,
)
from mouse_behavior.group_models import build_group_v2_model
from mouse_behavior.group_video import (
    DEFAULT_PHYSICS_BOUNDS,
    _nms_events,
    calibrate_physics_bounds,
    collate_feature_dicts,
    compute_physical_metrics,
    decode_video_group_events,
    generate_video_proposals,
    load_physics_bounds,
    propose_window_subgroups,
)


def _synthetic_sample(k: int = 4, t: int = 60, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    c = rng.normal(0.0, 2.0, size=(k, t, 2)).astype(np.float32)
    v = np.diff(c, axis=1, prepend=c[:, :1]) * 10.0
    h = rng.normal(0.0, 1.0, size=(k, t, 2)).astype(np.float32)
    h /= np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-6)
    kps = c[:, :, None, :] + rng.normal(0.0, 0.3, size=(k, t, 7, 2)).astype(np.float32)
    valid = np.ones((k, t), dtype=bool)
    valid[0, 10:15] = False
    kpm = np.repeat(valid[:, :, None], 7, axis=2)
    return {
        "center_xy": c,
        "velocity_xy": v,
        "heading_xy": h,
        "torso_ratio": np.ones((k, t), dtype=np.float32),
        "mean_conf": np.full((k, t), 0.9, dtype=np.float32),
        "valid_mask": valid,
        "kps_xy": kps,
        "kps_mask": kpm,
        "timestamps": (np.arange(t, dtype=np.float32) + 0.5) / 10.0,
        "duration_s": float(t / 10.0),
        "gt_member_mask": np.ones(k, dtype=np.float32),
    }


def test_feature_rotation_translation_scale_invariance() -> None:
    assert NODE_FEAT_DIM == 21
    assert EDGE_FEAT_DIM == 14
    assert HYPER_FEAT_DIM == 30

    s0 = _synthetic_sample(k=4, t=40, seed=11)
    f0 = extract_subgroup_tensors(s0)
    assert f0["node_feats"].shape == (4, 40, 21)
    assert f0["edge_feats"].shape == (4, 4, 40, 14)
    assert f0["hyper_feats"].shape == (40, 30)

    # Apply arbitrary 2D rotation + large translation (resolution shift does not change BL coordinates)
    theta = 1.234
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    shift = np.array([15.3, -8.7], dtype=np.float32)
    s1 = dict(s0)
    s1["center_xy"] = (s0["center_xy"] @ rot.T) + shift
    s1["velocity_xy"] = s0["velocity_xy"] @ rot.T
    s1["heading_xy"] = s0["heading_xy"] @ rot.T
    s1["kps_xy"] = (s0["kps_xy"] @ rot.T) + shift
    f1 = extract_subgroup_tensors(s1)

    np.testing.assert_allclose(f0["node_feats"], f1["node_feats"], atol=1e-3, rtol=1e-4)
    np.testing.assert_allclose(f0["edge_feats"], f1["edge_feats"], atol=1e-3, rtol=1e-4)
    np.testing.assert_allclose(f0["hyper_feats"], f1["hyper_feats"], atol=1e-3, rtol=1e-4)


def test_v2_kinematic_features_nontrivial_and_invariant() -> None:
    """Verify newly added v2 node (+3), edge (+3), and hyper (+8) channels are active and 2D SE(2)-invariant."""
    k, t = 3, 50
    ts = (np.arange(t, dtype=np.float32) + 0.5) / 10.0
    c = np.zeros((k, t, 2), dtype=np.float32)
    # Co-moving + slightly expanding diagonal trajectories
    for i in range(k):
        c[i, :, 0] = np.linspace(0.0, 6.0, t) + 0.3 * i
        c[i, :, 1] = np.linspace(0.0, 3.0, t) + np.linspace(0.1 * i, 0.8 * i, t)
    v = np.diff(c, axis=1, prepend=c[:, :1]) * 10.0
    h = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    kps = c[:, :, None, :] + np.array([[[[0.0, 0.0]]]], dtype=np.float32)
    valid = np.ones((k, t), dtype=bool)
    sample = {
        "center_xy": c,
        "velocity_xy": v,
        "heading_xy": h,
        "torso_ratio": np.ones((k, t), dtype=np.float32),
        "mean_conf": np.ones((k, t), dtype=np.float32),
        "valid_mask": valid,
        "kps_xy": np.repeat(kps, 7, axis=2),
        "kps_mask": np.ones((k, t, 7), dtype=bool),
        "timestamps": ts,
        "duration_s": 5.0,
        "gt_member_mask": np.ones(k, dtype=np.float32),
    }
    f0 = extract_subgroup_tensors(sample)
    # Ensure new channels [18:21], [11:14], [22:30] carry meaningful non-zero signal
    assert float(np.abs(f0["node_feats"][..., 18:21]).max()) > 0.5
    assert float(np.abs(f0["edge_feats"][..., 11:14]).max()) > 0.2
    assert float(np.abs(f0["hyper_feats"][..., 22:30]).max()) > 0.5
    assert float(f0["hyper_feats"][0, 22]) > 5.0   # net_centroid_disp_bl
    assert float(f0["hyper_feats"][0, 23]) > 0.8   # path_straightness
    assert float(f0["hyper_feats"][0, 26]) > 0.5   # sync_frac
    assert float(f0["hyper_feats"][0, 28]) > 0.8   # net_disp_align
    assert float(f0["hyper_feats"][0, 29]) > 0.5   # dispersal expansion monotonicity

    theta = -2.17
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    shift = np.array([-42.5, 31.8], dtype=np.float32)
    sample_rt = dict(sample)
    sample_rt["center_xy"] = (sample["center_xy"] @ rot.T) + shift
    sample_rt["velocity_xy"] = sample["velocity_xy"] @ rot.T
    sample_rt["heading_xy"] = sample["heading_xy"] @ rot.T
    sample_rt["kps_xy"] = (sample["kps_xy"] @ rot.T) + shift
    f_rt = extract_subgroup_tensors(sample_rt)

    np.testing.assert_allclose(f0["node_feats"][..., 18:21], f_rt["node_feats"][..., 18:21], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(f0["edge_feats"][..., 11:14], f_rt["edge_feats"][..., 11:14], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(f0["hyper_feats"][..., 22:30], f_rt["hyper_feats"][..., 22:30], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("model_name", ["st_hypergraph_transformer", "mstcn_hyperpool", "skeletr_long_window"])
def test_models_variable_shapes_gradients_and_permutation_invariance(model_name: str) -> None:
    torch.manual_seed(0)
    model = build_group_v2_model(model_name, dim=32, dropout=0.0)
    model.eval()

    f_a = extract_subgroup_tensors(_synthetic_sample(k=3, t=35, seed=1))
    f_b = extract_subgroup_tensors(_synthetic_sample(k=5, t=60, seed=2))
    batch = collate_feature_dicts([f_a, f_b])

    out = model(
        batch["node_feats"],
        batch["edge_feats"],
        batch["hyper_feats"],
        batch["node_mask"],
        batch["time_mask"],
        batch["mouse_mask"],
        batch["duration_s"],
    )
    assert out["clip_logits"].shape == (2, 5)
    assert out["frame_logits"].shape == (2, 60, 5)
    assert out["member_logits"].shape == (2, 5)
    assert torch.isfinite(out["clip_logits"]).all()
    assert torch.isfinite(out["frame_logits"]).all()
    assert torch.isfinite(out["member_logits"]).all()

    # Mouse permutation invariance for clip/frame logits and equivariance for member logits
    perm = torch.tensor([2, 0, 1])
    f_a_perm = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in f_a.items()}
    f_a_perm["node_feats"] = f_a["node_feats"][perm]
    f_a_perm["edge_feats"] = f_a["edge_feats"][perm][:, perm]
    f_a_perm["node_mask"] = f_a["node_mask"][perm]
    f_a_perm["mouse_mask"] = f_a["mouse_mask"][perm]

    b0 = collate_feature_dicts([f_a])
    b1 = collate_feature_dicts([f_a_perm])
    o0 = model(b0["node_feats"], b0["edge_feats"], b0["hyper_feats"], b0["node_mask"], b0["time_mask"], b0["mouse_mask"], b0["duration_s"])
    o1 = model(b1["node_feats"], b1["edge_feats"], b1["hyper_feats"], b1["node_mask"], b1["time_mask"], b1["mouse_mask"], b1["duration_s"])
    torch.testing.assert_close(o0["clip_logits"], o1["clip_logits"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(o0["frame_logits"], o1["frame_logits"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(o0["member_logits"][0, perm], o1["member_logits"][0], atol=1e-4, rtol=1e-4)

    # Backward gradient test
    model.train()
    out_tr = model(
        batch["node_feats"],
        batch["edge_feats"],
        batch["hyper_feats"],
        batch["node_mask"],
        batch["time_mask"],
        batch["mouse_mask"],
        batch["duration_s"],
    )
    loss = out_tr["clip_logits"].sum() + out_tr["frame_logits"].sum() + out_tr["member_logits"].sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def _make_clip10(c: np.ndarray, ids: list[int] | None = None) -> Resampled10HzClip:
    k_cnt, t_steps = c.shape[:2]
    if ids is None:
        ids = [10 * (i + 1) for i in range(k_cnt)]
    v = np.diff(c, axis=1, prepend=c[:, :1]) * TARGET_HZ
    h = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    return Resampled10HzClip(
        clip_id="test",
        session_id="test_sess",
        ids=ids,
        fps_raw=30.0,
        frame_count_raw=t_steps * 3,
        torso_px=47.5,
        cm_per_pixel=0.1,
        duration_s=float(t_steps / TARGET_HZ),
        timestamps_10hz=(np.arange(t_steps, dtype=np.float32) + 0.5) / TARGET_HZ,
        center_xy=c.astype(np.float32),
        velocity_xy=v.astype(np.float32),
        heading_xy=h.astype(np.float32),
        torso_ratio=np.ones((k_cnt, t_steps), dtype=np.float32),
        mean_conf=np.ones((k_cnt, t_steps), dtype=np.float32),
        valid_mask=np.ones((k_cnt, t_steps), dtype=bool),
        kps_xy=np.zeros((k_cnt, t_steps, 7, 2), dtype=np.float32),
        kps_mask=np.ones((k_cnt, t_steps, 7), dtype=bool),
        raw_frame_bounds=np.stack([np.arange(t_steps) * 3, np.arange(t_steps) * 3 + 3], axis=-1).astype(np.int32),
    )


def test_biological_rules_enforce_duration_and_5cm_dispersal() -> None:
    # Build a synthetic 6.0s 10Hz clip where 3 mice start within 0.5 BL and end 2.0 BL (~9.5 cm) apart
    t_steps = 60
    c = np.zeros((3, t_steps, 2), dtype=np.float32)
    angles = np.array([0.0, 2.094, 4.188], dtype=np.float32)
    radii = np.linspace(0.3, 2.0, t_steps, dtype=np.float32)
    for i in range(3):
        c[i, :, 0] = radii * np.cos(angles[i])
        c[i, :, 1] = radii * np.sin(angles[i])
    clip10 = _make_clip10(c, ids=[10, 20, 30])

    prop_ok = {"member_indices": [0, 1, 2], "start_step": 0, "end_step": 60}
    prop_short = {"member_indices": [0, 1, 2], "start_step": 0, "end_step": 40}  # 4.0s < 5.0s for dispersal
    clip_probs = np.array([[0.05, 0.05, 0.05, 0.05, 0.80], [0.05, 0.05, 0.05, 0.05, 0.80]], dtype=np.float32)
    frame_probs = np.zeros((2, 60, 5), dtype=np.float32)
    frame_probs[:, :, 4] = 0.80
    member_probs = np.ones((2, 3), dtype=np.float32) * 0.9

    ev_ok = decode_video_group_events(clip10, [prop_ok], clip_probs[:1], frame_probs[:1], member_probs[:1], enforce_rules=True)
    assert len(ev_ok) == 1
    assert ev_ok[0]["behavior"] == "dispersion"
    assert ev_ok[0]["mouse_ids"] == [10, 20, 30]
    assert ev_ok[0]["metrics"]["final_mean_sep_cm"] > 5.0

    ev_short = decode_video_group_events(clip10, [prop_short], clip_probs[1:], frame_probs[1:], member_probs[1:], enforce_rules=True)
    assert len(ev_short) == 0


def test_temporal_containment_cross_class_nms_and_same_class_dedup() -> None:
    def _ev(behavior: str, mice: list[int], st: float, en: float, conf: float) -> dict:
        return {
            "mouse_ids": mice,
            "behavior": behavior,
            "start_time": st,
            "end_time": en,
            "duration_s": en - st,
            "confidence": conf,
        }

    # 1. Cross-class containment: shorter huddle/synchrony/aggregation inside 12s dispersion
    #    (t_contain = 1.0 >= 0.75, ov_coef = 1.0 >= 0.65) -> all 3 contained sub-events suppressed
    events = [
        _ev("dispersion", [1, 2, 3, 4], 0.0, 12.0, 0.82),
        _ev("huddle", [1, 2, 3], 1.0, 6.0, 0.91),       # higher conf, yet contained inside longer dispersion
        _ev("synchrony", [1, 2, 3], 3.0, 7.5, 0.78),
        _ev("aggregation", [2, 3, 4], 6.0, 10.5, 0.75),
        # Disjoint subgroup -> must NOT be suppressed (ov_coef = 0.0 < 0.65)
        _ev("huddle", [10, 11, 12], 1.5, 7.0, 0.80),
        # Non-contained overlapping event on same mice (overlap 2.0 / 6.0 = 0.33 < 0.75) -> preserved
        _ev("synchrony", [1, 2, 3], 10.0, 16.0, 0.85),
    ]
    kept = _nms_events(events)
    kept_tags = [(e["behavior"], tuple(e["mouse_ids"]), e["start_time"]) for e in kept]
    assert ("dispersion", (1, 2, 3, 4), 0.0) in kept_tags
    assert ("huddle", (10, 11, 12), 1.5) in kept_tags
    assert ("synchrony", (1, 2, 3), 10.0) in kept_tags
    assert len(kept) == 3

    # 2. Same-class t_contain >= 0.70 & ov_coef >= 0.50 dedup even when t_iou < 0.30
    #    [0.0, 20.0] vs [4.0, 9.0]: t_iou = 5/20 = 0.25 < 0.30, t_contain_min = 1.0 >= 0.70, ov_coef = 2/4 = 0.50
    same_cls = [
        _ev("huddle", [1, 2, 3, 4], 0.0, 20.0, 0.88),
        _ev("huddle", [1, 2, 5, 6], 4.0, 9.0, 0.74),
    ]
    kept_same = _nms_events(same_cls)
    assert len(kept_same) == 1
    assert kept_same[0]["start_time"] == 0.0 and kept_same[0]["end_time"] == 20.0

    # Disjoint/below-0.50 ov_coef same-class ([1,2,3,4,5] vs [1,6,7,8,9] -> ov_coef = 0.20) is preserved
    kept_diff = _nms_events([
        _ev("huddle", [1, 2, 3, 4, 5], 0.0, 20.0, 0.88),
        _ev("huddle", [1, 6, 7, 8, 9], 4.0, 9.0, 0.74),
    ])
    assert len(kept_diff) == 2


def test_train_calibrated_physical_gates() -> None:
    bounds = calibrate_physics_bounds({
        "per_class": {
            "aggregation": {
                "delta_sep_cm": {"p95": -5.44},
                "sep_ratio": {"p95": 0.605},
                "final_mean_sep_cm": {"p95": 9.63},
            },
            "huddle": {
                "final_mean_sep_cm": {"p95": 9.60},
                "delta_sep_cm": {"p95": 2.99},
                "net_centroid_disp_bl": {"p95": 1.34},
            },
            "synchrony": {
                "mean_velocity_alignment": {"p05": 0.579},
                "net_centroid_disp_bl": {"p05": 4.676},
                "path_straightness": {"p05": 0.784},
                "pair_disp_cos": {"p05": 0.650},
                "sync_frac": {"p05": 0.374},
                "mean_speed_bl_s": {"p05": 1.663},
                "delta_sep_cm": {"p95": -6.374},
                "sep_ratio": {"p95": 0.669},
            },
            "dispersion": {
                "delta_sep_cm": {"p05": 6.954},
                "sep_ratio": {"p05": 1.343},
            },
        }
    })
    assert bounds["synchrony"]["min_net_centroid_disp_bl"] >= 3.4
    assert bounds["synchrony"]["min_alignment"] >= 0.50
    assert bounds["synchrony"]["min_pair_disp_cos"] >= 0.48
    assert bounds["synchrony"]["min_sync_frac"] >= 0.38
    assert bounds["synchrony"]["min_mean_speed_bl_s"] >= 0.65
    assert bounds["synchrony"]["max_delta_sep_cm"] == 4.0
    assert bounds["synchrony"]["max_sep_ratio"] == 1.30
    assert bounds["dispersion"]["min_final_mean_sep_cm"] == 5.0

    # Verify compute_physical_metrics computes pair_disp_cos and Train stats JSON (when present) exposes it
    stats_path = Path("runs/group_v2/cache/train_physics_stats.json")
    if stats_path.is_file():
        stats_data = json.loads(stats_path.read_text(encoding="utf-8"))
        assert "pair_disp_cos" in stats_data["metric_names"]
        assert "pair_disp_cos" in stats_data["per_class"]["synchrony"]
        loaded_bounds = load_physics_bounds(stats_path)
        assert loaded_bounds["synchrony"]["max_delta_sep_cm"] == 4.0
        assert loaded_bounds["synchrony"]["max_sep_ratio"] == 1.30

    # 1. Genuine synchrony (4.0s directed co-movement, ~6 BL travel) passes
    t_syn = 40
    c_syn = np.zeros((3, t_syn, 2), dtype=np.float32)
    for i in range(3):
        c_syn[i, :, 0] = np.linspace(0.0, 6.0, t_syn)
        c_syn[i, :, 1] = 0.6 * i
    clip_syn = _make_clip10(c_syn)
    syn_metrics = compute_physical_metrics(clip_syn, [0, 1, 2], 0, t_syn)
    assert syn_metrics["pair_disp_cos"] > 0.99
    prop_syn = [{"member_indices": [0, 1, 2], "start_step": 0, "end_step": t_syn}]
    cp_syn = np.array([[0.05, 0.05, 0.05, 0.80, 0.05]], dtype=np.float32)
    fp_syn = np.zeros((1, t_syn, 5), dtype=np.float32)
    fp_syn[:, :, 3] = 0.80
    mp_syn = np.ones((1, 3), dtype=np.float32) * 0.95
    ev_syn = decode_video_group_events(
        clip_syn, prop_syn, cp_syn, fp_syn, mp_syn, enforce_rules=True, physics_bounds=bounds
    )
    assert len(ev_syn) == 1 and ev_syn[0]["behavior"] == "synchrony"

    # 1b. Non-dispersal gate on synchrony: co-moving drift with delta_sep_cm > 4.0 & sep_ratio > 1.30 is rejected
    c_syn_disp = c_syn.copy()
    c_syn_disp[0, :, 1] -= np.linspace(0.0, 2.0, t_syn)
    c_syn_disp[2, :, 1] += np.linspace(0.0, 2.0, t_syn)
    disp_syn_m = compute_physical_metrics(_make_clip10(c_syn_disp), [0, 1, 2], 0, t_syn)
    assert disp_syn_m["delta_sep_cm"] > 4.0 and disp_syn_m["sep_ratio"] > 1.30
    ev_syn_disp = decode_video_group_events(
        _make_clip10(c_syn_disp), prop_syn, cp_syn, fp_syn, mp_syn, enforce_rules=True, physics_bounds=bounds
    )
    assert len(ev_syn_disp) == 0

    # 2. Oscillating in-place group (high speed/alignment per step, ~0 net travel) fails synchrony gate
    c_osc = np.zeros((3, t_syn, 2), dtype=np.float32)
    x_osc = 1.5 * np.sin(np.linspace(0.0, 2.0 * np.pi, t_syn))
    for i in range(3):
        c_osc[i, :, 0] = x_osc
        c_osc[i, :, 1] = 0.6 * i
    ev_osc = decode_video_group_events(
        _make_clip10(c_osc), prop_syn, cp_syn, fp_syn, mp_syn, enforce_rules=True, physics_bounds=bounds
    )
    assert len(ev_osc) == 0

    # 3. Dispersion with <= 5cm final separation fails, > 5cm with positive expansion passes
    t_disp = 60
    angles = np.array([0.0, 2.094, 4.188], dtype=np.float32)
    c_small = np.zeros((3, t_disp, 2), dtype=np.float32)
    for i in range(3):
        r = np.linspace(0.1, 0.45, t_disp)  # final pair dist < 0.8 BL (< 4 cm < 5 cm)
        c_small[i, :, 0] = r * np.cos(angles[i])
        c_small[i, :, 1] = r * np.sin(angles[i])
    prop_disp = [{"member_indices": [0, 1, 2], "start_step": 0, "end_step": t_disp}]
    cp_disp = np.array([[0.05, 0.05, 0.05, 0.05, 0.80]], dtype=np.float32)
    fp_disp = np.zeros((1, t_disp, 5), dtype=np.float32)
    fp_disp[:, :, 4] = 0.80
    ev_disp_small = decode_video_group_events(
        _make_clip10(c_small), prop_disp, cp_disp, fp_disp, mp_syn, enforce_rules=True, physics_bounds=bounds
    )
    assert len(ev_disp_small) == 0

    # 4. Wide non-expanding group (delta_sep_cm <= 0) fails dispersion gate
    c_flat = np.zeros((3, t_disp, 2), dtype=np.float32)
    for i in range(3):
        c_flat[i, :, 0] = 2.0 * np.cos(angles[i])
        c_flat[i, :, 1] = 2.0 * np.sin(angles[i])
    ev_disp_flat = decode_video_group_events(
        _make_clip10(c_flat), prop_disp, cp_disp, fp_disp, mp_syn, enforce_rules=True, physics_bounds=bounds
    )
    assert len(ev_disp_flat) == 0

    # 5. Huddle: compact stationary passes; fast centroid travel (> max_net_centroid_disp_bl) fails
    c_hud = np.zeros((3, t_disp, 2), dtype=np.float32)
    for i in range(3):
        c_hud[i, :, 0] = 0.4 * np.cos(angles[i])
        c_hud[i, :, 1] = 0.4 * np.sin(angles[i])
    cp_hud = np.array([[0.05, 0.05, 0.80, 0.05, 0.05]], dtype=np.float32)
    fp_hud = np.zeros((1, t_disp, 5), dtype=np.float32)
    fp_hud[:, :, 2] = 0.80
    ev_hud_ok = decode_video_group_events(
        _make_clip10(c_hud), prop_disp, cp_hud, fp_hud, mp_syn, enforce_rules=True, physics_bounds=bounds
    )
    assert len(ev_hud_ok) == 1 and ev_hud_ok[0]["behavior"] == "huddle"
    c_hud_drift = c_hud.copy()
    c_hud_drift[..., 0] += np.linspace(0.0, 4.0, t_disp)[None, :]  # > 2.016 BL drift
    ev_hud_fail = decode_video_group_events(
        _make_clip10(c_hud_drift), prop_disp, cp_hud, fp_hud, mp_syn, enforce_rules=True, physics_bounds=bounds
    )
    assert len(ev_hud_fail) == 0

    # 6. Aggregation: converging passes; diverging fails
    c_agg = np.zeros((3, t_syn, 2), dtype=np.float32)
    for i in range(3):
        r = np.linspace(2.5, 0.5, t_syn)
        c_agg[i, :, 0] = r * np.cos(angles[i])
        c_agg[i, :, 1] = r * np.sin(angles[i])
    cp_agg = np.array([[0.05, 0.80, 0.05, 0.05, 0.05]], dtype=np.float32)
    fp_agg = np.zeros((1, t_syn, 5), dtype=np.float32)
    fp_agg[:, :, 1] = 0.80
    ev_agg_ok = decode_video_group_events(
        _make_clip10(c_agg), prop_syn, cp_agg, fp_agg, mp_syn, enforce_rules=True, physics_bounds=bounds
    )
    assert len(ev_agg_ok) == 1 and ev_agg_ok[0]["behavior"] == "aggregation"
    ev_agg_div = decode_video_group_events(
        _make_clip10(c_agg[:, ::-1].copy()), prop_syn, cp_agg, fp_agg, mp_syn, enforce_rules=True, physics_bounds=bounds
    )
    assert len(ev_agg_div) == 0

    # 7. Second-best eligible class physical fallback:
    #    Converging trajectory with synchrony=0.60 (fails synchrony gate) and aggregation=0.45 (passes gate)
    cp_fallback = np.array([[0.05, 0.45, 0.05, 0.60, 0.05]], dtype=np.float32)
    fp_fallback = np.zeros((1, t_syn, 5), dtype=np.float32)
    fp_fallback[:, :, 1] = 0.45
    fp_fallback[:, :, 3] = 0.60
    ev_fb = decode_video_group_events(
        _make_clip10(c_agg),
        prop_syn,
        cp_fallback,
        fp_fallback,
        mp_syn,
        class_thresholds={"aggregation": 0.35, "huddle": 0.55, "synchrony": 0.50, "dispersion": 0.60},
        enforce_rules=True,
        physics_bounds=bounds,
    )
    assert len(ev_fb) == 1 and ev_fb[0]["behavior"] == "aggregation"


def test_stage1_proposal_dedup_and_synchrony_seeding() -> None:
    # 4 mice moving together -> deduplicated canonical subgroup; 3 stationary far mice -> no proposal
    t_steps = 40
    c = np.zeros((4, t_steps, 2), dtype=np.float32)
    for i in range(4):
        c[i, :, 0] = np.linspace(0.0, 5.0, t_steps)
        c[i, :, 1] = 0.6 * i
    props = propose_window_subgroups(_make_clip10(c), 0, t_steps)
    assert len(props) == 1
    assert props[0] == [0, 1, 2, 3]

    # Expanding-pair Dispersal seeding: starts at ~3.1 BL (> 2.6 BL) and expands to ~5.5 BL
    # Also verify generate_video_proposals keeps the full-clip (0, t_exp) window when t_exp <= 240
    t_exp = 150
    angles = np.array([0.0, 2.094, 4.188], dtype=np.float32)
    c_exp = np.zeros((3, t_exp, 2), dtype=np.float32)
    for i in range(3):
        r = np.linspace(1.8, 3.2, t_exp)
        c_exp[i, :, 0] = r * np.cos(angles[i])
        c_exp[i, :, 1] = r * np.sin(angles[i])
    clip_exp = _make_clip10(c_exp)
    props_exp = propose_window_subgroups(clip_exp, 0, t_exp)
    assert [0, 1, 2] in props_exp
    full_props = generate_video_proposals(clip_exp)
    assert any(p["start_step"] == 0 and p["end_step"] == t_exp and p["member_indices"] == [0, 1, 2] for p in full_props)

    # Stationary far-apart mice (> 8.5 BL) should yield zero proposals
    c_stat = np.zeros((3, t_steps, 2), dtype=np.float32)
    c_stat[0, :, 0] = 0.0
    c_stat[1, :, 0] = 12.0
    c_stat[2, :, 1] = 12.0
    assert propose_window_subgroups(_make_clip10(c_stat), 0, t_steps) == []


def test_scale_cols_match_physical_coordinate_scaling() -> None:
    from mouse_behavior.group_train import _EDGE_SCALE_COLS, _HYPER_SCALE_COLS, _NODE_SCALE_COLS

    s0 = _synthetic_sample(k=4, t=40, seed=5)
    scale = 1.1
    s1 = dict(s0)
    s1["center_xy"] = s0["center_xy"] * scale
    s1["velocity_xy"] = s0["velocity_xy"] * scale
    s1["kps_xy"] = s0["kps_xy"] * scale
    s1["torso_ratio"] = s0["torso_ratio"] * scale

    f0 = extract_subgroup_tensors(s0)
    f1 = extract_subgroup_tensors(s1)
    # Scale-linear columns should closely track scale factor
    for name, cols in (
        ("node_feats", _NODE_SCALE_COLS),
        ("edge_feats", _EDGE_SCALE_COLS),
        ("hyper_feats", _HYPER_SCALE_COLS),
    ):
        for col in cols:
            a0 = f0[name][..., col]
            a1 = f1[name][..., col]
            mask = np.abs(a0) > 0.25
            if mask.any():
                ratio = float(np.median(np.abs(a1[mask]) / np.abs(a0[mask])))
                assert abs(ratio - scale) < 0.05, f"{name} col {col} ratio={ratio}"
