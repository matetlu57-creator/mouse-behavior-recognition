"""Unit tests for V3-SOTA features, overlap weighting, ROI affine alignment, losses, and temporal models."""
from __future__ import annotations

import math

import numpy as np
import torch

from mouse_behavior.data import collate_clips
from mouse_behavior.engine import make_model
from mouse_behavior.features_v3 import (
    FEATURE_DIM_V3,
    augment_features_v3_fast,
    build_anchor_roi_batch_gpu,
    compute_clip_scale_and_social_v3,
    compute_train_overlap_weights,
    compute_wall_context_v3,
    extract_features_v3,
    smooth_heading_circular,
    stitch_same_domain_samples,
)
from mouse_behavior.losses_v3 import (
    masked_asl_bce_loss,
    masked_aux_10class_loss,
    masked_binary_kd_loss,
    masked_soft_3way_loss,
    masked_soft_dice_loss,
    masked_truncated_mse_loss,
)
from mouse_behavior.models.v3 import DINOv2MaskDiffEncoder, pool_dinov2_zone_tokens


def _synthetic_pose_clip(n: int = 2, t: int = 40, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    ts = np.arange(t, dtype=np.float32) / 30.0
    xy = np.zeros((n, t, 7, 2), dtype=np.float32)
    base_pts = np.array(
        [
            [0.06, 0.0],
            [0.04, -0.015],
            [0.04, 0.015],
            [0.025, 0.0],
            [-0.015, -0.02],
            [-0.015, 0.02],
            [-0.025, 0.0],
        ],
        dtype=np.float32,
    )
    for mi in range(n):
        c0 = np.array([0.35 + 0.15 * mi, 0.45], dtype=np.float32)
        for ti in range(t):
            ang = 0.3 * ti / max(t, 1) + 0.5 * mi
            rmat = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float32)
            xy[mi, ti] = c0 + np.array([0.002 * ti, 0.001 * np.sin(ti * 0.4)]) + base_pts @ rmat.T
            xy[mi, ti, 0, 1] += 0.003 * np.sin(ti * 1.1)
    xy += rng.normal(0.0, 0.0005, size=xy.shape).astype(np.float32)
    conf = np.full((n, t, 7), 0.9, dtype=np.float32)
    pm = np.ones((n, t, 7), dtype=bool)
    obs = np.ones((n, t), dtype=bool)
    obs[0, 18:22] = False
    pm[0, 18:22] = False
    xy[0, 18:22] = 0.0
    boxes_norm = np.zeros((n, t, 4), dtype=np.float32)
    boxes_norm[..., 0] = xy[..., 0].min(axis=-1) - 0.02
    boxes_norm[..., 1] = xy[..., 1].min(axis=-1) - 0.02
    boxes_norm[..., 2] = xy[..., 0].max(axis=-1) + 0.02
    boxes_norm[..., 3] = xy[..., 1].max(axis=-1) + 0.02
    vis_raw = np.zeros((n, t, 8), dtype=np.float32)
    vis_raw[:, 1:, :7] = 0.35
    vis_raw[:, 1:, 7] = 1.0
    vis_raw[~obs] = 0.0
    return {
        "xy": xy,
        "conf": conf,
        "pm": pm,
        "obs": obs,
        "boxes_norm": boxes_norm,
        "ts": ts,
        "vis_raw": vis_raw,
    }


def test_v3_features_mirror_and_bug_fixes() -> None:
    d = _synthetic_pose_clip(n=2, t=40)
    cs, soc, dir_raw = compute_clip_scale_and_social_v3(d["xy"], d["pm"], d["obs"], d["boxes_norm"], d["ts"])
    wall = compute_wall_context_v3(d["xy"], d["pm"], d["obs"], d["boxes_norm"], cs, (1.0, 0.5625))
    feats = extract_features_v3(
        d["xy"],
        d["conf"],
        d["pm"],
        d["obs"],
        d["boxes_norm"],
        d["ts"],
        clip_scale=cs,
        social_context=soc,
        directed_raw=dir_raw,
        wall_context=wall,
        visual_raw=d["vis_raw"],
        frame_bounds_norm=(1.0, 0.5625),
    )
    assert feats.shape == (2, 40, FEATURE_DIM_V3)
    assert FEATURE_DIM_V3 == 117
    assert np.isfinite(feats).all()

    # Exact raw horizontal mirror x -> 1 - x vs fast feature mirror
    xy_m = d["xy"].copy()
    xy_m[..., 0] = np.where(d["pm"], 1.0 - xy_m[..., 0], 0.0)
    boxes_m = d["boxes_norm"].copy()
    boxes_m[..., 0] = 1.0 - d["boxes_norm"][..., 2]
    boxes_m[..., 2] = 1.0 - d["boxes_norm"][..., 0]
    from mouse_behavior.features_v2 import LEFT_RIGHT_SWAP

    swap = np.array(LEFT_RIGHT_SWAP, dtype=np.int64)
    xy_m = xy_m[:, :, swap, :]
    conf_m = d["conf"][:, :, swap]
    pm_m = d["pm"][:, :, swap]
    cs_m, soc_m, dir_m = compute_clip_scale_and_social_v3(xy_m, pm_m, d["obs"], boxes_m, d["ts"])
    wall_m = compute_wall_context_v3(xy_m, pm_m, d["obs"], boxes_m, cs_m, (1.0, 0.5625))
    feats_raw_m = extract_features_v3(
        xy_m,
        conf_m,
        pm_m,
        d["obs"],
        boxes_m,
        d["ts"],
        clip_scale=cs_m,
        social_context=soc_m,
        directed_raw=dir_m,
        wall_context=wall_m,
        visual_raw=d["vis_raw"],
        frame_bounds_norm=(1.0, 0.5625),
    )

    sample = {
        "features": torch.from_numpy(feats),
        "observation_mask": torch.from_numpy(d["obs"]),
        "time": torch.from_numpy(d["ts"]),
        "frame_targets": torch.zeros((2, 40, 2), dtype=torch.float32),
        "frame_known": torch.ones((2, 40, 2), dtype=torch.bool),
    }
    fast_m = augment_features_v3_fast(
        sample,
        np.random.default_rng(1),
        {"aug_prob": 1.0, "mirror_prob": 1.0, "speed_prob": 0.0, "scale_jitter_range": [1.0, 1.0], "noise_std": 0.0, "burst_drop_prob": 0.0},
    )
    f_fast = fast_m["features"].numpy()
    np.testing.assert_allclose(f_fast[:, :, list(range(0, 89)) + list(range(100, 117))], feats_raw_m[:, :, list(range(0, 89)) + list(range(100, 117))], atol=1e-4)
    np.testing.assert_allclose(f_fast[:, :, 99], feats_raw_m[:, :, 99], atol=1e-3)

    # Verify V2 bug fixes: frame-0 masked velocities stay 0 under noise, and vis_smooth (97,98) at frame 0 stays intact
    assert feats[1, 0, 97] > 0.0  # w=9 window covers frames 1..4 so frame 0 has non-zero vis_head_w9
    noisy = augment_features_v3_fast(
        sample,
        np.random.default_rng(2),
        {"aug_prob": 1.0, "mirror_prob": 0.0, "speed_prob": 0.0, "scale_jitter_range": [1.0, 1.0], "noise_std": 0.05, "burst_drop_prob": 0.0},
    )
    fn = noisy["features"].numpy()
    assert np.all(fn[:, 0, 28:42] == 0.0)  # frame 0 masked ego_deriv must stay 0!
    assert np.all(fn[0, 22, 28:42] == 0.0)  # first frame after gap must stay 0!
    assert fn[1, 0, 97] > 0.0  # vis_head_w9 at frame 0 NOT wiped to 0!


def test_overlap_weights_and_stitch() -> None:
    s1 = {
        "sample_id": "pos1",
        "session_id": "S1",
        "source_video": "v.mp4",
        "source_start_frame": 100,
        "ids": [7],
        "source_behavior_idx": 6,
        "features": torch.ones((1, 10, FEATURE_DIM_V3)),
        "observation_mask": torch.ones((1, 10), dtype=torch.bool),
        "time": torch.arange(10, dtype=torch.float32) / 30.0,
        "frame_targets": torch.tensor([[[0.0, 1.0]] * 10], dtype=torch.float32),
        "frame_known": torch.ones((1, 10, 2), dtype=torch.bool),
    }
    s2 = {
        "sample_id": "neg_overlap",
        "session_id": "S1",
        "source_video": "v.mp4",
        "source_start_frame": 105,
        "ids": [7],
        "source_behavior_idx": 9,
        "features": torch.ones((1, 8, FEATURE_DIM_V3)),
        "observation_mask": torch.ones((1, 8), dtype=torch.bool),
        "time": torch.arange(8, dtype=torch.float32) / 30.0,
        "frame_targets": torch.zeros((1, 8, 2), dtype=torch.float32),
        "frame_known": torch.ones((1, 8, 2), dtype=torch.bool),
    }
    stats = compute_train_overlap_weights([s1, s2])
    assert stats["masked_contradiction_entries"] == 10  # 5 overlapping frames * 2 samples
    assert not bool(s1["frame_known"][0, 5:10, 1].any())
    assert bool(s1["frame_known"][0, 0:5, 1].all())
    assert not bool(s2["frame_known"][0, 0:5, 1].any())
    assert bool(s2["frame_known"][0, 5:8, 1].all())

    stitched = stitch_same_domain_samples([s1, s2], np.random.default_rng(0), max_total_frames=100)
    assert stitched["features"].shape == (1, 18, FEATURE_DIM_V3)
    assert stitched["source_behavior_frame_ids"].shape == (1, 18)

    # Verify stitched + vis_features_mirror + variable_crop + speed_stretch + mirror collates cleanly
    s_long = {
        "sample_id": "s_long",
        "session_id": "S1",
        "ids": [7],
        "source_behavior_idx": 3,
        "features": torch.ones((1, 20, FEATURE_DIM_V3)),
        "observation_mask": torch.ones((1, 20), dtype=torch.bool),
        "time": torch.arange(20, dtype=torch.float32) / 30.0,
        "frame_targets": torch.zeros((1, 20, 2), dtype=torch.float32),
        "frame_known": torch.ones((1, 20, 2), dtype=torch.bool),
        "clip_targets": torch.zeros((1, 2), dtype=torch.float32),
        "clip_known": torch.ones((1, 2), dtype=torch.bool),
        "animal_mask": torch.ones((1,), dtype=torch.bool),
        "vis_features": torch.ones((1, 20, 8)),
        "vis_features_mirror": torch.full((1, 20, 8), 2.0),
        "group_target": {"members": torch.zeros((1, 1), dtype=torch.float32), "member_mask": torch.zeros((1, 1), dtype=torch.bool)},
        "granularity": "frame",
        "ignored_behaviors": [],
        "anchor_frame": 0,
    }
    s_st = stitch_same_domain_samples([s_long, dict(s_long, source_behavior_idx=5)], np.random.default_rng(1), max_total_frames=60)
    aug_st = augment_features_v3_fast(
        s_st,
        np.random.default_rng(2),
        {"aug_prob": 1.0, "mirror_prob": 1.0, "speed_prob": 1.0, "speed_range": [0.88, 0.92], "var_crop_prob": 1.0, "noise_std": 0.0, "burst_drop_prob": 0.0},
        variable_crop_range=(24, 30),
    )
    assert aug_st["vis_features"].shape[1] == aug_st["features"].shape[1]
    assert aug_st["source_behavior_frame_ids"].shape[1] == aug_st["features"].shape[1]
    batch = collate_clips([aug_st])
    assert batch["aux10_targets"].shape[2] == aug_st["features"].shape[1]
    no_xy = {k: v for k, v in aug_st.items() if k not in ("xy", "confidence", "point_mask")}
    b_no_xy = collate_clips([no_xy])
    assert b_no_xy["features"].shape == batch["features"].shape
    # Multi-mouse (n=3) with single-track visual embedding safety guard
    s_multi = dict(s_long, features=torch.ones((3, 20, FEATURE_DIM_V3)), observation_mask=torch.ones((3, 20), dtype=torch.bool), frame_targets=torch.zeros((3, 20, 2)), frame_known=torch.ones((3, 20, 2), dtype=torch.bool), clip_targets=torch.zeros((3, 2)), clip_known=torch.ones((3, 2), dtype=torch.bool), animal_mask=torch.ones((3,), dtype=torch.bool))
    aug_multi = augment_features_v3_fast(s_multi, np.random.default_rng(3), {"aug_prob": 1.0, "mirror_prob": 1.0, "speed_prob": 0.0, "noise_std": 0.0, "burst_drop_prob": 0.0})
    assert aug_multi["vis_features"].shape == (3, 20, 8)


def test_gpu_roi_warp_and_head_up_alignment() -> None:
    t, h, w = 8, 96, 96
    gray = torch.zeros((t, h, w), dtype=torch.float32)
    kp = torch.zeros((t, 7, 2), dtype=torch.float32)
    km = torch.ones((t, 7), dtype=torch.bool)
    obs = torch.ones((t,), dtype=torch.bool)
    obs[6] = False
    angles = [0.0, math.pi / 4.0, math.pi / 2.0, -math.pi * 0.75]
    theta = torch.zeros((t,), dtype=torch.float32)
    for idx, ang in enumerate(angles):
        theta[idx] = ang
        nx = 0.35 * math.cos(ang)
        ny = 0.35 * math.sin(ang)
        kp[idx, 0, 0] = nx
        kp[idx, 0, 1] = ny
        px = int(round((nx + 1.0) * 0.5 * (w - 1)))
        py = int(round((ny + 1.0) * 0.5 * (h - 1)))
        gray[idx, max(0, py - 2) : py + 3, max(0, px - 2) : px + 3] = 1.0

    _ = smooth_heading_circular(theta.numpy(), obs.numpy(), 5)
    roi = build_anchor_roi_batch_gpu(
        gray, kp, km, theta, obs, torch.tensor([0, 1, 2, 3, 6]), fov_scale_ratio=0.7, out_size=64
    )
    assert roi.shape == (5, 4, 64, 64)
    assert bool((roi[4] == 0.0).all())  # unobserved frame zeroed strictly
    # Nose dot must warp to top center (y < 24, x near 32) and align with Gaussian mask peak!
    for k in range(4):
        img_peak = int(roi[k, 0].argmax().item())
        iy, ix = divmod(img_peak, 64)
        mask_peak = int(roi[k, 3].argmax().item())
        my, mx = divmod(mask_peak, 64)
        assert iy < 22 and my < 22
        assert abs(ix - mx) <= 4 and abs(iy - my) <= 4


def test_v3_models_padding_invariance_and_losses() -> None:
    b, n, t_short, t_long = 2, 2, 48, 200
    x_short = torch.randn((b, n, t_short, FEATURE_DIM_V3))
    v_short = torch.randn((b, n, t_short, 48))
    m_short = torch.ones((b, n, t_short), dtype=torch.bool)
    m_short[1, 1, :] = False  # completely unobserved track slot

    x_pad = torch.zeros((b, n, t_long, FEATURE_DIM_V3))
    v_pad = torch.zeros((b, n, t_long, 48))
    m_pad = torch.zeros((b, n, t_long), dtype=torch.bool)
    x_pad[:, :, :t_short] = x_short
    v_pad[:, :, :t_short] = v_short
    m_pad[:, :, :t_short] = m_short

    for name in ("local_conformer_v3", "mstcn2_v3", "bigru_conv_v3"):
        cfg = {
            "task": "individual",
            "data": {"feature_version": "v3"},
            "model": {"name": name, "vis_dim": 48, "d_model": 64, "dropout": 0.0},
        }
        if name == "local_conformer_v3":
            cfg["model"]["drop_path"] = 0.0
            cfg["model"]["block_size"] = 32
        model = make_model(cfg).eval()
        with torch.no_grad():
            o1 = model(x_short, m_short, vis_features=v_short)
            o2 = model(x_pad, m_pad, vis_features=v_pad)
        assert o1.shape == (b, n, t_short, 2)
        assert torch.all(o2[:, :, t_short:] == 0.0)
        assert torch.all(o1[1, 1] == 0.0)
        torch.testing.assert_close(o1, o2[:, :, :t_short], atol=1e-4, rtol=1e-4)

        model.train(True)
        aux_out = model(x_pad, m_pad, vis_features=v_pad, return_aux=True)
        assert set(["logits", "aux10_logits", "aux3_logits", "hidden"]).issubset(aux_out.keys())
        y = (torch.rand((b, n, t_long, 2)) > 0.7).float()
        k = m_pad.unsqueeze(-1).expand_as(y)
        fw = torch.ones_like(y)
        l_asl, cnt = masked_asl_bce_loss(aux_out["logits"], y, k, sample_weight=fw)
        l_dice = masked_soft_dice_loss(aux_out["logits"], y, k, sample_weight=fw)
        l_tmse = masked_truncated_mse_loss(aux_out["logits"], m_pad)
        aux10_y = torch.where(m_pad, torch.zeros((b, n, t_long), dtype=torch.long), -1)
        l_a10 = masked_aux_10class_loss(aux_out["aux10_logits"], aux10_y, m_pad)
        l_a3 = masked_soft_3way_loss(aux_out["aux3_logits"], y, k, m_pad)
        l_kd = masked_binary_kd_loss(aux_out["logits"], aux_out["logits"].detach().sigmoid(), k)
        tot = l_asl + 0.25 * l_dice + 0.15 * l_tmse + 0.3 * l_a10 + 0.15 * l_a3 + 0.5 * l_kd
        assert cnt > 0 and torch.isfinite(tot)
        tot.backward()

    # Check pool_dinov2_zone_tokens + DINOv2MaskDiffEncoder encode_from_cached
    ptok = torch.randn((4, 100, 384))
    ctok = torch.randn((4, 384))
    tmask = torch.rand((4, 1, 140, 140))
    pooled = pool_dinov2_zone_tokens(ptok, ctok, tmask)
    assert pooled.shape == (4, 1536)
    enc = DINOv2MaskDiffEncoder(dinov2_backbone=None, dino_dim=384, diff_out_dim=64, out_dim=128)
    v_emb = enc.encode_from_cached(pooled, torch.randn((4, 3, 140, 140)))
    assert v_emb.shape == (4, 128)


def test_collate_optional_v3_keys() -> None:
    s1 = {
        "xy": torch.zeros((1, 6, 7, 2)),
        "confidence": torch.ones((1, 6, 7)),
        "point_mask": torch.ones((1, 6, 7), dtype=torch.bool),
        "observation_mask": torch.ones((1, 6), dtype=torch.bool),
        "features": torch.randn((1, 6, FEATURE_DIM_V3)),
        "time": torch.arange(6, dtype=torch.float32) / 30.0,
        "animal_mask": torch.ones((1,), dtype=torch.bool),
        "frame_targets": torch.zeros((1, 6, 2)),
        "frame_known": torch.ones((1, 6, 2), dtype=torch.bool),
        "clip_targets": torch.zeros((1, 2)),
        "clip_known": torch.ones((1, 2), dtype=torch.bool),
        "group_target": {
            "members": torch.empty((0, 1)),
            "member_mask": torch.empty((0, 1), dtype=torch.bool),
            "behaviors": torch.empty((0, 4)),
            "behavior_mask": torch.empty((0, 4), dtype=torch.bool),
        },
        "granularity": "event_span",
        "sample_id": "a",
        "ids": [1],
        "ignored_behaviors": [],
        "anchor_frame": 3,
        "frame_weight": torch.full((1, 6, 2), 0.5),
        "vis_features": torch.randn((1, 6, 128)),
        "source_behavior_idx": 3,
    }
    b = collate_clips([s1])
    assert b["frame_weight"].shape == (1, 1, 6, 2)
    assert b["vis_features"].shape == (1, 1, 6, 128)
    assert b["aux10_targets"].shape == (1, 1, 6)
    assert int(b["aux10_targets"][0, 0, 0]) == 3
