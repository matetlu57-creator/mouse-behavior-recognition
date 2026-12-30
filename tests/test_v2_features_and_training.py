"""Tests for V2-Full 99-dim multimodal features, augmentation, losses, models, and CLI."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mouse_behavior.cli import predict
from mouse_behavior.data import collate_clips, feature_dim_for_version, load_clip
from mouse_behavior.engine import (
    compute_individual_loss,
    feature_dim_for_config,
    load_checkpoint,
    make_model,
    run_model,
)
from mouse_behavior.features_v2 import (
    FEATURE_DIM_V2,
    LEFT_RIGHT_SWAP,
    augment_features_v2_fast,
    augment_sample_v2,
    compute_clip_scale_and_social,
    compute_wall_context,
    decode_hysteresis_events,
    extract_features_v2,
    extract_visual_motion_features,
    smooth_probabilities,
)
from mouse_behavior.losses import masked_focal_bce_with_logits, masked_temporal_tv_loss


EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "input_sample"


def _synthetic_pose(n: int = 2, t: int = 40):
    rng = np.random.default_rng(123)
    ts = np.arange(t, dtype=np.float32) / 30.0
    xy = np.zeros((n, t, 7, 2), dtype=np.float32)
    base_pose = np.array(
        [
            [0.030, 0.000],   # 0 nose
            [0.018, 0.009],   # 1 left_ear
            [0.018, -0.009],  # 2 right_ear
            [0.015, 0.000],   # 3 base_of_neck
            [-0.015, 0.012],  # 4 left_hip
            [-0.015, -0.012], # 5 right_hip
            [-0.025, 0.000],  # 6 base_of_tail
        ],
        dtype=np.float32,
    )
    for i in range(n):
        offset = np.array([0.3 + 0.25 * i, 0.4 + 0.1 * i], dtype=np.float32)
        drift = np.stack([0.001 * np.arange(t), 0.0005 * np.sin(np.arange(t) * 0.2)], axis=-1)
        xy[i] = offset[None, None, :] + drift[:, None, :] + base_pose[None, :, :]
        xy[i] += rng.normal(0.0, 0.0005, size=(t, 7, 2)).astype(np.float32)
    conf = np.full((n, t, 7), 0.9, dtype=np.float32)
    pm = np.ones((n, t, 7), dtype=bool)
    obs = np.ones((n, t), dtype=bool)
    obs[0, 15:19] = False
    pm[0, 15:19, :] = False
    xy[0, 15:19, :, :] = 0.0
    boxes = np.zeros((n, t, 4), dtype=np.float32)
    boxes[..., :2] = xy.min(axis=2) - 0.01
    boxes[..., 2:] = xy.max(axis=2) + 0.01
    return xy, conf, pm, obs, boxes, ts


def test_v2_features_shape_masking_rotation_and_scale_invariance():
    xy, conf, pm, obs, boxes, ts = _synthetic_pose()
    c_scale, social = compute_clip_scale_and_social(xy, pm, obs, boxes, ts)
    wall = compute_wall_context(xy, pm, obs, boxes, c_scale)
    feats = extract_features_v2(xy, conf, pm, obs, boxes, ts, clip_scale=c_scale, social_context=social, wall_context=wall)
    assert feats.shape == (2, 40, FEATURE_DIM_V2)
    assert np.isfinite(feats).all()
    assert np.all(feats[~obs] == 0.0)

    # Arbitrary 37-degree rotation invariance across all ego-pose/kinematic/micro/social/wall dims
    ang = 0.65
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
    xy_rot = xy @ rot.T + np.array([0.8, -0.4], dtype=np.float32)
    feats_rot = extract_features_v2(xy_rot, conf, pm, obs, boxes, ts, clip_scale=c_scale, social_context=social, wall_context=wall)
    keep_idx = [i for i in range(FEATURE_DIM_V2) if i != 68]
    assert np.allclose(feats[..., keep_idx], feats_rot[..., keep_idx], atol=5e-4)

    # Uniform scene scale invariance (e.g. 0.7x camera zoom)
    c_s2, soc2 = compute_clip_scale_and_social(xy * 0.7, pm, obs, boxes * 0.7, ts)
    feats_scaled = extract_features_v2(xy * 0.7, conf, pm, obs, boxes * 0.7, ts, clip_scale=c_s2, social_context=soc2, wall_context=wall)
    assert np.allclose(feats, feats_scaled, atol=1e-4)


def test_social_visual_and_load_clip_v2():
    xy, conf, pm, obs, boxes, ts = _synthetic_pose()
    _, social_far = compute_clip_scale_and_social(xy, pm, obs, boxes, ts)
    xy_near = xy.copy()
    xy_near[1, 5:10] = xy_near[0, 5:10] + np.array([-0.04, 0.0], dtype=np.float32)
    _, social_near = compute_clip_scale_and_social(xy_near, pm, obs, boxes, ts)
    assert social_near[0, 7, 3] > social_far[0, 7, 3]

    # Graceful fallback when video path missing
    vis_empty = extract_visual_motion_features(None, xy, pm, obs, boxes, 40)
    assert vis_empty.shape == (2, 40, 8) and np.all(vis_empty == 0.0)

    clip_v2 = load_clip(EXAMPLE_DIR, feature_version="v2")
    assert clip_v2.features.shape == (len(clip_v2.ids), clip_v2.n_frames, FEATURE_DIM_V2)
    assert np.isfinite(clip_v2.features).all()
    assert np.all(clip_v2.features[~clip_v2.observation_mask] == 0.0)
    # Real video visual_valid channel (dim 96 = 89 + 7) must be >0 on observed frames > 0
    assert float(clip_v2.features[2, 1:, 96].mean()) > 0.5
    assert feature_dim_for_version("v1") == 53
    assert feature_dim_for_version("v2") == FEATURE_DIM_V2


def test_augment_sample_v2_and_losses():
    xy, conf, pm, obs, boxes, ts = _synthetic_pose(n=1, t=80)
    clip_scale, social = compute_clip_scale_and_social(xy, pm, obs, boxes, ts)
    wall = compute_wall_context(xy, pm, obs, boxes, clip_scale)
    vis = np.zeros((1, 80, 8), dtype=np.float32)
    vis[:, 1:, 0:6] = 0.5
    vis[:, 1:, 7] = 1.0
    sample = {
        "xy": torch.from_numpy(xy),
        "confidence": torch.from_numpy(conf),
        "point_mask": torch.from_numpy(pm),
        "observation_mask": torch.from_numpy(obs),
        "boxes_norm": torch.from_numpy(boxes),
        "time": torch.from_numpy(ts),
        "clip_scale": float(clip_scale),
        "social_context": torch.from_numpy(social),
        "wall_context": torch.from_numpy(wall),
        "visual_raw": torch.from_numpy(vis),
        "frame_targets": torch.zeros((1, 80, 2), dtype=torch.float32),
        "frame_known": torch.ones((1, 80, 2), dtype=torch.bool),
    }
    sample["frame_targets"][0, 30:50, 0] = 1.0
    aug = augment_sample_v2(
        sample,
        np.random.default_rng(7),
        {
            "aug_prob": 1.0,
            "speed_prob": 1.0,
            "speed_range": [0.85, 0.85],
            "mirror_prob": 1.0,
            "rotate_prob": 1.0,
            "scale_jitter_range": [0.8, 1.2],
            "noise_std": 0.02,
            "kp_drop_prob": 0.05,
            "burst_drop_prob": 1.0,
        },
        train_crop_frames=40,
    )
    assert aug["features"].shape[-1] == FEATURE_DIM_V2
    assert aug["features"].shape[1] != 40  # stretched by 1/0.85
    assert torch.isfinite(aug["features"]).all()
    assert int((aug["point_mask"][aug["observation_mask"]].sum(dim=-1) == 0).sum()) == 0
    assert LEFT_RIGHT_SWAP[1] == 2 and LEFT_RIGHT_SWAP[4] == 5

    # Verify fast feature-level mirror matches exact raw pose mirror
    clean_feats = extract_features_v2(
        xy, conf, pm, obs, boxes, ts,
        clip_scale=clip_scale, social_context=social, wall_context=wall, visual_raw=vis,
    )
    sample_fast = dict(sample, features=torch.from_numpy(clean_feats))
    raw_mir = augment_sample_v2(
        sample, np.random.default_rng(1),
        {"aug_prob": 1.0, "speed_prob": 0.0, "mirror_prob": 1.0, "rotate_prob": 0.0, "scale_jitter_range": [1.0, 1.0], "noise_std": 0.0, "kp_drop_prob": 0.0, "burst_drop_prob": 0.0},
    )
    fast_mir = augment_features_v2_fast(
        sample_fast, np.random.default_rng(1),
        {"aug_prob": 1.0, "speed_prob": 0.0, "mirror_prob": 1.0, "scale_jitter_range": [1.0, 1.0], "feature_noise_std": 0.0, "burst_drop_prob": 0.0},
    )
    assert fast_mir["features"].shape == (1, 80, FEATURE_DIM_V2)
    assert torch.isfinite(fast_mir["features"]).all()
    assert torch.all(fast_mir["features"][~fast_mir["observation_mask"]] == 0.0)
    assert torch.allclose(raw_mir["features"][..., :89], fast_mir["features"][..., :89], atol=1e-4)
    fast_crop = augment_features_v2_fast(
        sample_fast, np.random.default_rng(2),
        {"aug_prob": 1.0, "speed_prob": 1.0, "speed_range": [0.9, 0.9], "mirror_prob": 0.5, "scale_jitter_range": [0.9, 1.1], "feature_noise_std": 0.01, "burst_drop_prob": 0.5},
        train_crop_frames=40,
    )
    fast_crop.update({"clip_targets": torch.zeros((1, 2)), "clip_known": torch.ones((1, 2), dtype=torch.bool),
                      "animal_mask": torch.ones(1, dtype=torch.bool),
                      "group_target": {"members": torch.empty((0, 1)), "member_mask": torch.empty((0, 1), dtype=torch.bool), "behaviors": torch.empty((0, 4)), "behavior_mask": torch.empty((0, 4), dtype=torch.bool), "complete": False, "sample_valid": True},
                      "granularity": "event_span", "sample_id": "fc", "ids": [1], "ignored_behaviors": [], "anchor_frame": 0})
    assert collate_clips([fast_crop])["features"].shape[2] == fast_crop["features"].shape[1]

    logits = torch.randn((2, 3, 20, 2), requires_grad=True)
    targets = torch.randint(0, 2, (2, 3, 20, 2)).float()
    mask = torch.ones_like(targets, dtype=torch.bool)
    mask[0, 1, 5:10] = False
    loss_f, cnt = masked_focal_bce_with_logits(
        logits, targets, mask, pos_weight=torch.tensor([2.0, 1.5]), gamma=1.5, label_smoothing=0.05
    )
    assert cnt > 0 and torch.isfinite(loss_f)
    tv = masked_temporal_tv_loss(logits, mask[..., 0])
    assert torch.isfinite(tv) and float(tv) >= 0.0
    (loss_f + 0.05 * tv).backward()


def test_hysteresis_and_v2_models_checkpoint_roundtrip_and_predict(tmp_path: Path):
    probs = np.array([[[0.7, 0.1], [0.4, 0.1], [0.6, 0.1], [0.6, 0.1], [0.6, 0.1], [0.0, 0.0], [0.7, 0.1], [0.6, 0.1]]], dtype=np.float32)
    valid = np.array([[True, True, True, True, True, False, True, True]], dtype=bool)
    sm = smooth_probabilities(probs, valid, 3)
    assert np.all(sm[0, 5] == 0.0)
    # With min_frames=3 and max_gap=1: first block (0..5) stays one event, missing frame 5 splits, second block (6..8) dropped as < 3 frames
    events = decode_hysteresis_events(
        probs, valid, np.arange(8) / 30.0, 30.0, [1], ("grooming", "rear_climb"), 0.55, 0.35, min_frames=3, max_gap=1
    )
    assert len(events) == 1 and events[0]["start_frame"] == 0 and events[0]["end_frame_exclusive"] == 5

    for cfg in (
        {"task": "individual", "data": {"feature_version": "v2", "max_mice": 16}, "time": {"context_frames": 125}, "model": {"name": "tcn", "hidden_dim": 32, "dilations": [1, 2, 4, 8, 16], "norm": "group", "activation": "gelu"}},
        {"task": "individual", "data": {"feature_version": "v2", "max_mice": 16}, "time": {"context_frames": 125}, "model": {"name": "multiscale_tcn", "hidden_dim": 32, "dilations": [1, 2, 4, 8, 16], "norm": "group", "activation": "gelu", "use_mlp_head": True}},
        {"task": "individual", "data": {"feature_version": "v2", "max_mice": 16}, "time": {"window_mode": "full_sequence"}, "model": {"name": "bilstm", "hidden_dim": 32, "num_layers": 2, "dropout": 0.2}},
        {"task": "individual", "data": {"feature_version": "v2", "max_mice": 16}, "time": {"window_mode": "full_sequence"}, "model": {"name": "transformer", "hidden_dim": 32, "num_heads": 4, "num_layers": 2, "dropout": 0.2}},
    ):
        assert feature_dim_for_config(cfg) == FEATURE_DIM_V2
        model = make_model(cfg)
        clip = load_clip(EXAMPLE_DIR, feature_version="v2")
        s = clip.tensors()
        s.update({"frame_targets": torch.zeros((len(clip.ids), clip.n_frames, 2)), "frame_known": torch.ones((len(clip.ids), clip.n_frames, 2), dtype=torch.bool),
                  "clip_targets": torch.zeros((len(clip.ids), 2)), "clip_known": torch.ones((len(clip.ids), 2), dtype=torch.bool),
                  "group_target": {"members": torch.empty((0, len(clip.ids))), "member_mask": torch.empty((0, len(clip.ids)), dtype=torch.bool), "behaviors": torch.empty((0, 4)), "behavior_mask": torch.empty((0, 4), dtype=torch.bool), "complete": False, "sample_valid": True},
                  "granularity": "event_span", "sample_id": "ex", "ids": clip.ids, "ignored_behaviors": [], "anchor_frame": 0})
        batch = collate_clips([s])
        out = run_model(model, batch, cfg)
        assert out.shape == (1, len(clip.ids), clip.n_frames, 2)
        model_ev = model.eval()
        with torch.no_grad():
            pad_feat = torch.cat([batch["features"], torch.zeros((1, len(clip.ids), 500, FEATURE_DIM_V2))], dim=2)
            pad_mask = torch.cat([batch["observation_mask"], torch.zeros((1, len(clip.ids), 500), dtype=torch.bool)], dim=2)
            y_orig = model_ev(batch["features"], batch["observation_mask"])
            y_pad = model_ev(pad_feat, pad_mask)[:, :, : clip.n_frames, :]
            assert torch.allclose(y_orig, y_pad, atol=1e-5)
        model.train()
        loss, _ = compute_individual_loss(out, batch, loss_cfg={"pos_weight": [2.0, 1.5], "focal_gamma": 1.5, "label_smoothing": 0.04, "tv_weight": 0.02})
        loss.backward()

    ckpt_cfg = {
        "task": "individual",
        "threshold": 0.5,
        "data": {"confidence_threshold": 0.2, "feature_scale": 0.05, "feature_version": "v2", "max_mice": 16},
        "time": {"expected_fps": 30.0, "fps_relative_tolerance": 0.05, "context_frames": 125},
        "model": {"name": "multiscale_tcn", "hidden_dim": 32, "dilations": [1, 2, 4, 8, 16], "norm": "group", "activation": "gelu", "use_mlp_head": True},
        "postprocess": {"smooth_window": 5, "thresholds": {"grooming": 0.5, "rear_climb": 0.5}, "low_thresholds": {"grooming": 0.35, "rear_climb": 0.35}, "min_event_frames": 3, "max_gap": 1},
    }
    model = make_model(ckpt_cfg).eval()
    ckpt_path = tmp_path / "v2_best.pt"
    torch.save({
        "format_version": 1,
        "trained": True,
        "model_state": model.state_dict(),
        "config": ckpt_cfg,
        "epoch": 1,
        "selection": "val_macro_f1",
        "validation": {},
        "keypoint_names": ["nose", "left_ear", "right_ear", "base_of_neck", "left_hip", "right_hip", "base_of_tail"],
        "feature_dim": FEATURE_DIM_V2,
        "classes": ["grooming", "rear_climb"],
    }, ckpt_path)
    loaded_m, _ = load_checkpoint(ckpt_path, torch.device("cpu"))
    assert loaded_m is not None
    res = predict(ckpt_path, EXAMPLE_DIR, "cpu")
    assert len(res["frame_predictions"]) == 3 * 38
    missing_rows = [r for r in res["frame_predictions"] if not r["observed"]]
    assert len(missing_rows) > 0
    assert all(r["probabilities"]["grooming"] is None and r["probabilities"]["rear_climb"] is None for r in missing_rows)
