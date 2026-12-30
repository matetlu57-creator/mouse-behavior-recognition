"""Unit tests for V4 dataset branch patch, perspective features, dual-route models, and diagnostics."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from mouse_behavior.data import canonical_behavior, load_clip
from mouse_behavior.eval_v4 import evaluate_v4_predictions, tag_hard_case_subsets
from mouse_behavior.features_v4 import (
    FEATURE_DIM_V4,
    augment_features_v4_fast,
    build_v4_dual_roi_batch_gpu,
    build_v4_video_tube_gpu,
    extract_features_v4,
)
from mouse_behavior.models.v4_multimodal import (
    BiGRUConvV4,
    DINOv2DualViewEncoder,
    LocalConformerV4,
    v4_joint_loss,
)
from mouse_behavior.models.v4_vision_only import build_v4_vision_model


def _make_synthetic_clip_dir(tmp_path: Path, *, empty_kp_frames: tuple[int, ...] = ()) -> Path:
    d = tmp_path / "syn_clip"
    d.mkdir(parents=True, exist_ok=True)
    t_len, w, h = 16, 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(d / "clip.mp4"), fourcc, 30.0, (w, h))
    for _ in range(t_len):
        vw.write(np.full((h, w, 3), 128, dtype=np.uint8))
    vw.release()

    names = ["nose", "right_ear", "left_ear", "base_of_neck", "left_hip", "right_hip", "base_of_tail"]
    meta = {
        "schema_version": "2.0",
        "clip": {"filename": "clip.mp4", "fps": 30.0, "width": w, "height": h, "frame_count": t_len},
        "tracks": {"frame_origin": 0, "time_origin": 0.0, "coordinate_system": "clip_pixels"},
        "pose": {"keypoint_names": names, "skeleton_edges": [[0, 3], [3, 6]]},
    }
    (d / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "annotation.json").write_text(
        json.dumps({"behavior": "Static", "mouse_ids": [1], "frame_range": {"start": 0, "end": t_len - 1}}),
        encoding="utf-8",
    )
    tracks = []
    for t in range(t_len):
        if t in empty_kp_frames:
            kps = []
        else:
            kps = [
                [100.0, 100.0, 0.9],
                [95.0, 108.0, 0.9],
                [105.0, 108.0, 0.9],
                [100.0, 115.0, 0.9],
                [92.0, 130.0, 0.9],
                [108.0, 130.0, 0.9],
                [100.0, 140.0, 0.9],
            ]
        tracks.append(
            {
                "frame": t,
                "time": t / 30.0,
                "detections": [{"track_id": 1, "box": [80.0, 90.0, 120.0, 150.0], "keypoints": kps, "detection_confidence": None if t in empty_kp_frames else 0.9}],
            }
        )
    (d / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    return d


def test_load_clip_handles_empty_keypoints_and_keeps_box_detected(tmp_path: Path) -> None:
    d = _make_synthetic_clip_dir(tmp_path, empty_kp_frames=(0, 3, 5))
    clip = load_clip(d, max_mice=16, feature_version="v1")
    assert canonical_behavior("Static") == "static"
    assert canonical_behavior("静止") == "static"
    assert clip.box_detected is not None
    assert clip.box_detected[0].all()
    assert not clip.observation_mask[0, 0]
    assert not clip.observation_mask[0, 3]
    assert clip.observation_mask[0, 1]


def test_load_clip_still_rejects_malformed_nonempty_keypoints(tmp_path: Path) -> None:
    d = _make_synthetic_clip_dir(tmp_path)
    tracks = json.loads((d / "tracks.json").read_text(encoding="utf-8"))
    tracks[0]["detections"][0]["keypoints"] = [[1.0, 2.0, 0.9]] * 5
    (d / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    with pytest.raises(ValueError, match="7x3"):
        load_clip(d, max_mice=16, feature_version="v1")


def test_features_v4_bending_and_radial_signs() -> None:
    t = 20
    # Two mice at right edge: mouse 0 faces outward (+x, straight), mouse 1 turns head 90 deg
    xy = np.zeros((2, t, 7, 2), dtype=np.float32)
    # Center-ish frame bounds (1.0, 0.8)
    base_c = np.array([0.9, 0.4], dtype=np.float32)
    # Mouse 0: straight pointing right (toward wall)
    xy[0, :, 0] = base_c + [0.06, 0.0]
    xy[0, :, 1] = base_c + [0.03, -0.01]
    xy[0, :, 2] = base_c + [0.03, 0.01]
    xy[0, :, 3] = base_c + [0.02, 0.0]
    xy[0, :, 4] = base_c + [-0.02, -0.015]
    xy[0, :, 5] = base_c + [-0.02, 0.015]
    xy[0, :, 6] = base_c + [-0.04, 0.0]
    # Mouse 1: head bent sharply sideways (+y) -> shorter nose-to-tail, high bending index
    xy[1] = xy[0]
    xy[1, :, 0] = base_c + [0.02, 0.04]

    conf = np.full((2, t, 7), 0.9, dtype=np.float32)
    pm = np.ones((2, t, 7), dtype=bool)
    obs = np.ones((2, t), dtype=bool)
    box_det = np.ones((2, t), dtype=bool)
    # Leave frame 0 keypoints absent on mouse 0 to test box_only_fallback
    pm[0, 0] = False
    obs[0, 0] = False
    boxes = np.tile(np.array([0.85, 0.35, 0.97, 0.45], dtype=np.float32), (2, t, 1))
    ts = np.arange(t, dtype=np.float32) / 30.0

    f4 = extract_features_v4(
        xy, conf, pm, obs, boxes, ts, box_detected=box_det, frame_bounds_norm=(1.0, 0.8)
    )
    assert f4.shape == (2, t, FEATURE_DIM_V4)
    assert np.isfinite(f4).all()
    # heading_radial_cos > 0.8 for straight mouse facing right edge
    assert float(f4[0, 5, 118]) > 0.8
    # bending index much higher for bent-head mouse 1 than straight mouse 0
    assert float(f4[1, 5, 126]) > float(f4[0, 5, 126]) + 0.15
    # box_only_fallback preserved at frame 0 (not zeroed!)
    assert float(f4[0, 0, 129]) == 1.0
    assert float(f4[0, 0, 117]) > 0.5


def test_augment_v4_mirror_flips_radial_sin() -> None:
    t = 12
    feats = np.zeros((1, t, FEATURE_DIM_V4), dtype=np.float32)
    feats[0, :, 119] = 0.75
    feats[0, :, 21:28] = 1.0
    sample = {
        "features": torch.from_numpy(feats),
        "observation_mask": torch.ones((1, t), dtype=torch.bool),
        "box_detected": torch.ones((1, t), dtype=torch.bool),
        "time": torch.arange(t, dtype=torch.float32) / 30.0,
        "frame_targets": torch.zeros((1, t, 2), dtype=torch.float32),
        "frame_known": torch.ones((1, t, 2), dtype=torch.bool),
    }
    rng = np.random.default_rng(7)
    out = augment_features_v4_fast(sample, rng, {"aug_prob": 1.0, "mirror_prob": 1.0, "noise_std": 0.0, "scale_jitter_range": [1.0, 1.0]})
    assert out["mirrored"] is True
    assert float(out["features"][0, 0, 119]) == pytest.approx(-0.75, abs=1e-5)


def test_dual_roi_and_video_tube_builders_cpu() -> None:
    t = 20
    gray = torch.rand((t, 96, 96), dtype=torch.float32)
    kp = torch.zeros((t, 7, 2), dtype=torch.float32)
    km = torch.ones((t, 7), dtype=torch.bool)
    km[0] = False
    theta = torch.zeros((t,), dtype=torch.float32)
    det = torch.ones((t,), dtype=torch.bool)
    tbox = torch.tensor([-0.2, -0.2, 0.2, 0.2]).repeat(t, 1)
    nbox = torch.full((t, 2, 4), -2.0, dtype=torch.float32)
    nbox[:, 0] = torch.tensor([0.3, 0.3, 0.6, 0.6])
    anc = torch.tensor([0, 5, 10, 15], dtype=torch.long)

    fine, wide = build_v4_dual_roi_batch_gpu(gray, kp, km, theta, det, tbox, nbox, anc, out_size=64, gamma_val=1.4, mirror_lr=True)
    assert fine.shape == (4, 5, 64, 64)
    assert wide.shape == (4, 5, 64, 64)
    assert torch.isfinite(fine).all() and torch.isfinite(wide).all()

    tube, s_idx = build_v4_video_tube_gpu(gray, tbox, nbox, det, num_frames=8, stride=2, out_size=64, rotate_deg=45.0, flip_h=True)
    assert tube.shape == (4, 8, 64, 64)
    assert s_idx.shape == (8,)
    assert torch.isfinite(tube).all()


def test_v4_route1_and_route2_models_and_loss_cpu() -> None:
    enc = DINOv2DualViewEncoder(dinov2_backbone=None, dino_dim=384, out_dim=192)
    vis = enc(torch.randn(3, 5, 64, 64), torch.randn(3, 5, 64, 64))
    assert vis.shape == (3, 192)

    pf = torch.randn(2, 16, FEATURE_DIM_V4)
    vf = torch.randn(2, 16, 192)
    m = torch.ones(2, 16, dtype=torch.bool)
    y = torch.tensor([1, 2], dtype=torch.long)
    sw = torch.tensor([2.5, 1.0], dtype=torch.float32)

    for model in (BiGRUConvV4(FEATURE_DIM_V4, 192, 4), LocalConformerV4(FEATURE_DIM_V4, 192, 4)):
        out = model(pf, vf, m)
        assert out["logits"].shape == (2, 16, 4)
        loss = v4_joint_loss(out["logits"], out["embed"], y, m, sw)
        assert torch.isfinite(loss)
        loss.backward()

    m2a = build_v4_vision_model("convnext_tsm", num_classes=4, num_frames=8, pretrained=False)
    o2a = m2a(torch.randn(2, 4, 8, 64, 64))
    assert o2a["logits"].shape == (2, 8, 4)
    loss2 = v4_joint_loss(o2a["logits"], o2a["embed"], y, torch.ones(2, 8, dtype=torch.bool), sw)
    assert torch.isfinite(loss2)


def test_eval_v4_hard_case_diagnostics() -> None:
    tags_r = tag_hard_case_subsets(
        label_4way=1,
        radial_dist_norm=np.full(10, 0.9),
        nearest_wall_norm_frac=np.full(10, 0.08),
        head_turn_angle_deg=np.full(10, 10.0),
        head_turn_bending_idx=np.full(10, 0.02),
        valid_box=np.ones(10, bool),
        valid_kp=np.ones(10, bool),
    )
    assert tags_r["is_cage_edge_rearing"] is True
    tags_s = tag_hard_case_subsets(
        label_4way=2,
        radial_dist_norm=np.full(10, 0.85),
        nearest_wall_norm_frac=np.full(10, 0.10),
        head_turn_angle_deg=np.full(10, 55.0),
        head_turn_bending_idx=np.full(10, 0.22),
        valid_box=np.ones(10, bool),
        valid_kp=np.ones(10, bool),
    )
    assert tags_s["is_static_head_turn"] is True and tags_s["is_wall_hug_non_rearing"] is True

    recs = [
        {"label_4way": 1, "probs_frame": np.tile([0.05, 0.1, 0.8, 0.05], (10, 1)), "tags": tags_r, "lighting": "dark"},
        {"label_4way": 2, "probs_frame": np.tile([0.05, 0.8, 0.1, 0.05], (10, 1)), "tags": tags_s, "lighting": "bright"},
        {"label_4way": 0, "probs_frame": np.tile([0.85, 0.05, 0.05, 0.05], (10, 1)), "tags": {}, "lighting": "bright"},
        {"label_4way": 3, "probs_frame": np.tile([0.05, 0.05, 0.05, 0.85], (10, 1)), "tags": {}, "lighting": "dark"},
    ]
    res = evaluate_v4_predictions(recs)
    assert res["hard_case_diagnostics"]["cage_edge_rearing_fn_rate"]["clip_rate"] == 1.0
    assert res["hard_case_diagnostics"]["static_head_turn_to_rearing_fp_rate"]["clip_rate"] == 1.0
    assert res["hard_case_diagnostics"]["wall_hug_non_rearing_to_rearing_fp_rate"]["clip_rate"] == 1.0
