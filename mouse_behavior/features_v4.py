"""V4 perspective-aware features, dual-view ROI builders, and keypoint-free video tube builder.

Key design goals:
  1. Never use nose-to-tail distance as a hard rearing criterion.
  2. Supply explicit off-axis radial perspective, heading-to-wall, and triangle-inequality
     head-turn bending descriptors alongside temporal dynamics (rise-hold-descend).
  3. Preserve full cage-wall context, ground shadow contrast, and neighbor suppression masks
     for dense 16-20 mouse bright/dark camera domains.
  4. Provide a 100% keypoint-free continuous video tube builder for Route 2.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .features_v2 import _masked_window_mean_std
from .features_v3 import (
    FEATURE_DIM_V3,
    augment_features_v3_fast,
    compute_clip_scale_and_social_v3,
    compute_wall_context_v3,
    extract_features_v3,
)

FEATURE_DIM_V4 = 132
V3_BBOX_AREA_NORM_IDX = 105

INDIVIDUAL_CLASSES_V4 = ("grooming", "rear_climb", "static")
CLASSES_4WAY_V4 = ("grooming", "rear_climb", "static", "other")
ACTIVE_OTHER_BEHAVIORS_V4 = frozenset(
    {
        "Moving",
        "Approach",
        "Dispersal",
        "Snout-head_contact",
        "Snout-rear_contact",
        "Attack",
        "Chasing",
        "Group locomotion",
    }
)
GROUP_STATE_BEHAVIORS_V4 = frozenset(
    {
        "Huddling",
        "Social clustering",
        "Together",
        "Isolation",
    }
)

BEHAVIOR_TO_4WAY_V4: dict[str, int] = {
    "Grooming": 0,
    "Rearing": 1,
    "Static": 2,
    **{b: 3 for b in ACTIVE_OTHER_BEHAVIORS_V4},
}


def compute_neighbor_max_iou(
    boxes_norm: np.ndarray,
    box_detected: np.ndarray,
) -> np.ndarray:
    """Compute per-frame maximum IoU between each mouse's box and any other observed mouse's box."""
    n, t = box_detected.shape
    out = np.zeros((n, t), dtype=np.float32)
    if n <= 1 or t == 0:
        return out
    x1 = boxes_norm[..., 0]
    y1 = boxes_norm[..., 1]
    x2 = boxes_norm[..., 2]
    y2 = boxes_norm[..., 3]
    area = np.maximum(x2 - x1, 0.0) * np.maximum(y2 - y1, 0.0)
    valid = box_detected & (area > 1e-10)
    for ti in range(t):
        idxs = np.flatnonzero(valid[:, ti])
        if idxs.size <= 1:
            continue
        bx1 = x1[idxs, ti]
        by1 = y1[idxs, ti]
        bx2 = x2[idxs, ti]
        by2 = y2[idxs, ti]
        ar = area[idxs, ti]
        ix1 = np.maximum(bx1[:, None], bx1[None, :])
        iy1 = np.maximum(by1[:, None], by1[None, :])
        ix2 = np.minimum(bx2[:, None], bx2[None, :])
        iy2 = np.minimum(by2[:, None], by2[None, :])
        inter = np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)
        union = np.maximum(ar[:, None] + ar[None, :] - inter, 1e-10)
        iou = inter / union
        np.fill_diagonal(iou, 0.0)
        out[idxs, ti] = np.clip(iou.max(axis=1), 0.0, 1.0).astype(np.float32)
    return out


def extract_features_v4(
    xy: np.ndarray,
    confidence: np.ndarray,
    point_mask: np.ndarray,
    observation_mask: np.ndarray,
    boxes_norm: np.ndarray,
    timestamps: np.ndarray,
    *,
    box_detected: np.ndarray | None = None,
    clip_scale: float | None = None,
    social_context: np.ndarray | None = None,
    directed_raw: dict[str, np.ndarray] | None = None,
    wall_context: np.ndarray | None = None,
    visual_raw: np.ndarray | None = None,
    frame_bounds_norm: tuple[float, float] = (1.0, 1.0),
    scale_jitter: float = 1.0,
) -> np.ndarray:
    """Extract 132-dim V4 features = 117 V3 dims + 15 perspective/anti-ambiguity dims.

    Indices 117..131:
      117: radial_dist_norm        - normalized distance from optical/frame center [0, 1.5]
      118: heading_radial_cos      - dot(u_f, r_hat), +1 toward edge/wall, -1 toward center
      119: heading_radial_sin      - dot(u_r, r_hat), flips sign under horizontal mirror
      120: nose_minus_tail_radial  - (r_nose - r_tail) / clip_scale (parallax delta)
      121: corner_proximity        - exp(-dx_edge/(2s)) * exp(-dy_edge/(2s))
      122: wall_facing_cos         - dot(u_f, nearest_wall_outward_normal)
      123: torso_ratio_delta_w25   - torso_ratio minus rolling mean w=25 (rise/hold/drop)
      124: nose_neck_over_neck_tail- d_nose_neck / (torso_ratio + 0.15)
      125: head_turn_abs_angle     - |atan2(hb_sin, hb_cos)| / pi
      126: head_turn_bending_idx   - (d_nn + torso - d_nt) / (d_nn + torso + 0.15)
      127: box_area_rel_w25        - bbox_area_norm / (rolling mean w=25 + 0.1)
      128: stationary_body_index   - exp(-spd_w9/0.15) * exp(-spd_w25/0.15)
      129: box_only_fallback       - 1.0 when box detected but keypoints empty/lost
      130: neighbor_max_iou        - max IoU against co-occurring neighbor boxes
      131: nearest_wall_dist_s     - clip(min(dx_edge, dy_edge) / s, 0, 8) / 8.0
    """
    if box_detected is None:
        box_det = observation_mask.astype(bool)
    else:
        box_det = np.asarray(box_detected, dtype=bool)

    if clip_scale is None or social_context is None or directed_raw is None:
        comp_scale, comp_social, comp_dir = compute_clip_scale_and_social_v3(
            xy, point_mask, observation_mask, boxes_norm, timestamps
        )
        if clip_scale is None:
            clip_scale = comp_scale
        if social_context is None:
            social_context = comp_social
        if directed_raw is None:
            directed_raw = comp_dir

    if wall_context is None:
        wall_context = compute_wall_context_v3(
            xy,
            point_mask,
            observation_mask,
            boxes_norm,
            float(clip_scale),
            frame_bounds_norm=frame_bounds_norm,
        )

    f3 = extract_features_v3(
        xy,
        confidence,
        point_mask,
        observation_mask,
        boxes_norm,
        timestamps,
        clip_scale=clip_scale,
        social_context=social_context,
        directed_raw=directed_raw,
        wall_context=wall_context,
        visual_raw=visual_raw,
        frame_bounds_norm=frame_bounds_norm,
        scale_jitter=scale_jitter,
    )

    n, t = observation_mask.shape
    scale_val = max(float(clip_scale) * float(scale_jitter), 1e-4)
    fw, fh = max(float(frame_bounds_norm[0]), 1e-4), max(float(frame_bounds_norm[1]), 1e-4)
    cx_mid, cy_mid = 0.5 * fw, 0.5 * fh

    box_center = 0.5 * (boxes_norm[..., :2] + boxes_norm[..., 2:])
    body_ok = point_mask[..., 3] & point_mask[..., 6] & observation_mask
    anchor_center = 0.5 * (xy[..., 3, :] + xy[..., 6, :])
    center = np.where(body_ok[..., None], anchor_center, box_center)

    # Heading basis identical to V3
    vec_body = xy[..., 3, :] - xy[..., 6, :]
    norm_body = np.linalg.norm(vec_body, axis=-1)
    body_h_ok = body_ok & (norm_body > 1e-6)
    vec_nose = xy[..., 0, :] - box_center
    norm_nose = np.linalg.norm(vec_nose, axis=-1)
    nose_h_ok = (~body_h_ok) & point_mask[..., 0] & observation_mask & (norm_nose > 1e-6)
    heading_valid = body_h_ok | nose_h_ok
    raw_h = np.where(body_h_ok[..., None], vec_body, vec_nose)
    raw_h = np.where(heading_valid[..., None], raw_h, np.array([1.0, 0.0], dtype=np.float32))
    u_f = raw_h / np.maximum(np.linalg.norm(raw_h, axis=-1, keepdims=True), 1e-6)
    u_r = np.stack([-u_f[..., 1], u_f[..., 0]], axis=-1)

    # 117-120: Radial off-axis projection descriptors
    rx = (center[..., 0] - cx_mid) / max(cx_mid, 1e-4)
    ry = (center[..., 1] - cy_mid) / max(cy_mid, 1e-4)
    r_len = np.hypot(rx, ry)
    radial_dist_norm = np.clip(np.where(box_det, r_len, 0.0), 0.0, 1.5).astype(np.float32)

    r_norm = np.maximum(np.hypot(center[..., 0] - cx_mid, center[..., 1] - cy_mid), 1e-6)
    r_hat = np.stack([(center[..., 0] - cx_mid) / r_norm, (center[..., 1] - cy_mid) / r_norm], axis=-1)
    h_rad_ok = heading_valid & (r_norm > 1e-4)
    heading_radial_cos = np.where(h_rad_ok, np.sum(u_f * r_hat, axis=-1), 0.0).astype(np.float32)
    heading_radial_sin = np.where(h_rad_ok, np.sum(u_r * r_hat, axis=-1), 0.0).astype(np.float32)

    nt_ok = point_mask[..., 0] & point_mask[..., 6] & observation_mask
    rad_nose = np.hypot(xy[..., 0, 0] - cx_mid, xy[..., 0, 1] - cy_mid)
    rad_tail = np.hypot(xy[..., 6, 0] - cx_mid, xy[..., 6, 1] - cy_mid)
    nose_minus_tail_radial = np.clip(
        np.where(nt_ok, (rad_nose - rad_tail) / scale_val, 0.0), -4.0, 4.0
    ).astype(np.float32)

    # 121-122 & 131: Corner proximity, nearest wall outward normal alignment, normalized wall dist
    dx_left = np.maximum(center[..., 0], 0.0)
    dx_right = np.maximum(fw - center[..., 0], 0.0)
    dy_top = np.maximum(center[..., 1], 0.0)
    dy_bot = np.maximum(fh - center[..., 1], 0.0)
    dx_edge = np.minimum(dx_left, dx_right)
    dy_edge = np.minimum(dy_top, dy_bot)
    d_min = np.minimum(dx_edge, dy_edge)

    corner_proximity = np.where(
        box_det,
        np.exp(-dx_edge / max(2.0 * scale_val, 1e-4)) * np.exp(-dy_edge / max(2.0 * scale_val, 1e-4)),
        0.0,
    ).astype(np.float32)
    nearest_wall_dist_s = np.where(
        box_det, np.clip(d_min / scale_val, 0.0, 8.0) / 8.0, 0.0
    ).astype(np.float32)

    # Nearest wall outward normal
    dists4 = np.stack([dx_left, dx_right, dy_top, dy_bot], axis=-1)
    nearest_idx = np.argmin(dists4, axis=-1)
    normals = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], dtype=np.float32)
    w_norm = normals[nearest_idx]
    wall_facing_cos = np.where(heading_valid, np.sum(u_f * w_norm, axis=-1), 0.0).astype(np.float32)

    # 123-128: Rise-hold-drop dynamics & triangle-inequality head-turn bending index
    torso_ratio = f3[..., 49]
    d_nose_neck = f3[..., 55]
    d_nose_tail = f3[..., 59]
    hb_cos = f3[..., 65]
    hb_sin = f3[..., 66]
    hb_ok = f3[..., 67] > 0.5
    bbox_area_norm = f3[..., V3_BBOX_AREA_NORM_IDX]
    center_spd_w9 = f3[..., 72]
    center_spd_w25 = f3[..., 78]

    m_tr_w25, _ = _masked_window_mean_std(torso_ratio, body_ok, 25)
    torso_ratio_delta_w25 = np.clip(np.where(body_ok, torso_ratio - m_tr_w25, 0.0), -2.5, 2.5).astype(np.float32)

    nn_nt_ok = body_ok & point_mask[..., 0] & observation_mask
    nose_neck_over_neck_tail = np.clip(
        np.where(nn_nt_ok, d_nose_neck / (torso_ratio + 0.15), 0.0), 0.0, 4.0
    ).astype(np.float32)

    head_turn_abs_angle = np.where(
        hb_ok, np.abs(np.arctan2(hb_sin, hb_cos)) / math.pi, 0.0
    ).astype(np.float32)

    # Triangle-inequality bending index: ~0 when straight (incl. rearing), high when head turns sideways
    bending_raw = (d_nose_neck + torso_ratio - d_nose_tail) / (d_nose_neck + torso_ratio + 0.15)
    head_turn_bending_idx = np.clip(np.where(nn_nt_ok, bending_raw, 0.0), 0.0, 1.5).astype(np.float32)

    # Box area computed directly on box_det frames so fallback frames retain area signal
    bw = np.maximum(boxes_norm[..., 2] - boxes_norm[..., 0], 0.0)
    bh = np.maximum(boxes_norm[..., 3] - boxes_norm[..., 1], 0.0)
    box_area_det = np.clip(np.where(box_det, (bw * bh) / (scale_val * scale_val), 0.0), 0.0, 6.0).astype(np.float32)
    m_area_w25, _ = _masked_window_mean_std(box_area_det, box_det, 25)
    box_area_rel_w25 = np.clip(
        np.where(box_det, box_area_det / (m_area_w25 + 0.1), 0.0), 0.0, 4.0
    ).astype(np.float32)

    speed_ok = f3[..., 52] > 0.5
    stationary_body_index = np.where(
        observation_mask & speed_ok,
        np.exp(-center_spd_w9 / 0.15) * np.exp(-center_spd_w25 / 0.15),
        0.0,
    ).astype(np.float32)

    # 129-130: Box-only fallback flag & dense-cage neighbor IoU
    box_only_fallback = (box_det & ~observation_mask).astype(np.float32)
    neighbor_max_iou = compute_neighbor_max_iou(boxes_norm, box_det)

    v4_extra = np.stack(
        [
            radial_dist_norm,
            heading_radial_cos,
            heading_radial_sin,
            nose_minus_tail_radial,
            corner_proximity,
            wall_facing_cos,
            torso_ratio_delta_w25,
            nose_neck_over_neck_tail,
            head_turn_abs_angle,
            head_turn_bending_idx,
            box_area_rel_w25,
            stationary_body_index,
            box_only_fallback,
            neighbor_max_iou,
            nearest_wall_dist_s,
        ],
        axis=-1,
    ).astype(np.float32)

    out = np.concatenate([f3, v4_extra], axis=-1).astype(np.float32)
    # Completely absent frames (neither keypoints nor box) must be strictly zero
    absent = ~box_det
    out[absent] = 0.0
    # Box-only fallback frames retain box geometry/location cues instead of collapsing to zeros
    fb = box_det & ~observation_mask
    if fb.any():
        out[fb, V3_BBOX_AREA_NORM_IDX] = box_area_det[fb]

    if out.shape[-1] != FEATURE_DIM_V4 or not np.isfinite(out).all():
        raise ValueError(f"Invalid V4 features shape/finiteness: {out.shape}")
    return out


# Mirror negation indices within V4 extra block (relative to 117):
#   119: heading_radial_sin flips sign under horizontal mirror
_V4_MIRROR_NEG_EXTRA = (119,)
_V4_SCALE_POW1_EXTRA = (120,)


def augment_features_v4_fast(
    sample: dict[str, Any],
    rng: np.random.Generator,
    aug_cfg: dict[str, Any],
    *,
    train_crop_frames: int | None = None,
    variable_crop_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Mirror-faithful augmentation on 132-dim V4 features + optional box_detected & dual vis metadata."""
    f4_full = sample["features"].numpy()
    if f4_full.shape[-1] != FEATURE_DIM_V4:
        raise ValueError(f"Expected {FEATURE_DIM_V4} dims, got {f4_full.shape[-1]}")

    v3_part = dict(sample)
    v3_part["features"] = torch.from_numpy(f4_full[..., :FEATURE_DIM_V3].copy())
    obs_orig = sample["observation_mask"].numpy().astype(bool)
    box_det_orig = (
        sample["box_detected"].numpy().astype(bool)
        if "box_detected" in sample
        else obs_orig.copy()
    )
    extra_orig = f4_full[..., FEATURE_DIM_V3:].copy()
    n_orig, t_orig = obs_orig.shape

    # Disable crop inside V3 helper so we keep exact alignment with extra_orig & box_det_orig
    start, end = 0, t_orig
    target_crop = train_crop_frames
    if variable_crop_range is not None and t_orig > int(variable_crop_range[0]):
        lo_c, hi_c = int(variable_crop_range[0]), min(t_orig, int(variable_crop_range[1]))
        if hi_c > lo_c and float(rng.random()) < float(aug_cfg.get("var_crop_prob", 0.55)):
            target_crop = int(rng.integers(lo_c, hi_c + 1))

    if target_crop is not None and t_orig > int(target_crop):
        crop_len = int(target_crop)
        max_start = t_orig - crop_len
        start = int(rng.integers(0, max_start + 1))
        end = start + crop_len
        v3_part["features"] = v3_part["features"][:, start:end].contiguous()
        v3_part["observation_mask"] = sample["observation_mask"][:, start:end].contiguous()
        v3_part["time"] = sample["time"][start:end] - sample["time"][start]
        if "frame_targets" in sample:
            v3_part["frame_targets"] = sample["frame_targets"][:, start:end].contiguous()
        if "frame_known" in sample:
            v3_part["frame_known"] = sample["frame_known"][:, start:end].contiguous()
        if "frame_weight" in sample:
            v3_part["frame_weight"] = sample["frame_weight"][:, start:end].contiguous()
        if "vis_features" in sample:
            v3_part["vis_features"] = sample["vis_features"][:, start:end].contiguous()
        if "vis_features_mirror" in sample:
            v3_part["vis_features_mirror"] = sample["vis_features_mirror"][:, start:end].contiguous()
        if "roi_frame_idx" in sample:
            v3_part["roi_frame_idx"] = sample["roi_frame_idx"][start:end].contiguous()
        if "source_behavior_frame_ids" in sample:
            v3_part["source_behavior_frame_ids"] = sample["source_behavior_frame_ids"][:, start:end].contiguous()
        extra = extra_orig[:, start:end].copy()
        box_det = box_det_orig[:, start:end].copy()
    else:
        extra = extra_orig.copy()
        box_det = box_det_orig.copy()

    # Keep V3 speed stretch deterministic off here if V4 handles it cleanly
    v3_cfg = dict(aug_cfg)
    v3_cfg["speed_prob"] = 0.0
    out = augment_features_v3_fast(v3_part, rng, v3_cfg, train_crop_frames=None, variable_crop_range=None)

    f3_aug = out["features"].numpy().copy()
    obs_aug = out["observation_mask"].numpy().astype(bool)
    mirrored = bool(out.get("mirrored", False))

    if mirrored:
        for gi in _V4_MIRROR_NEG_EXTRA:
            extra[..., gi - FEATURE_DIM_V3] *= -1.0

    # Zero absent frames; keep box-only fallback perspective/area values alive
    fb = box_det & ~obs_aug
    feats_out = np.concatenate([f3_aug, extra], axis=-1).astype(np.float32)
    feats_out[~box_det] = 0.0
    if fb.any():
        # Preserve original V3 bbox_area_norm on box-only fallback frames
        feats_out[fb, V3_BBOX_AREA_NORM_IDX] = f4_full[:, start:end][fb, V3_BBOX_AREA_NORM_IDX]

    out["features"] = torch.from_numpy(feats_out)
    out["box_detected"] = torch.from_numpy(box_det)
    return out


def _draw_box_masks_gpu(
    boxes_crop: torch.Tensor,
    out_size: int,
    *,
    soft_sigma: float = 0.0,
) -> torch.Tensor:
    """Rasterize normalized ``[-1, 1]`` boxes ``[K, M, 4]`` (or ``[K, 4]``) into ``[K, 1, H, W]`` masks."""
    if boxes_crop.ndim == 2:
        boxes_crop = boxes_crop.unsqueeze(1)
    k_cnt, m_cnt, _ = boxes_crop.shape
    device = boxes_crop.device
    coords = torch.linspace(-1.0, 1.0, out_size, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")  # [H, W]

    x1 = boxes_crop[..., 0].unsqueeze(-1).unsqueeze(-1)
    y1 = boxes_crop[..., 1].unsqueeze(-1).unsqueeze(-1)
    x2 = boxes_crop[..., 2].unsqueeze(-1).unsqueeze(-1)
    y2 = boxes_crop[..., 3].unsqueeze(-1).unsqueeze(-1)
    valid = (x2 > x1) & (y2 > y1) & (x2 > -1.2) & (y2 > -1.2) & (x1 < 1.2) & (y1 < 1.2)

    if soft_sigma > 0.0:
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        rx = ((x2 - x1) * 0.5).clamp_min(0.06)
        ry = ((y2 - y1) * 0.5).clamp_min(0.06)
        d2 = ((xx[None, None] - cx) / rx) ** 2 + ((yy[None, None] - cy) / ry) ** 2
        m = torch.exp(-0.5 * d2 / max(soft_sigma, 1e-3)) * valid.to(torch.float32)
    else:
        inside = (
            (xx[None, None] >= x1)
            & (xx[None, None] <= x2)
            & (yy[None, None] >= y1)
            & (yy[None, None] <= y2)
            & valid
        )
        m = inside.to(torch.float32)
    return m.max(dim=1, keepdim=True).values.clamp(0.0, 1.0)


def _apply_domain_rand_gray(
    img: torch.Tensor,
    *,
    gamma_val: float = 1.0,
    brightness_shift: float = 0.0,
    contrast_scale: float = 1.0,
    blur_downscale: float | None = None,
    noise_std: float = 0.0,
) -> torch.Tensor:
    """Apply bright/dark camera domain randomization to grayscale tensors in [0, 1]."""
    x = img.clamp(1e-4, 1.0)
    if abs(gamma_val - 1.0) > 1e-3:
        x = x.pow(gamma_val)
    if abs(contrast_scale - 1.0) > 1e-3 or abs(brightness_shift) > 1e-3:
        mean_v = x.mean(dim=(-2, -1), keepdim=True)
        x = (x - mean_v) * contrast_scale + mean_v + brightness_shift
    x = x.clamp(0.0, 1.0)
    if blur_downscale is not None and 0.3 <= blur_downscale < 0.99:
        h, w = x.shape[-2], x.shape[-1]
        mh, mw = max(24, int(round(h * blur_downscale))), max(24, int(round(w * blur_downscale)))
        orig_ndim = x.ndim
        if orig_ndim == 3:
            x = F.interpolate(x.unsqueeze(1), size=(mh, mw), mode="bilinear", align_corners=False)
            x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
        else:
            x = F.interpolate(x, size=(mh, mw), mode="bilinear", align_corners=False)
            x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    if noise_std > 0.0:
        x = (x + torch.randn_like(x) * noise_std).clamp(0.0, 1.0)
    return x


def _compute_local_bg_median(gray_seq: torch.Tensor, max_ref_frames: int = 31) -> torch.Tensor:
    """Compute a fast per-clip background median (subsampling up to max_ref_frames for long videos)."""
    t_total = gray_seq.shape[0]
    if t_total <= max_ref_frames:
        return gray_seq.median(dim=0).values
    idx = torch.linspace(0, t_total - 1, max_ref_frames, device=gray_seq.device).long()
    return gray_seq[idx].median(dim=0).values


def build_v4_dual_roi_batch_gpu(
    gray_seq: torch.Tensor,
    kp_in_crop: torch.Tensor,
    kp_mask: torch.Tensor,
    theta_rad: torch.Tensor,
    box_detected: torch.Tensor,
    target_box_crop: torch.Tensor,
    neighbor_boxes_crop: torch.Tensor,
    anchor_indices: torch.Tensor,
    *,
    fine_fov_ratio: float = 2.2 / 4.6,
    out_size: int = 128,
    gamma_val: float = 1.0,
    brightness_shift: float = 0.0,
    contrast_scale: float = 1.0,
    blur_downscale: float | None = None,
    noise_std: float = 0.0,
    mirror_lr: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Route 1 Dual-View 5-channel ROI batches on GPU.

    Returns ``(fine_roi, wide_roi)``, each ``[K, 5, out_size, out_size]``:
      - ``fine_roi`` (head-up rotated tight FOV ~2.2x body scale for grooming/forepaw detail):
          ``[gray_t_mild, diff_short(t±1), diff_long(t±4), micro_bg_diff, target_kp_mask]``
      - ``wide_roi`` (unrotated wall-preserving FOV ~4.6x body scale for rearing/wall/shadow):
          ``[gray_t_mild, diff_long(t±4), micro_bg_diff, target_box_mask, neighbor_boxes_mask]``
    """
    device = gray_seq.device
    t_total = gray_seq.shape[0]
    k_cnt = int(anchor_indices.numel())
    if k_cnt == 0:
        z = gray_seq.new_zeros((0, 5, out_size, out_size))
        return z, z.clone()

    idx_c = anchor_indices.clamp(0, t_total - 1)
    idx_p1 = (anchor_indices - 1).clamp(0, t_total - 1)
    idx_n1 = (anchor_indices + 1).clamp(0, t_total - 1)
    idx_p4 = (anchor_indices - 4).clamp(0, t_total - 1)
    idx_n4 = (anchor_indices + 4).clamp(0, t_total - 1)

    gray_aug = _apply_domain_rand_gray(
        gray_seq.to(torch.float32),
        gamma_val=gamma_val,
        brightness_shift=brightness_shift,
        contrast_scale=contrast_scale,
        blur_downscale=blur_downscale,
        noise_std=noise_std,
    )
    bg_med = _compute_local_bg_median(gray_aug)

    # Stack [prev4, prev1, curr, next1, next4, bg_med] -> [K, 6, H, W]
    stack6 = torch.stack(
        [
            gray_aug[idx_p4],
            gray_aug[idx_p1],
            gray_aug[idx_c],
            gray_aug[idx_n1],
            gray_aug[idx_n4],
            bg_med.unsqueeze(0).expand(k_cnt, -1, -1),
        ],
        dim=1,
    )

    # --- Stream A: Fine Head-Up Rotated ROI ---
    ang = theta_rad[idx_c].to(torch.float32) + (math.pi * 0.5)
    ca = torch.cos(ang) * float(fine_fov_ratio)
    sa = torch.sin(ang) * float(fine_fov_ratio)
    mat_f = torch.zeros((k_cnt, 2, 3), device=device, dtype=torch.float32)
    mat_f[:, 0, 0] = ca
    mat_f[:, 0, 1] = -sa
    mat_f[:, 1, 0] = sa
    mat_f[:, 1, 1] = ca
    grid_f = F.affine_grid(mat_f, size=(k_cnt, 6, out_size, out_size), align_corners=False)
    wf = F.grid_sample(stack6, grid_f, mode="bilinear", padding_mode="border", align_corners=False)
    if mirror_lr:
        wf = torch.flip(wf, dims=(-1,))

    g_c_f = (wf[:, 2:3] - 0.5) * 2.0  # gentle normalization preserving shadow luminance
    diff_short_f = (0.5 * ((wf[:, 2:3] - wf[:, 1:2]).abs() + (wf[:, 3:4] - wf[:, 2:3]).abs()) * 4.0).clamp(0.0, 2.5)
    diff_long_f = (0.5 * ((wf[:, 2:3] - wf[:, 0:1]).abs() + (wf[:, 4:5] - wf[:, 2:3]).abs()) * 4.0).clamp(0.0, 2.5)
    micro_bg_f = ((wf[:, 2:3] - wf[:, 5:6]).abs() * 4.0).clamp(0.0, 2.5)

    # Target Gaussian mask in fine rotated coords (fallback to rotated box when keypoints missing)
    kp_a = kp_in_crop[idx_c].to(torch.float32)
    km_a = kp_mask[idx_c].to(torch.float32)
    rot_c = torch.cos(-ang)[:, None]
    rot_s = torch.sin(-ang)[:, None]
    inv_s = 1.0 / max(float(fine_fov_ratio), 1e-4)
    kx = (kp_a[..., 0] * rot_c - kp_a[..., 1] * rot_s) * inv_s
    ky = (kp_a[..., 0] * rot_s + kp_a[..., 1] * rot_c) * inv_s
    if mirror_lr:
        kx = -kx
    coords = torch.linspace(-1.0, 1.0, out_size, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    d2 = (xx[None, None] - kx[..., None, None]) ** 2 + (yy[None, None] - ky[..., None, None]) ** 2
    gauss = torch.exp(-d2 / (2.0 * 0.025)) * km_a[..., None, None]
    kp_mask_f = gauss.max(dim=1, keepdim=True).values.clamp(0.0, 1.0)
    # Fallback center Gaussian when all keypoints are empty on box-only frames
    has_any_kp = (km_a.sum(dim=1, keepdim=True) > 0.5)[:, :, None, None]
    center_fallback = torch.exp(-(xx[None, None] ** 2 + yy[None, None] ** 2) / (2.0 * 0.14))
    target_mask_f = torch.where(has_any_kp, kp_mask_f, center_fallback)

    valid_k = box_detected[idx_c].to(torch.float32)[:, None, None, None]
    fine_roi = torch.cat([g_c_f, diff_short_f, diff_long_f, micro_bg_f, target_mask_f], dim=1) * valid_k

    # --- Stream B: Wide Wall-Preserving Unrotated ROI ---
    ww = F.interpolate(stack6, size=(out_size, out_size), mode="bilinear", align_corners=False)
    if mirror_lr:
        ww = torch.flip(ww, dims=(-1,))

    g_c_w = (ww[:, 2:3] - 0.5) * 2.0
    diff_long_w = (0.5 * ((ww[:, 2:3] - ww[:, 0:1]).abs() + (ww[:, 4:5] - ww[:, 2:3]).abs()) * 4.0).clamp(0.0, 2.5)
    micro_bg_w = ((ww[:, 2:3] - ww[:, 5:6]).abs() * 4.0).clamp(0.0, 2.5)

    tbox = target_box_crop[idx_c].to(torch.float32).clone()
    nbox = neighbor_boxes_crop[idx_c].to(torch.float32).clone()
    if mirror_lr:
        tx1, tx2 = -tbox[..., 2], -tbox[..., 0]
        tbox[..., 0], tbox[..., 2] = tx1, tx2
        nx1, nx2 = -nbox[..., 2], -nbox[..., 0]
        nbox_valid = nbox[..., 2] > nbox[..., 0]
        nbox[..., 0] = torch.where(nbox_valid, nx1, nbox[..., 0])
        nbox[..., 2] = torch.where(nbox_valid, nx2, nbox[..., 2])

    target_box_mask_w = _draw_box_masks_gpu(tbox, out_size, soft_sigma=0.8)
    neighbor_mask_w = _draw_box_masks_gpu(nbox, out_size, soft_sigma=0.0)
    wide_roi = torch.cat([g_c_w, diff_long_w, micro_bg_w, target_box_mask_w, neighbor_mask_w], dim=1) * valid_k
    return fine_roi, wide_roi


def build_v4_video_tube_gpu(
    gray_seq: torch.Tensor,
    target_box_crop: torch.Tensor,
    neighbor_boxes_crop: torch.Tensor,
    box_detected: torch.Tensor,
    *,
    num_frames: int = 32,
    stride: int = 2,
    out_size: int = 160,
    start_frame: int | None = None,
    rotate_deg: float = 0.0,
    flip_h: bool = False,
    flip_v: bool = False,
    gamma_val: float = 1.0,
    brightness_shift: float = 0.0,
    contrast_scale: float = 1.0,
    blur_downscale: float | None = None,
    noise_std: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a 100% keypoint-free continuous video tube ``[4, num_frames, out_size, out_size]``.

    Channels: ``[gray_t, micro_bg_diff, target_box_mask, neighbor_boxes_mask]``.
    Also returns ``sampled_indices`` ``[num_frames]`` clamped into ``[0, T_src-1]`` for frame-level mapping.
    """
    device = gray_seq.device
    t_total = gray_seq.shape[0]
    span = (num_frames - 1) * stride + 1
    if start_frame is None:
        start_f = (t_total - span) // 2 if t_total >= span else 0
    else:
        start_f = int(start_frame)
    raw_idx = torch.arange(num_frames, device=device, dtype=torch.long) * stride + start_f
    if t_total <= 1:
        idx = torch.zeros((num_frames,), device=device, dtype=torch.long)
    else:
        idx = raw_idx.clamp(0, t_total - 1)

    gray_aug = _apply_domain_rand_gray(
        gray_seq.to(torch.float32),
        gamma_val=gamma_val,
        brightness_shift=brightness_shift,
        contrast_scale=contrast_scale,
        blur_downscale=blur_downscale,
        noise_std=noise_std,
    )
    bg_med = _compute_local_bg_median(gray_aug)
    g_seq = gray_aug[idx]  # [num_frames, H, W]
    micro_bg = ((g_seq - bg_med.unsqueeze(0)).abs() * 4.0).clamp(0.0, 2.5)

    g_rs = F.interpolate(g_seq.unsqueeze(1), size=(out_size, out_size), mode="bilinear", align_corners=False)
    m_rs = F.interpolate(micro_bg.unsqueeze(1), size=(out_size, out_size), mode="bilinear", align_corners=False)
    tbox_m = _draw_box_masks_gpu(target_box_crop[idx].to(torch.float32), out_size, soft_sigma=0.8)
    nbox_m = _draw_box_masks_gpu(neighbor_boxes_crop[idx].to(torch.float32), out_size, soft_sigma=0.0)
    valid_t = box_detected[idx].to(torch.float32)[:, None, None, None]

    # Stack [num_frames, 4, H, W]
    tube = torch.cat([(g_rs - 0.5) * 2.0, m_rs, tbox_m, nbox_m], dim=1) * valid_t

    if abs(rotate_deg) > 1e-2:
        rad = math.radians(float(rotate_deg))
        c, s = math.cos(rad), math.sin(rad)
        mat = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], device=device, dtype=torch.float32)
        mat = mat.unsqueeze(0).expand(num_frames, -1, -1)
        grid = F.affine_grid(mat, size=tube.shape, align_corners=False)
        tube = F.grid_sample(tube, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if flip_h:
        tube = torch.flip(tube, dims=(-1,))
    if flip_v:
        tube = torch.flip(tube, dims=(-2,))

    # Return [4, T, H, W] and sampled_indices [T]
    return tube.permute(1, 0, 2, 3).contiguous(), idx
