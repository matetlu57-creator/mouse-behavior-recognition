"""V3-SOTA 117-dim pose, micro-motion, directed-social features, overlap masking, and GPU ROI utilities."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .features_v2 import (
    LEFT_RIGHT_SWAP,
    _linear_resample_time,
    _masked_window_mean_std,
    extract_visual_motion_features,
)

FEATURE_DIM_V3 = 117

SOURCE_BEHAVIORS_10 = (
    "Approach",
    "Attack",
    "Chasing",
    "Grooming",
    "Group locomotion",
    "Moving",
    "Rearing",
    "Snout-head_contact",
    "Snout-rear_contact",
    "Static",
)
SOURCE_BEHAVIOR_TO_ID = {name: i for i, name in enumerate(SOURCE_BEHAVIORS_10)}

_V3_KP_SWAP = np.array(LEFT_RIGHT_SWAP, dtype=np.int64)

# Scale-inverse channels (scale by 1 / s_jit when s_jit scales clip_scale)
_V3_SCALE_POW1_IDX = np.array(
    list(range(0, 14))
    + list(range(28, 42))
    + [49, 51, 53, 55, 57, 59, 61, 63]
    + list(range(69, 81))
    + [85, 99, 106, 114, 115, 116],
    dtype=np.int64,
)
# Wait: idx 105 (bbox_area_norm) and 106 (d_bbox_area_dt) scale as 1 / s_jit^2!
_V3_SCALE_POW1_ONLY_IDX = np.array(
    list(range(0, 14))
    + list(range(28, 42))
    + [49, 51, 53, 55, 57, 59, 61, 63]
    + list(range(69, 81))
    + [85, 99, 114, 115, 116],
    dtype=np.int64,
)
_V3_SCALE_POW2_IDX = np.array([105, 106], dtype=np.int64)

# Temporal speed scaling (multiply by factor when time compresses by 1/factor)
_V3_SPEED_POW1_IDX = np.array(
    list(range(28, 42))
    + [51, 53, 54, 69, 71, 72, 75, 77, 78, 85]
    + [89, 90, 91, 92, 94, 97]
    + [100, 101, 104, 106, 115, 116],
    dtype=np.int64,
)
_V3_SPEED_POW2_IDX = np.array([99], dtype=np.int64)

# Mirror sign-flip indices in ego-centric frame
_V3_MIRROR_NEG_IDX = np.array(
    [1, 3, 5, 7, 9, 11, 13, 29, 31, 33, 35, 37, 39, 41, 54, 66, 112],
    dtype=np.int64,
)

# Channels strictly gated by validity masks when adding Gaussian jitter
_V3_POINT_PAIR_NOISE_IDX = list(range(0, 14))
_V3_DERIV_PAIR_NOISE_IDX = list(range(28, 42))
_V3_SPEED_VALID_NOISE_IDX = [51, 53, 54]
_V3_OBS_NOISE_IDX = [68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 100, 101, 102, 103, 105, 106, 108]


def _masked_window_sum(values: np.ndarray, mask: np.ndarray, window: int) -> np.ndarray:
    n, t = values.shape
    half = window // 2
    x = np.where(mask, values.astype(np.float64), 0.0)
    padded = np.pad(x, ((0, 0), (half, half)), mode="constant", constant_values=0.0)
    cs = np.concatenate([np.zeros((n, 1), dtype=np.float64), np.cumsum(padded, axis=1)], axis=1)
    return (cs[:, window:] - cs[:, :-window]).astype(np.float32)


def compute_clip_scale_and_social_v3(
    xy: np.ndarray,
    point_mask: np.ndarray,
    observation_mask: np.ndarray,
    boxes_norm: np.ndarray,
    timestamps: np.ndarray | None = None,
) -> tuple[float, np.ndarray, dict[str, np.ndarray]]:
    """Active-motion clip_scale (p90 moving + p85 all) and base + directed neighbor context."""
    n, t = observation_mask.shape
    body_ok = point_mask[..., 3] & point_mask[..., 6] & observation_mask
    box_center = 0.5 * (boxes_norm[..., :2] + boxes_norm[..., 2:])
    anchor_center = 0.5 * (xy[..., 3, :] + xy[..., 6, :])
    centers = np.where(body_ok[..., None], anchor_center, box_center)

    clip_scale = 0.0
    if body_ok.any():
        torso_len = np.linalg.norm(xy[..., 3, :] - xy[..., 6, :], axis=-1)
        valid_torso = body_ok & np.isfinite(torso_len) & (torso_len > 1e-6)
        if valid_torso.any():
            all_vals = torso_len[valid_torso]
            p85_all = float(np.percentile(all_vals, 85))
            if t > 1:
                dt = (
                    np.maximum(np.diff(timestamps).astype(np.float32), 1e-4)
                    if timestamps is not None
                    else np.full((t - 1,), 1.0 / 30.0, dtype=np.float32)
                )
                spd_ok = np.zeros((n, t), dtype=bool)
                spd = np.zeros((n, t), dtype=np.float32)
                spd_ok[:, 1:] = body_ok[:, 1:] & body_ok[:, :-1]
                spd[:, 1:] = np.linalg.norm(np.diff(centers, axis=1), axis=-1) / dt[None, :]
                ok_mv = valid_torso & spd_ok
                if int(ok_mv.sum()) >= 12:
                    med_spd = float(np.median(spd[ok_mv]))
                    mv_mask = ok_mv & (spd >= max(med_spd, 1e-5))
                    if int(mv_mask.sum()) >= 8:
                        p90_mv = float(np.percentile(torso_len[mv_mask], 90))
                        clip_scale = 0.7 * p90_mv + 0.3 * p85_all
                    else:
                        clip_scale = p85_all
                else:
                    clip_scale = p85_all
            else:
                clip_scale = p85_all

    if clip_scale <= 1e-4:
        bw = np.maximum(boxes_norm[..., 2] - boxes_norm[..., 0], 0.0)
        bh = np.maximum(boxes_norm[..., 3] - boxes_norm[..., 1], 0.0)
        diag = np.hypot(bw, bh)
        ok_diag = observation_mask & np.isfinite(diag) & (diag > 1e-6)
        if ok_diag.any():
            clip_scale = 0.5 * float(np.percentile(diag[ok_diag], 85))
    clip_scale = max(float(clip_scale), 1e-4)

    social = np.zeros((n, t, 6), dtype=np.float32)
    dir_raw = {
        "crowd_1p5": np.zeros((n, t), dtype=np.float32),
        "crowd_2p5": np.zeros((n, t), dtype=np.float32),
        "nn_vec": np.zeros((n, t, 2), dtype=np.float32),
        "nn_uf": np.zeros((n, t, 2), dtype=np.float32),
        "nn_uf_ok": np.zeros((n, t), dtype=bool),
        "nn_torso": np.zeros((n, t), dtype=np.float32),
        "nn_torso_ok": np.zeros((n, t), dtype=bool),
        "nn_speed": np.zeros((n, t), dtype=np.float32),
        "nn_vel": np.zeros((n, t, 2), dtype=np.float32),
        "nn_vel_ok": np.zeros((n, t), dtype=bool),
        "has_neighbor": np.zeros((n, t), dtype=bool),
    }
    if n < 2 or t == 0:
        return clip_scale, social, dir_raw

    noses = xy[..., 0, :]
    tails = xy[..., 6, :]
    nose_ok = point_mask[..., 0] & observation_mask
    tail_ok = point_mask[..., 6] & observation_mask

    c_t = np.transpose(centers, (1, 0, 2))
    n_t = np.transpose(noses, (1, 0, 2))
    tl_t = np.transpose(tails, (1, 0, 2))
    obs_t = observation_mask.T
    nok_t = nose_ok.T
    tok_t = tail_ok.T
    eye_excl = ~np.eye(n, dtype=bool)[None, :, :]

    def _min_prox(
        src_pts: np.ndarray,
        src_ok: np.ndarray,
        dst_pts: np.ndarray,
        dst_ok: np.ndarray,
        tau: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        diff = dst_pts[:, None, :, :] - src_pts[:, :, None, :]  # [T, N_src, N_dst, 2]
        dist = np.linalg.norm(diff, axis=-1)
        valid_pair = src_ok[:, :, None] & dst_ok[:, None, :] & eye_excl
        dist_masked = np.where(valid_pair, dist, np.inf)
        min_idx = dist_masked.argmin(axis=-1)
        min_d = np.take_along_axis(dist_masked, min_idx[..., None], axis=-1)[..., 0]
        has_valid = valid_pair.any(axis=-1)
        prox = np.where(has_valid, np.exp(-min_d / max(tau, 1e-6)), 0.0)
        return prox.T.astype(np.float32), min_idx, dist_masked, has_valid

    valid_neighbor_pair = obs_t[:, :, None] & obs_t[:, None, :] & eye_excl
    has_neighbor = valid_neighbor_pair.any(axis=-1).T
    dir_raw["has_neighbor"] = has_neighbor

    p_cc, nn_idx, cc_dist, _ = _min_prox(c_t, obs_t, c_t, obs_t, 2.0 * clip_scale)
    p_nc, _, _, _ = _min_prox(n_t, nok_t, c_t, obs_t, 1.5 * clip_scale)
    p_cn, _, _, _ = _min_prox(c_t, obs_t, n_t, nok_t, 1.5 * clip_scale)
    p_nt, _, _, _ = _min_prox(n_t, nok_t, tl_t, tok_t, 1.5 * clip_scale)

    c15 = (cc_dist < 1.5 * clip_scale).sum(axis=-1).T.astype(np.float32) / 5.0
    c25 = (cc_dist < 2.5 * clip_scale).sum(axis=-1).T.astype(np.float32) / 5.0
    dir_raw["crowd_1p5"] = np.clip(np.where(observation_mask, c15, 0.0), 0.0, 2.0)
    dir_raw["crowd_2p5"] = np.clip(np.where(observation_mask, c25, 0.0), 0.0, 2.0)

    t_grid = np.arange(t)[:, None]
    nn_center = c_t[t_grid, nn_idx]  # [T, N, 2]
    nn_vec = np.transpose(nn_center - c_t, (1, 0, 2))
    nn_vec = np.where(has_neighbor[..., None], nn_vec, 0.0).astype(np.float32)
    dir_raw["nn_vec"] = nn_vec

    # Neighbor unit heading + torso length
    vec_body = xy[..., 3, :] - xy[..., 6, :]
    norm_body = np.linalg.norm(vec_body, axis=-1)
    body_h_ok = body_ok & (norm_body > 1e-6)
    uf_all = np.where(body_h_ok[..., None], vec_body / np.maximum(norm_body[..., None], 1e-6), 0.0)
    uf_t = np.transpose(uf_all, (1, 0, 2))
    bok_t = body_h_ok.T
    torso_t = norm_body.T
    dir_raw["nn_uf"] = np.transpose(uf_t[t_grid, nn_idx], (1, 0, 2)).astype(np.float32)
    dir_raw["nn_uf_ok"] = (bok_t[t_grid, nn_idx].T) & has_neighbor
    dir_raw["nn_torso"] = np.where(
        dir_raw["nn_uf_ok"],
        torso_t[t_grid, nn_idx].T.astype(np.float32),
        0.0,
    )
    dir_raw["nn_torso_ok"] = dir_raw["nn_uf_ok"]

    rel_speed = np.zeros((n, t), dtype=np.float32)
    if t > 1:
        dt = (
            np.maximum(np.diff(timestamps).astype(np.float32), 1e-4)
            if timestamps is not None
            else np.full((t - 1,), 1.0 / 30.0, dtype=np.float32)
        )
        vel_valid = np.zeros((t, n), dtype=bool)
        vel = np.zeros((t, n, 2), dtype=np.float32)
        vel_valid[1:] = obs_t[1:] & obs_t[:-1]
        vel[1:] = np.diff(c_t, axis=0) / dt[:, None, None]
        nn_vel = vel[t_grid, nn_idx]  # [T, N, 2]
        nn_vel_valid = vel_valid[t_grid, nn_idx]
        pair_vel_ok = vel_valid & nn_vel_valid & has_neighbor.T
        dv = np.linalg.norm(vel - nn_vel, axis=-1) / (5.0 * clip_scale)
        rel_speed = np.clip(np.where(pair_vel_ok, dv, 0.0), 0.0, 3.0).T.astype(np.float32)

        nn_spd_t = np.linalg.norm(nn_vel, axis=-1)
        nn_bok_ok = (nn_vel_valid & bok_t[t_grid, nn_idx] & has_neighbor.T).T
        dir_raw["nn_speed"] = np.clip(
            np.where(nn_bok_ok, nn_spd_t.T, 0.0), 0.0, 20.0 * clip_scale
        ).astype(np.float32)
        dir_raw["nn_vel"] = np.transpose(nn_vel - vel, (1, 0, 2)).astype(np.float32)
        dir_raw["nn_vel_ok"] = pair_vel_ok.T

    social[..., 0] = p_cc
    social[..., 1] = p_nc
    social[..., 2] = p_cn
    social[..., 3] = p_nt
    social[..., 4] = rel_speed
    social[..., 5] = has_neighbor.astype(np.float32)
    social[~observation_mask] = 0.0
    return clip_scale, social, dir_raw


def compute_wall_context_v3(
    xy: np.ndarray,
    point_mask: np.ndarray,
    observation_mask: np.ndarray,
    boxes_norm: np.ndarray,
    clip_scale: float,
    frame_bounds_norm: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Clip-length-invariant frame/arena boundary proximity ``[N, T, 2]``."""
    n, t = observation_mask.shape
    wall = np.zeros((n, t, 2), dtype=np.float32)
    if t == 0 or not observation_mask.any():
        return wall
    body_ok = point_mask[..., 3] & point_mask[..., 6] & observation_mask
    box_center = 0.5 * (boxes_norm[..., :2] + boxes_norm[..., 2:])
    anchor_center = 0.5 * (xy[..., 3, :] + xy[..., 6, :])
    centers = np.where(body_ok[..., None], anchor_center, box_center)
    fw, fh = float(frame_bounds_norm[0]), float(frame_bounds_norm[1])
    d_frm = np.minimum(
        np.minimum(centers[..., 0], fw - centers[..., 0]),
        np.minimum(centers[..., 1], fh - centers[..., 1]),
    )
    d_frm = np.maximum(d_frm, 0.0)
    wall[..., 0] = np.exp(-d_frm / max(1.5 * clip_scale, 1e-4))
    wall[..., 1] = np.exp(-d_frm / max(3.0 * clip_scale, 1e-4))
    wall[~observation_mask] = 0.0
    return wall.astype(np.float32)


def extract_features_v3(
    xy: np.ndarray,
    confidence: np.ndarray,
    point_mask: np.ndarray,
    observation_mask: np.ndarray,
    boxes_norm: np.ndarray,
    timestamps: np.ndarray,
    *,
    clip_scale: float | None = None,
    social_context: np.ndarray | None = None,
    directed_raw: dict[str, np.ndarray] | None = None,
    wall_context: np.ndarray | None = None,
    visual_raw: np.ndarray | None = None,
    frame_bounds_norm: tuple[float, float] = (1.0, 1.0),
    scale_jitter: float = 1.0,
) -> np.ndarray:
    """Extract 117-dim V3-SOTA kinematic, micro-motion, silhouette, directed-social, wall, and visual features."""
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

    n, t = observation_mask.shape
    if visual_raw is None:
        visual_raw = np.zeros((n, t, 8), dtype=np.float32)

    scale_val = max(float(clip_scale) * float(scale_jitter), 1e-4)

    box_center = 0.5 * (boxes_norm[..., :2] + boxes_norm[..., 2:])
    body_anchor_valid = point_mask[..., 3] & point_mask[..., 6] & observation_mask
    anchor_center = 0.5 * (xy[..., 3, :] + xy[..., 6, :])
    center = np.where(body_anchor_valid[..., None], anchor_center, box_center)

    vec_body = xy[..., 3, :] - xy[..., 6, :]
    norm_body = np.linalg.norm(vec_body, axis=-1)
    body_heading_ok = body_anchor_valid & (norm_body > 1e-6)

    vec_nose = xy[..., 0, :] - box_center
    norm_nose = np.linalg.norm(vec_nose, axis=-1)
    nose_heading_ok = (~body_heading_ok) & point_mask[..., 0] & observation_mask & (norm_nose > 1e-6)

    heading_valid = body_heading_ok | nose_heading_ok
    raw_h = np.where(body_heading_ok[..., None], vec_body, vec_nose)
    raw_h = np.where(heading_valid[..., None], raw_h, np.array([1.0, 0.0], dtype=np.float32))
    h_len = np.maximum(np.linalg.norm(raw_h, axis=-1, keepdims=True), 1e-6)
    u_f = raw_h / h_len
    u_r = np.stack([-u_f[..., 1], u_f[..., 0]], axis=-1)

    # 1. Ego-centric positions -> 14
    rel = (xy - center[..., None, :]) / scale_val
    ego_f = np.sum(rel * u_f[..., None, :], axis=-1)
    ego_r = np.sum(rel * u_r[..., None, :], axis=-1)
    ego_local = np.clip(np.where(point_mask[..., None], np.stack([ego_f, ego_r], axis=-1), 0.0), -6.0, 6.0).astype(
        np.float32
    )

    # 2. Confidence & point mask -> 14
    conf_masked = np.where(point_mask, confidence, 0.0).astype(np.float32)
    pmask_f = point_mask.astype(np.float32)

    # 3. Ego derivatives + derivative mask -> 21
    ego_deriv = np.zeros_like(ego_local)
    deriv_mask = np.zeros_like(point_mask)
    center_speed = np.zeros((n, t), dtype=np.float32)
    speed_mask = np.zeros((n, t), dtype=bool)
    signed_forward_speed = np.zeros((n, t), dtype=np.float32)
    angular_vel = np.zeros((n, t), dtype=np.float32)

    dt = (
        np.maximum(np.diff(timestamps).astype(np.float32), 1e-4)
        if t > 1
        else np.zeros((0,), dtype=np.float32)
    )
    if t > 1:
        same_anchor = body_anchor_valid[:, 1:] == body_anchor_valid[:, :-1]
        same_heading = heading_valid[:, 1:] & heading_valid[:, :-1]
        deriv_mask[:, 1:] = point_mask[:, 1:] & point_mask[:, :-1] & same_anchor[..., None] & same_heading[..., None]
        raw_d = np.diff(ego_local, axis=1) / dt[None, :, None, None]
        ego_deriv[:, 1:] = np.clip(np.where(deriv_mask[:, 1:, :, None], raw_d, 0.0), -20.0, 20.0)

        speed_mask[:, 1:] = body_anchor_valid[:, 1:] & body_anchor_valid[:, :-1]
        d_center = np.diff(center, axis=1)
        raw_cs = np.linalg.norm(d_center, axis=-1) / dt[None, :] / scale_val
        center_speed[:, 1:] = np.clip(np.where(speed_mask[:, 1:], raw_cs, 0.0), 0.0, 20.0)

        fwd_proj = np.sum(d_center * u_f[:, 1:, :], axis=-1) / dt[None, :] / scale_val
        fwd_ok = speed_mask[:, 1:] & heading_valid[:, 1:]
        signed_forward_speed[:, 1:] = np.clip(np.where(fwd_ok, fwd_proj, 0.0), -20.0, 20.0)

        theta = np.arctan2(u_f[..., 1], u_f[..., 0])
        dtheta = (np.diff(theta, axis=1) + math.pi) % (2.0 * math.pi) - math.pi
        raw_av = dtheta / (dt[None, :] * math.pi)
        angular_vel[:, 1:] = np.clip(np.where(same_heading, raw_av, 0.0), -10.0, 10.0)

    # 4. Kinematics -> 6
    torso_ratio = np.clip(np.where(body_anchor_valid, norm_body / scale_val, 0.0), 0.0, 4.0).astype(np.float32)
    kinematics = np.stack(
        [
            torso_ratio,
            body_anchor_valid.astype(np.float32),
            center_speed,
            speed_mask.astype(np.float32),
            signed_forward_speed,
            angular_vel,
        ],
        axis=-1,
    )

    # 5. Geometry -> 14
    def _pair_dist(idx_a: int, idx_b: int) -> tuple[np.ndarray, np.ndarray]:
        ok = point_mask[..., idx_a] & point_mask[..., idx_b] & observation_mask
        dist = np.linalg.norm(xy[..., idx_a, :] - xy[..., idx_b, :], axis=-1) / scale_val
        return np.clip(np.where(ok, dist, 0.0), 0.0, 4.0).astype(np.float32), ok.astype(np.float32)

    d_nose_neck, m_nn = _pair_dist(0, 3)
    ok_nc = point_mask[..., 0] & observation_mask
    d_nose_center = np.clip(
        np.where(ok_nc, np.linalg.norm(xy[..., 0, :] - center, axis=-1) / scale_val, 0.0), 0.0, 4.0
    ).astype(np.float32)
    m_nc = ok_nc.astype(np.float32)
    d_nose_tail, m_nt = _pair_dist(0, 6)
    d_ear_span, m_es = _pair_dist(1, 2)
    d_hip_width, m_hw = _pair_dist(4, 5)

    v_head = xy[..., 0, :] - xy[..., 3, :]
    n_head = np.linalg.norm(v_head, axis=-1)
    hb_ok = body_heading_ok & point_mask[..., 0] & (n_head > 1e-6)
    u_head = np.where(hb_ok[..., None], v_head / np.maximum(n_head[..., None], 1e-6), 0.0)
    hb_cos = np.where(hb_ok, np.sum(u_head * u_f, axis=-1), 0.0).astype(np.float32)
    hb_sin = np.where(hb_ok, np.sum(u_head * u_r, axis=-1), 0.0).astype(np.float32)

    bw = np.maximum(boxes_norm[..., 2] - boxes_norm[..., 0], 0.0)
    bh = np.maximum(boxes_norm[..., 3] - boxes_norm[..., 1], 0.0)
    bbox_aspect = np.where(
        observation_mask, np.minimum(bw, bh) / np.maximum(np.maximum(bw, bh), 1e-4), 0.0
    ).astype(np.float32)

    geometry = np.stack(
        [
            d_nose_neck,
            m_nn,
            d_nose_center,
            m_nc,
            d_nose_tail,
            m_nt,
            d_ear_span,
            m_es,
            d_hip_width,
            m_hw,
            hb_cos,
            hb_sin,
            hb_ok.astype(np.float32),
            bbox_aspect,
        ],
        axis=-1,
    )

    # 6. Masked micro-motion -> 12
    nose_ego_speed = np.linalg.norm(ego_deriv[..., 0, :], axis=-1)
    nose_dm = deriv_mask[..., 0]
    nose_ego_mag = np.linalg.norm(ego_local[..., 0, :], axis=-1)
    nose_pm = point_mask[..., 0] & observation_mask
    ear_ok_both = deriv_mask[..., 1] & deriv_mask[..., 2]
    ear_ego_speed = 0.5 * (
        np.linalg.norm(ego_deriv[..., 1, :], axis=-1) + np.linalg.norm(ego_deriv[..., 2, :], axis=-1)
    )
    micro_list = []
    for win in (9, 25):
        m_nes, _ = _masked_window_mean_std(nose_ego_speed, nose_dm, win)
        _, s_nep = _masked_window_mean_std(nose_ego_mag, nose_pm, win)
        m_ees, _ = _masked_window_mean_std(ear_ego_speed, ear_ok_both, win)
        m_cs, _ = _masked_window_mean_std(center_speed, speed_mask, win)
        m_tr, s_tr = _masked_window_mean_std(torso_ratio, body_anchor_valid, win)
        micro_list.extend([m_nes, s_nep, m_ees, m_cs, m_tr, s_tr])
    micro = np.stack(micro_list, axis=-1).astype(np.float32)

    # 7. Social (6) + Wall (2) + Visual (10)
    social_f = social_context.astype(np.float32)
    wall_f = wall_context.astype(np.float32)
    vis_f = np.where(observation_mask[..., None], visual_raw.astype(np.float32), 0.0)
    vis_valid = (vis_f[..., 7] > 0.5) & observation_mask
    vis_head_w9, _ = _masked_window_mean_std(vis_f[..., 2], vis_valid, 9)
    vis_ratio_w9, _ = _masked_window_mean_std(vis_f[..., 4], vis_valid, 9)
    vis_smooth = np.stack([vis_head_w9, vis_ratio_w9], axis=-1).astype(np.float32)

    # 8. V3 New SOTA Features (18 dims: indices 99..116)
    # 8a. Grooming oscillation & tortuosity (6 dims)
    nose_accel = np.zeros((n, t), dtype=np.float32)
    lat_vel = np.where(ear_ok_both, 0.5 * (ego_deriv[..., 1, 1] + ego_deriv[..., 2, 1]), 0.0)
    sign_flip = np.zeros((n, t), dtype=np.float32)
    sign_flip_ok = np.zeros((n, t), dtype=bool)
    hb_yaw_abs = np.zeros((n, t), dtype=np.float32)
    hb_yaw_ok = np.zeros((n, t), dtype=bool)
    nose_step_len = np.zeros((n, t), dtype=np.float32)
    if t > 1:
        acc_ok = deriv_mask[:, 1:, 0] & deriv_mask[:, :-1, 0]
        raw_acc = np.linalg.norm(np.diff(ego_deriv[..., 0, :], axis=1), axis=-1) / dt[None, :] / 10.0
        nose_accel[:, 1:] = np.clip(np.where(acc_ok, raw_acc, 0.0), 0.0, 5.0)

        flip = (lat_vel[:, 1:] * lat_vel[:, :-1] < 0.0) & (
            (np.abs(lat_vel[:, 1:]) + np.abs(lat_vel[:, :-1])) > 0.15
        )
        sign_flip_ok[:, 1:] = ear_ok_both[:, 1:] & ear_ok_both[:, :-1]
        sign_flip[:, 1:] = np.where(sign_flip_ok[:, 1:], flip.astype(np.float32) / dt[None, :] / 15.0, 0.0)

        hb_ang = np.arctan2(hb_sin, hb_cos)
        d_hb = (np.diff(hb_ang, axis=1) + math.pi) % (2.0 * math.pi) - math.pi
        hb_yaw_ok[:, 1:] = hb_ok[:, 1:] & hb_ok[:, :-1]
        hb_yaw_abs[:, 1:] = np.clip(np.where(hb_yaw_ok[:, 1:], np.abs(d_hb) / (dt[None, :] * math.pi), 0.0), 0.0, 10.0)

        nose_step_len[:, 1:] = np.where(
            deriv_mask[:, 1:, 0], np.linalg.norm(np.diff(ego_local[..., 0, :], axis=1), axis=-1), 0.0
        )

    ear_zcr_w9, _ = _masked_window_mean_std(sign_flip, sign_flip_ok, 9)
    ear_zcr_w25, _ = _masked_window_mean_std(sign_flip, sign_flip_ok, 25)
    hb_yaw_w9, _ = _masked_window_mean_std(hb_yaw_abs, hb_yaw_ok, 9)

    def _tortuosity(win: int) -> np.ndarray:
        half = win // 2
        net = np.zeros((n, t), dtype=np.float32)
        ok_net = np.zeros((n, t), dtype=bool)
        if t >= win:
            left_idx = np.clip(np.arange(t) - half, 0, t - 1)
            right_idx = np.clip(np.arange(t) + half, 0, t - 1)
            ok_net = nose_pm[:, left_idx] & nose_pm[:, right_idx]
            net = np.linalg.norm(ego_local[:, right_idx, 0, :] - ego_local[:, left_idx, 0, :], axis=-1)
        path_sum = _masked_window_sum(nose_step_len, deriv_mask[..., 0], win)
        val = np.where(ok_net & (path_sum > 1e-4), 1.0 - net / (path_sum + 0.05), 0.0)
        return np.clip(val, 0.0, 1.0).astype(np.float32)

    nose_tort_w9 = _tortuosity(9)
    nose_tort_w25 = _tortuosity(25)

    # 8b. Rearing silhouette proxies (4 dims)
    bbox_area_norm = np.clip(
        np.where(observation_mask, (bw * bh) / (scale_val * scale_val), 0.0), 0.0, 6.0
    ).astype(np.float32)
    d_bbox_area_dt = np.zeros((n, t), dtype=np.float32)
    if t > 1:
        area_ok = observation_mask[:, 1:] & observation_mask[:, :-1]
        d_bbox_area_dt[:, 1:] = np.clip(
            np.where(area_ok, np.diff(bbox_area_norm, axis=1) / dt[None, :], 0.0), -10.0, 10.0
        )
    ears_ok = point_mask[..., 0] & point_mask[..., 1] & point_mask[..., 2] & observation_mask
    ear_mid = 0.5 * (xy[..., 1, :] + xy[..., 2, :])
    d_nose_ear_mid = np.linalg.norm(xy[..., 0, :] - ear_mid, axis=-1) / scale_val
    head_foreshorten = np.clip(
        np.where(ears_ok, d_nose_ear_mid / (d_ear_span + 0.08), 0.0), 0.0, 4.0
    ).astype(np.float32)
    _, aspect_change_w9 = _masked_window_mean_std(bbox_aspect, observation_mask, 9)

    # 8c. Directed multi-mouse social context (8 dims)
    has_nb = directed_raw["has_neighbor"]
    nn_vec = directed_raw["nn_vec"]
    nn_norm = np.maximum(np.linalg.norm(nn_vec, axis=-1, keepdims=True), 1e-6)
    u_nn = nn_vec / nn_norm
    nn_bearing_cos = np.where(has_nb & heading_valid, np.sum(u_nn * u_f, axis=-1), 0.0).astype(np.float32)
    nn_bearing_sin = np.where(has_nb & heading_valid, np.sum(u_nn * u_r, axis=-1), 0.0).astype(np.float32)
    nn_align = np.where(
        directed_raw["nn_uf_ok"] & heading_valid, np.sum(directed_raw["nn_uf"] * u_f, axis=-1), 0.0
    ).astype(np.float32)
    nn_torso_ratio = np.clip(
        np.where(directed_raw["nn_torso_ok"], directed_raw["nn_torso"] / scale_val, 0.0), 0.0, 4.0
    ).astype(np.float32)
    nn_center_speed = np.clip(directed_raw["nn_speed"] / scale_val, 0.0, 20.0).astype(np.float32)
    nn_approach = np.clip(
        np.where(directed_raw["nn_vel_ok"], -np.sum(directed_raw["nn_vel"] * u_nn, axis=-1) / scale_val, 0.0),
        -10.0,
        10.0,
    ).astype(np.float32)

    v3_extra = np.stack(
        [
            nose_accel,
            ear_zcr_w9,
            ear_zcr_w25,
            nose_tort_w9,
            nose_tort_w25,
            hb_yaw_w9,
            bbox_area_norm,
            d_bbox_area_dt,
            head_foreshorten,
            aspect_change_w9,
            directed_raw["crowd_1p5"],
            directed_raw["crowd_2p5"],
            nn_bearing_cos,
            nn_bearing_sin,
            nn_align,
            nn_torso_ratio,
            nn_center_speed,
            nn_approach,
        ],
        axis=-1,
    ).astype(np.float32)

    features = np.concatenate(
        [
            ego_local.reshape(n, t, 14),
            conf_masked,
            pmask_f,
            ego_deriv.reshape(n, t, 14),
            deriv_mask.astype(np.float32),
            kinematics,
            geometry,
            micro,
            social_f,
            wall_f,
            vis_f,
            vis_smooth,
            v3_extra,
        ],
        axis=-1,
    ).astype(np.float32)

    if features.shape[-1] != FEATURE_DIM_V3 or not np.isfinite(features).all():
        raise ValueError(f"Invalid V3 features shape/finiteness: {features.shape}")
    features[~observation_mask] = 0.0
    return features


def augment_features_v3_fast(
    sample: dict[str, Any],
    rng: np.random.Generator,
    aug_cfg: dict[str, Any],
    *,
    train_crop_frames: int | None = None,
    variable_crop_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Fixed mathematically faithful V3 augmentation on 117-dim features + optional ROI/vis metadata."""
    out = dict(sample)
    feats = sample["features"].numpy().copy()
    obs = sample["observation_mask"].numpy().copy()
    ts = sample["time"].numpy().copy()
    ft = sample["frame_targets"].numpy().copy()
    fk = sample["frame_known"].numpy().copy()
    fw = sample["frame_weight"].numpy().copy() if "frame_weight" in sample else None
    vis_emb = sample["vis_features"].numpy().copy() if "vis_features" in sample else None
    roi_idx = sample["roi_frame_idx"].numpy().copy() if "roi_frame_idx" in sample else None
    sb_fids = sample["source_behavior_frame_ids"].numpy().copy() if "source_behavior_frame_ids" in sample else None
    n, t, d = feats.shape
    if vis_emb is not None and vis_emb.shape[0] < n:
        vis_emb = np.pad(vis_emb, ((0, n - vis_emb.shape[0]), (0, 0), (0, 0)))
    assert d == FEATURE_DIM_V3, f"Expected {FEATURE_DIM_V3}, got {d}"

    # 1. Variable-length or fixed contiguous crop (breaks trimmed clip-length shortcut)
    crop_start, crop_end = 0, t
    target_crop = train_crop_frames
    if variable_crop_range is not None and t > int(variable_crop_range[0]):
        lo_c, hi_c = int(variable_crop_range[0]), min(t, int(variable_crop_range[1]))
        if hi_c > lo_c and float(rng.random()) < float(aug_cfg.get("var_crop_prob", 0.55)):
            target_crop = int(rng.integers(lo_c, hi_c + 1))

    if target_crop is not None and t > int(target_crop):
        crop_len = int(target_crop)
        max_start = t - crop_len
        pos_mask = (ft > 0.5) & fk
        pos_t = np.flatnonzero(pos_mask.any(axis=(0, 2)))
        if pos_t.size > 0 and float(rng.random()) < 0.65:
            anchor_t = int(rng.choice(pos_t))
            lo = max(0, anchor_t - crop_len + 1)
            hi = min(max_start, anchor_t)
            start = int(rng.integers(lo, hi + 1)) if hi >= lo else 0
        else:
            start = int(rng.integers(0, max_start + 1))
        end = start + crop_len
        crop_start, crop_end = start, end
        feats = feats[:, start:end]
        obs = obs[:, start:end]
        ts = ts[start:end] - ts[start]
        ft = ft[:, start:end]
        fk = fk[:, start:end]
        if fw is not None:
            fw = fw[:, start:end]
        if vis_emb is not None:
            vis_emb = vis_emb[:, start:end]
        if roi_idx is not None:
            roi_idx = roi_idx[start:end]
        if sb_fids is not None:
            sb_fids = sb_fids[:, start:end]
        t = crop_len

    mirrored = False
    if float(rng.random()) < float(aug_cfg.get("aug_prob", 0.7)):
        # 2. Horizontal mirror in ego-centric coordinates (exact on all 117 pose/social dims)
        if float(rng.random()) < float(aug_cfg.get("mirror_prob", 0.5)):
            mirrored = True
            el = feats[:, :, 0:14].reshape(n, t, 7, 2)[:, :, _V3_KP_SWAP, :]
            feats[:, :, 0:14] = el.reshape(n, t, 14)
            feats[:, :, 14:21] = feats[:, :, 14:21][:, :, _V3_KP_SWAP]
            feats[:, :, 21:28] = feats[:, :, 21:28][:, :, _V3_KP_SWAP]
            ed = feats[:, :, 28:42].reshape(n, t, 7, 2)[:, :, _V3_KP_SWAP, :]
            feats[:, :, 28:42] = ed.reshape(n, t, 14)
            feats[:, :, 42:49] = feats[:, :, 42:49][:, :, _V3_KP_SWAP]
            feats[:, :, _V3_MIRROR_NEG_IDX] *= -1.0
            if "vis_features_mirror" in sample:
                vm = sample["vis_features_mirror"].numpy()[:, crop_start:crop_end].copy()
                if vm.shape[0] < n:
                    vm = np.pad(vm, ((0, n - vm.shape[0]), (0, 0), (0, 0)))
                vis_emb = vm

        # 3. Tightened uniform scale jitter (preserves torso_ratio separation)
        lo_s, hi_s = aug_cfg.get("scale_jitter_range", [0.90, 1.10])
        s_jit = float(rng.uniform(float(lo_s), float(hi_s)))
        if s_jit != 1.0:
            inv_s = 1.0 / s_jit
            feats[:, :, _V3_SCALE_POW1_ONLY_IDX] *= inv_s
            feats[:, :, _V3_SCALE_POW2_IDX] *= inv_s * inv_s

        # 4. Smooth linear temporal speed stretch
        if t >= 12 and float(rng.random()) < float(aug_cfg.get("speed_prob", 0.35)):
            lo_sp, hi_sp = aug_cfg.get("speed_range", [0.88, 1.12])
            factor = float(rng.uniform(float(lo_sp), float(hi_sp)))
            new_t = max(8, int(round(t / factor)))
            if new_t != t:
                pos = np.linspace(0.0, float(t - 1), new_t)
                idx_nn = np.clip(np.round(pos).astype(np.int64), 0, t - 1)
                lo_idx = np.floor(pos).astype(np.int64)
                hi_idx = np.minimum(lo_idx + 1, t - 1)
                both_obs = obs[:, lo_idx] & obs[:, hi_idx]
                f_lin = _linear_resample_time(feats, pos)
                feats = np.where(both_obs[..., None], f_lin, feats[:, idx_nn])
                for m_sl in (slice(21, 28), slice(42, 49)):
                    feats[:, :, m_sl] = (feats[:, :, m_sl] >= 0.5).astype(np.float32)
                for m_i in (50, 52, 56, 58, 60, 62, 64, 67, 86, 96):
                    feats[:, :, m_i] = (feats[:, :, m_i] >= 0.5).astype(np.float32)
                feats[:, :, _V3_SPEED_POW1_IDX] *= factor
                feats[:, :, _V3_SPEED_POW2_IDX] *= factor * factor
                obs = obs[:, idx_nn]
                ft = ft[:, idx_nn]
                fk = fk[:, idx_nn]
                if fw is not None:
                    fw = fw[:, idx_nn]
                if vis_emb is not None:
                    v_lin = _linear_resample_time(vis_emb, pos)
                    vis_emb = np.where(both_obs[..., None], v_lin, vis_emb[:, idx_nn])
                if roi_idx is not None:
                    roi_idx = roi_idx[idx_nn]
                if sb_fids is not None:
                    sb_fids = sb_fids[:, idx_nn]
                dt_step = float(np.median(np.diff(ts))) if t > 1 else (1.0 / 30.0)
                ts = np.arange(new_t, dtype=np.float32) * dt_step
                t = new_t

        # 5. Mild contrast jitter on raw visual diff channels ONLY (never zero out 97,98!)
        vis_ok = feats[:, :, 96] > 0.5
        if vis_ok.any():
            v_sc = float(rng.uniform(0.90, 1.10))
            for vi in (89, 90, 91, 92, 93, 94, 95):
                feats[:, :, vi] = np.where(vis_ok, feats[:, :, vi] * v_sc, 0.0)
            for vi in (97, 98):
                feats[:, :, vi] = feats[:, :, vi] * v_sc

        # 6. Bug-fixed validity-masked Gaussian noise (honors config noise_std!)
        f_noise = float(aug_cfg.get("noise_std", aug_cfg.get("feature_noise_std", 0.008)))
        if f_noise > 0.0:
            pm = feats[:, :, 21:28] > 0.5
            dm = feats[:, :, 42:49] > 0.5
            sm = feats[:, :, 52] > 0.5
            noise_pt = rng.normal(0.0, f_noise, size=(n, t, 7, 2)).astype(np.float32)
            feats[:, :, 0:14] += np.where(pm[..., None], noise_pt, 0.0).reshape(n, t, 14)
            noise_dr = rng.normal(0.0, f_noise, size=(n, t, 7, 2)).astype(np.float32)
            feats[:, :, 28:42] += np.where(dm[..., None], noise_dr, 0.0).reshape(n, t, 14)
            feats[:, :, _V3_SPEED_VALID_NOISE_IDX] += np.where(
                sm[..., None],
                rng.normal(0.0, f_noise, size=(n, t, len(_V3_SPEED_VALID_NOISE_IDX))).astype(np.float32),
                0.0,
            )
            feats[:, :, _V3_OBS_NOISE_IDX] += np.where(
                obs[..., None],
                rng.normal(0.0, f_noise, size=(n, t, len(_V3_OBS_NOISE_IDX))).astype(np.float32),
                0.0,
            )

        # 7. Short single-keypoint burst occlusion
        if t >= 5 and float(rng.random()) < float(aug_cfg.get("burst_drop_prob", 0.06)):
            mi = int(rng.integers(0, n))
            kp_i = int(rng.integers(0, 7))
            dur = int(rng.integers(3, min(7, t) + 1))
            st_f = int(rng.integers(0, t - dur + 1))
            feats[mi, st_f : st_f + dur, 2 * kp_i : 2 * kp_i + 2] = 0.0
            feats[mi, st_f : st_f + dur, 14 + kp_i] = 0.0
            feats[mi, st_f : st_f + dur, 21 + kp_i] = 0.0
            feats[mi, st_f : st_f + dur, 28 + 2 * kp_i : 30 + 2 * kp_i] = 0.0
            feats[mi, st_f : st_f + dur, 42 + kp_i] = 0.0

    feats[~obs] = 0.0
    out["xy"] = torch.zeros((n, t, 7, 2), dtype=torch.float32)
    out["confidence"] = torch.zeros((n, t, 7), dtype=torch.float32)
    out["point_mask"] = torch.zeros((n, t, 7), dtype=torch.bool)
    out["features"] = torch.from_numpy(feats.astype(np.float32))
    out["observation_mask"] = torch.from_numpy(obs)
    out["time"] = torch.from_numpy(ts.astype(np.float32))
    out["frame_targets"] = torch.from_numpy(ft)
    out["frame_known"] = torch.from_numpy(fk)
    out["mirrored"] = mirrored
    if fw is not None:
        out["frame_weight"] = torch.from_numpy(fw)
    if vis_emb is not None:
        vis_emb[~obs] = 0.0
        out["vis_features"] = torch.from_numpy(vis_emb.astype(np.float32))
        out.pop("vis_features_mirror", None)
    if roi_idx is not None:
        out["roi_frame_idx"] = torch.from_numpy(roi_idx)
    if sb_fids is not None:
        sb_fids = np.where(obs, sb_fids, -1)
        out["source_behavior_frame_ids"] = torch.from_numpy(sb_fids)
    return out


def compute_train_overlap_weights(train_samples: list[dict[str, Any]]) -> dict[str, int]:
    """Mask contradictory pos-vs-neg global-frame overlaps and downweight duplicate positives in TRAIN ONLY.

    Mutates copies/fields on ``train_samples`` in-place:
      - Contradictory pos-vs-neg same-(source_video, mouse_id, global_frame) overlaps -> ``frame_known = False``
      - Nested duplicate positive occurrences (cnt > 1) -> ``frame_weight = 1.0 / cnt``
    Validation samples must NEVER be passed to this function.
    """
    occ_pos: dict[tuple[str, int, int, int], int] = {}
    occ_neg: dict[tuple[str, int, int, int], int] = {}

    for s in train_samples:
        sv = str(s.get("source_video") or "")
        s_start = int(s.get("source_start_frame", -1))
        if not sv or s_start < 0:
            continue
        ft = s["frame_targets"].numpy()
        fk = s["frame_known"].numpy()
        ids = s["ids"]
        n, t, _ = ft.shape
        for mi in range(n):
            mid = int(ids[mi])
            for lt in range(t):
                gf = s_start + lt
                for cls_k in range(2):
                    if not fk[mi, lt, cls_k]:
                        continue
                    key = (sv, mid, gf, cls_k)
                    if ft[mi, lt, cls_k] > 0.5:
                        occ_pos[key] = occ_pos.get(key, 0) + 1
                    else:
                        occ_neg[key] = occ_neg.get(key, 0) + 1

    masked_contradictions = 0
    dedup_pos_frames = 0
    for s in train_samples:
        ft = s["frame_targets"].numpy()
        fk = s["frame_known"].numpy().copy()
        fw = np.ones_like(ft, dtype=np.float32)
        sv = str(s.get("source_video") or "")
        s_start = int(s.get("source_start_frame", -1))
        if sv and s_start >= 0:
            ids = s["ids"]
            n, t, _ = ft.shape
            for mi in range(n):
                mid = int(ids[mi])
                for lt in range(t):
                    gf = s_start + lt
                    for cls_k in range(2):
                        if not fk[mi, lt, cls_k]:
                            continue
                        key = (sv, mid, gf, cls_k)
                        p_cnt = occ_pos.get(key, 0)
                        n_cnt = occ_neg.get(key, 0)
                        if p_cnt > 0 and n_cnt > 0:
                            fk[mi, lt, cls_k] = False
                            fw[mi, lt, cls_k] = 0.0
                            masked_contradictions += 1
                        elif p_cnt > 1 and ft[mi, lt, cls_k] > 0.5:
                            fw[mi, lt, cls_k] = 1.0 / float(p_cnt)
                            dedup_pos_frames += 1
        s["frame_known"] = torch.from_numpy(fk)
        s["frame_weight"] = torch.from_numpy(fw)

    return {
        "masked_contradiction_entries": masked_contradictions,
        "dedup_positive_entries": dedup_pos_frames,
    }


def stitch_same_domain_samples(
    samples: list[dict[str, Any]],
    rng: np.random.Generator,
    max_total_frames: int = 360,
) -> dict[str, Any]:
    """Concatenate 2 same-(session_id, resolution) single-mouse training items to teach onset/offset boundaries."""
    base = dict(samples[0])
    if len(samples) < 2:
        return base
    # Only stitch when mouse count == 1 on all pieces (supervised mouse tracks in corpus)
    if any(s["features"].shape[0] != 1 for s in samples):
        return base

    pieces = []
    tot = 0
    for s in samples:
        lt = int(s["features"].shape[1])
        if pieces and tot + lt > max_total_frames:
            # Trim excess tail from second piece if needed while keeping >= 24 frames
            rem = max_total_frames - tot
            if rem < 24:
                break
            trimmed = dict(s)
            for k in ("features", "observation_mask", "frame_targets", "frame_known", "frame_weight", "vis_features", "vis_features_mirror"):
                if k in trimmed:
                    trimmed[k] = trimmed[k][:, :rem] if trimmed[k].ndim >= 2 else trimmed[k]
            if "time" in trimmed:
                trimmed["time"] = trimmed["time"][:rem]
            pieces.append(trimmed)
            tot += rem
            break
        pieces.append(s)
        tot += lt

    if len(pieces) < 2:
        return base

    out = dict(pieces[0])
    out["features"] = torch.cat([p["features"] for p in pieces], dim=1)
    out["observation_mask"] = torch.cat([p["observation_mask"] for p in pieces], dim=1)
    out["frame_targets"] = torch.cat([p["frame_targets"] for p in pieces], dim=1)
    out["frame_known"] = torch.cat([p["frame_known"] for p in pieces], dim=1)
    if all("frame_weight" in p for p in pieces):
        out["frame_weight"] = torch.cat([p["frame_weight"] for p in pieces], dim=1)
    if all("vis_features" in p for p in pieces):
        out["vis_features"] = torch.cat([p["vis_features"] for p in pieces], dim=1)
    if all("vis_features_mirror" in p for p in pieces):
        out["vis_features_mirror"] = torch.cat([p["vis_features_mirror"] for p in pieces], dim=1)
    dt_step = float(torch.diff(pieces[0]["time"]).median()) if pieces[0]["time"].numel() > 1 else (1.0 / 30.0)
    out["time"] = torch.arange(out["features"].shape[1], dtype=torch.float32) * dt_step
    out["xy"] = torch.zeros((1, out["features"].shape[1], 7, 2), dtype=torch.float32)
    out["confidence"] = torch.zeros((1, out["features"].shape[1], 7), dtype=torch.float32)
    out["point_mask"] = torch.zeros((1, out["features"].shape[1], 7), dtype=torch.bool)

    if all("source_behavior_idx" in p for p in pieces):
        # Store per-frame source behavior IDs if stitched
        per_frame_sb = torch.cat(
            [
                torch.full((1, int(p["features"].shape[1])), int(p["source_behavior_idx"]), dtype=torch.long)
                for p in pieces
            ],
            dim=1,
        )
        out["source_behavior_frame_ids"] = per_frame_sb
    return out


def smooth_heading_circular(theta: np.ndarray, valid: np.ndarray, window: int = 5) -> np.ndarray:
    """5-frame circular moving average of heading angle to suppress frame-to-frame Attack jitter."""
    if window <= 1 or theta.size == 0:
        return theta.astype(np.float32)
    c = np.where(valid, np.cos(theta), 0.0)[None, :]
    s = np.where(valid, np.sin(theta), 0.0)[None, :]
    m = valid[None, :]
    mc, _ = _masked_window_mean_std(c, m, window)
    ms, _ = _masked_window_mean_std(s, m, window)
    out = np.arctan2(ms[0], mc[0])
    return np.where(valid, out, theta).astype(np.float32)


def build_anchor_roi_batch_gpu(
    gray_seq: torch.Tensor,
    kp_in_crop: torch.Tensor,
    kp_mask: torch.Tensor,
    theta_rad: torch.Tensor,
    obs_mask: torch.Tensor,
    anchor_indices: torch.Tensor,
    *,
    fov_scale_ratio: float = 3.3 / 4.6,
    out_size: int = 128,
    blur_downscale: float | None = None,
    noise_std: float = 0.0,
    mirror_lr: bool = False,
) -> torch.Tensor:
    """Warp ``[t-1, t, t+1]`` anchor-stabilized grayscale frames + target Gaussian mask on GPU.

    ``gray_seq``: ``[T, H_src, W_src]`` float32 in ``[0, 1]`` centered on anchor mouse.
    ``kp_in_crop``: ``[T, 7, 2]`` in normalized ``[-1, 1]`` source-crop coords.
    ``theta_rad``: ``[T]`` body heading radians (0 = +x). Head rotates to UP (`-y`).
    Returns ``[K, 4, out_size, out_size]`` with channels:
      0: normalized ``gray_t`` (z-scored inside crop)
      1: ``gray_t - gray_{t-1}``
      2: ``gray_{t+1} - gray_t``
      3: target Gaussian 7-keypoint soft mask in ``[0, 1]``
    """
    device = gray_seq.device
    t_total, _, _ = gray_seq.shape
    k_cnt = int(anchor_indices.numel())
    if k_cnt == 0:
        return gray_seq.new_zeros((0, 4, out_size, out_size))

    idx_c = anchor_indices.clamp(0, t_total - 1)
    idx_p = (anchor_indices - 1).clamp(0, t_total - 1)
    idx_n = (anchor_indices + 1).clamp(0, t_total - 1)
    triplet = torch.stack([gray_seq[idx_p], gray_seq[idx_c], gray_seq[idx_n]], dim=1)  # [K, 3, H, W]

    # Head-up rotation: theta -> angle_rot so heading points to (0, -1) in image coords
    ang = theta_rad[idx_c] + (math.pi * 0.5)
    ca = torch.cos(ang) * fov_scale_ratio
    sa = torch.sin(ang) * fov_scale_ratio
    # Inverse affine matrix from output [-1,1] -> input [-1,1]
    theta_mat = torch.zeros((k_cnt, 2, 3), device=device, dtype=torch.float32)
    theta_mat[:, 0, 0] = ca
    theta_mat[:, 0, 1] = -sa
    theta_mat[:, 1, 0] = sa
    theta_mat[:, 1, 1] = ca

    grid = F.affine_grid(theta_mat, size=(k_cnt, 3, out_size, out_size), align_corners=False)
    warped = F.grid_sample(triplet, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if mirror_lr:
        warped = torch.flip(warped, dims=(-1,))

    if blur_downscale is not None and 0.3 <= blur_downscale < 0.99:
        mid_sz = max(24, int(round(out_size * blur_downscale)))
        warped = F.interpolate(warped, size=(mid_sz, mid_sz), mode="bilinear", align_corners=False)
        warped = F.interpolate(warped, size=(out_size, out_size), mode="bilinear", align_corners=False)
    if noise_std > 0.0:
        warped = (warped + torch.randn_like(warped) * noise_std).clamp(0.0, 1.0)

    # Local crop z-score normalization neutralizes cross-camera luminance & tint shifts
    center_img = warped[:, 1:2]
    mean_c = center_img.mean(dim=(-2, -1), keepdim=True)
    std_c = center_img.std(dim=(-2, -1), keepdim=True).clamp_min(0.06)
    g_prev = (warped[:, 0:1] - mean_c) / std_c
    g_curr = (warped[:, 1:2] - mean_c) / std_c
    g_next = (warped[:, 2:3] - mean_c) / std_c
    diff_prev = (g_curr - g_prev).clamp(-4.0, 4.0)
    diff_next = (g_next - g_curr).clamp(-4.0, 4.0)

    # Build target-mouse Gaussian mask in rotated [-1, 1] coords
    kp_a = kp_in_crop[idx_c]  # [K, 7, 2]
    km_a = kp_mask[idx_c]  # [K, 7]
    rot_c = torch.cos(-ang)[:, None]
    rot_s = torch.sin(-ang)[:, None]
    inv_s = 1.0 / max(fov_scale_ratio, 1e-4)
    kx = (kp_a[..., 0] * rot_c - kp_a[..., 1] * rot_s) * inv_s
    ky = (kp_a[..., 0] * rot_s + kp_a[..., 1] * rot_c) * inv_s
    if mirror_lr:
        kx = -kx

    coords = torch.linspace(-1.0, 1.0, out_size, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    d2 = (xx[None, None] - kx[..., None, None]) ** 2 + (yy[None, None] - ky[..., None, None]) ** 2
    sigma2 = 0.018
    gauss = torch.exp(-d2 / (2.0 * sigma2)) * km_a[..., None, None].to(torch.float32)
    target_mask = gauss.max(dim=1, keepdim=True).values.clamp(0.0, 1.0)

    valid_k = obs_mask[idx_c].to(torch.float32)[:, None, None, None]
    out = torch.cat([g_curr.clamp(-4.0, 4.0), diff_prev, diff_next, target_mask], dim=1) * valid_k
    return out
