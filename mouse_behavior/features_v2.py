"""V2-Full 99-dim ego-centric, scale-normalized, social, spatial, and visual features."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch


FEATURE_DIM_V2 = 99
# Canonical keypoint order:
# 0: nose, 1: left_ear, 2: right_ear, 3: base_of_neck, 4: left_hip, 5: right_hip, 6: base_of_tail
LEFT_RIGHT_SWAP = (0, 2, 1, 3, 5, 4, 6)


def _masked_window_mean_std(
    values: np.ndarray,
    mask: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Centered masked moving mean and std along time axis ``[N, T]``."""
    n, t = values.shape
    half = window // 2
    valid_f = mask.astype(np.float64)
    x = np.where(mask, values.astype(np.float64), 0.0)
    x2 = x * x

    def _win_sum(arr: np.ndarray) -> np.ndarray:
        padded = np.pad(arr, ((0, 0), (half, half)), mode="constant", constant_values=0.0)
        cs = np.concatenate([np.zeros((n, 1), dtype=np.float64), np.cumsum(padded, axis=1)], axis=1)
        return cs[:, window:] - cs[:, :-window]

    cnt = _win_sum(valid_f)
    s1 = _win_sum(x)
    s2 = _win_sum(x2)
    mean = np.where(cnt > 0.0, s1 / np.maximum(cnt, 1.0), 0.0)
    var = np.where(cnt >= 2.0, np.maximum(s2 / np.maximum(cnt, 1.0) - mean * mean, 0.0), 0.0)
    std = np.sqrt(var)
    return mean.astype(np.float32), std.astype(np.float32)


def compute_clip_scale_and_social(
    xy: np.ndarray,
    point_mask: np.ndarray,
    observation_mask: np.ndarray,
    boxes_norm: np.ndarray,
    timestamps: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Compute clip-wide scale from all mice and 6-dim social context per mouse/frame.

    Returns ``(clip_scale, social[N, T, 6])``:
      0: min_center_prox
      1: min_nose_to_other_center_prox
      2: min_other_nose_to_my_center_prox
      3: min_nose_to_other_tail_prox
      4: min_neighbor_rel_speed (normalized by 5 * clip_scale, clipped [0, 3])
      5: has_neighbor_obs
    """
    n, t = observation_mask.shape
    body_ok = point_mask[..., 3] & point_mask[..., 6] & observation_mask
    clip_scale = 0.0
    if body_ok.any():
        torso_len = np.linalg.norm(xy[..., 3, :] - xy[..., 6, :], axis=-1)
        valid_vals = torso_len[body_ok]
        valid_vals = valid_vals[np.isfinite(valid_vals) & (valid_vals > 1e-6)]
        if valid_vals.size > 0:
            clip_scale = float(np.percentile(valid_vals, 80))

    if clip_scale <= 1e-4:
        bw = np.maximum(boxes_norm[..., 2] - boxes_norm[..., 0], 0.0)
        bh = np.maximum(boxes_norm[..., 3] - boxes_norm[..., 1], 0.0)
        diag = np.hypot(bw, bh)
        ok_diag = observation_mask & np.isfinite(diag) & (diag > 1e-6)
        if ok_diag.any():
            clip_scale = 0.5 * float(np.percentile(diag[ok_diag], 80))
    clip_scale = max(float(clip_scale), 1e-4)

    social = np.zeros((n, t, 6), dtype=np.float32)
    if n < 2 or t == 0:
        return clip_scale, social

    box_center = 0.5 * (boxes_norm[..., :2] + boxes_norm[..., 2:])
    anchor_center = 0.5 * (xy[..., 3, :] + xy[..., 6, :])
    centers = np.where(body_ok[..., None], anchor_center, box_center)  # [N, T, 2]
    noses = xy[..., 0, :]
    tails = xy[..., 6, :]
    nose_ok = point_mask[..., 0] & observation_mask
    tail_ok = point_mask[..., 6] & observation_mask

    c_t = np.transpose(centers, (1, 0, 2))  # [T, N, 2]
    n_t = np.transpose(noses, (1, 0, 2))
    tl_t = np.transpose(tails, (1, 0, 2))
    obs_t = observation_mask.T  # [T, N]
    nok_t = nose_ok.T
    tok_t = tail_ok.T

    eye_excl = ~np.eye(n, dtype=bool)[None, :, :]  # [1, N, N]

    def _min_prox(
        src_pts: np.ndarray,
        src_ok: np.ndarray,
        dst_pts: np.ndarray,
        dst_ok: np.ndarray,
        tau: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        diff = src_pts[:, :, None, :] - dst_pts[:, None, :, :]  # [T, N, N, 2]
        dist = np.linalg.norm(diff, axis=-1)
        valid_pair = src_ok[:, :, None] & dst_ok[:, None, :] & eye_excl
        dist_masked = np.where(valid_pair, dist, np.inf)
        min_idx = dist_masked.argmin(axis=-1)  # [T, N]
        min_d = np.take_along_axis(dist_masked, min_idx[..., None], axis=-1)[..., 0]
        has_valid = valid_pair.any(axis=-1)
        prox = np.where(has_valid, np.exp(-min_d / max(tau, 1e-6)), 0.0)
        return prox.T.astype(np.float32), min_idx

    valid_neighbor_pair = obs_t[:, :, None] & obs_t[:, None, :] & eye_excl
    has_neighbor = valid_neighbor_pair.any(axis=-1).T.astype(np.float32)

    p_cc, nn_idx = _min_prox(c_t, obs_t, c_t, obs_t, 2.0 * clip_scale)
    p_nc, _ = _min_prox(n_t, nok_t, c_t, obs_t, 1.5 * clip_scale)
    p_cn, _ = _min_prox(c_t, obs_t, n_t, nok_t, 1.5 * clip_scale)
    p_nt, _ = _min_prox(n_t, nok_t, tl_t, tok_t, 1.5 * clip_scale)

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
        t_grid = np.arange(t)[:, None]
        nn_vel = vel[t_grid, nn_idx]  # [T, N, 2]
        nn_vel_valid = vel_valid[t_grid, nn_idx]
        pair_vel_ok = vel_valid & nn_vel_valid & has_neighbor.T.astype(bool)
        dv = np.linalg.norm(vel - nn_vel, axis=-1) / (5.0 * clip_scale)
        rel_speed = np.clip(np.where(pair_vel_ok, dv, 0.0), 0.0, 3.0).T.astype(np.float32)

    social[..., 0] = p_cc
    social[..., 1] = p_nc
    social[..., 2] = p_cn
    social[..., 3] = p_nt
    social[..., 4] = rel_speed
    social[..., 5] = has_neighbor
    social[~observation_mask] = 0.0
    return clip_scale, social


def compute_wall_context(
    xy: np.ndarray,
    point_mask: np.ndarray,
    observation_mask: np.ndarray,
    boxes_norm: np.ndarray,
    clip_scale: float,
    frame_bounds_norm: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Compute 2-dim arena/frame boundary proximity ``[N, T, 2]``."""
    n, t = observation_mask.shape
    wall = np.zeros((n, t, 2), dtype=np.float32)
    if t == 0 or not observation_mask.any():
        return wall
    body_ok = point_mask[..., 3] & point_mask[..., 6] & observation_mask
    box_center = 0.5 * (boxes_norm[..., :2] + boxes_norm[..., 2:])
    anchor_center = 0.5 * (xy[..., 3, :] + xy[..., 6, :])
    centers = np.where(body_ok[..., None], anchor_center, box_center)
    obs_pts = centers[observation_mask]
    xmin, ymin = obs_pts.min(axis=0)
    xmax, ymax = obs_pts.max(axis=0)

    d_env = np.minimum(
        np.minimum(centers[..., 0] - xmin, xmax - centers[..., 0]),
        np.minimum(centers[..., 1] - ymin, ymax - centers[..., 1]),
    )
    d_env = np.maximum(d_env, 0.0)
    wall[..., 0] = np.exp(-d_env / max(1.5 * clip_scale, 1e-4))

    fw, fh = float(frame_bounds_norm[0]), float(frame_bounds_norm[1])
    d_frm = np.minimum(
        np.minimum(centers[..., 0], fw - centers[..., 0]),
        np.minimum(centers[..., 1], fh - centers[..., 1]),
    )
    d_frm = np.maximum(d_frm, 0.0)
    wall[..., 1] = np.exp(-d_frm / max(2.0 * clip_scale, 1e-4))
    wall[~observation_mask] = 0.0
    return wall.astype(np.float32)


def _crop_bounds(cx: float, cy: float, half: int, w: int, h: int) -> tuple[int, int, int, int] | None:
    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(w, int(round(cx + half)))
    y2 = min(h, int(round(cy + half)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2


def extract_visual_motion_features(
    video_path: str | Path | None,
    raw_xy: np.ndarray,
    point_mask: np.ndarray,
    observation_mask: np.ndarray,
    boxes: np.ndarray,
    frame_count: int,
) -> np.ndarray:
    """Extract 8-dim illumination-normalized local crop motion features from ``clip.mp4``."""
    n, t = observation_mask.shape
    vis = np.zeros((n, t, 8), dtype=np.float32)
    if video_path is None or t < 2 or not observation_mask.any():
        return vis
    vpath = Path(video_path)
    if not vpath.is_file():
        return vis
    try:
        import cv2
    except ImportError:
        return vis

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        return vis

    prev_gray: np.ndarray | None = None
    try:
        for f_idx in range(min(t, int(frame_count))):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            h, w = gray.shape[:2]
            if prev_gray is not None and prev_gray.shape == gray.shape:
                for i in range(n):
                    if not (observation_mask[i, f_idx] and observation_mask[i, f_idx - 1]):
                        continue
                    bx1, by1, bx2, by2 = boxes[i, f_idx]
                    x1 = max(0, int(math.floor(bx1)))
                    y1 = max(0, int(math.floor(by1)))
                    x2 = min(w, int(math.ceil(bx2)))
                    y2 = min(h, int(math.ceil(by2)))
                    if x2 - x1 < 6 or y2 - y1 < 6:
                        continue
                    crop_curr = gray[y1:y2, x1:x2]
                    crop_prev = prev_gray[y1:y2, x1:x2]
                    diff_u8 = cv2.absdiff(crop_curr, crop_prev).astype(np.float32)
                    crop_std = float(crop_curr.std())
                    denom = crop_std + 15.0

                    bbox_diff_mean = min(float(diff_u8.mean()) / denom, 5.0)
                    bbox_diff_std = min(float(diff_u8.std()) / denom, 5.0)
                    rad = max(6, int(round(0.35 * max(x2 - x1, y2 - y1))))

                    if point_mask[i, f_idx, 0]:
                        hx, hy = float(raw_xy[i, f_idx, 0, 0]), float(raw_xy[i, f_idx, 0, 1])
                    elif point_mask[i, f_idx, 3]:
                        hx, hy = float(raw_xy[i, f_idx, 3, 0]), float(raw_xy[i, f_idx, 3, 1])
                    else:
                        hx, hy = 0.5 * (x1 + x2), float(y1) + 0.35 * (y2 - y1)
                    hb = _crop_bounds(hx, hy, rad, w, h)
                    if hb is not None:
                        hx1, hy1, hx2, hy2 = hb
                        h_curr = gray[hy1:hy2, hx1:hx2].astype(np.float32)
                        h_diff = cv2.absdiff(gray[hy1:hy2, hx1:hx2], prev_gray[hy1:hy2, hx1:hx2]).astype(np.float32)
                        head_diff = min(float(h_diff.mean()) / denom, 5.0)
                        gx = np.abs(h_curr[:, 1:] - h_curr[:, :-1])
                        gy = np.abs(h_curr[1:, :] - h_curr[:-1, :])
                        grad_e = min(0.5 * (float(gx.mean()) + float(gy.mean())) / denom, 5.0)
                    else:
                        head_diff = bbox_diff_mean
                        grad_e = 0.0

                    if point_mask[i, f_idx, 3] and point_mask[i, f_idx, 6]:
                        bcx = 0.5 * float(raw_xy[i, f_idx, 3, 0] + raw_xy[i, f_idx, 6, 0])
                        bcy = 0.5 * float(raw_xy[i, f_idx, 3, 1] + raw_xy[i, f_idx, 6, 1])
                    else:
                        bcx, bcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    bb = _crop_bounds(bcx, bcy, rad, w, h)
                    if bb is not None:
                        cx1, cy1, cx2, cy2 = bb
                        b_diff = cv2.absdiff(gray[cy1:cy2, cx1:cx2], prev_gray[cy1:cy2, cx1:cx2]).astype(np.float32)
                        body_diff = min(float(b_diff.mean()) / denom, 5.0)
                    else:
                        body_diff = bbox_diff_mean

                    ratio = min(float(math.log1p(head_diff / (body_diff + 0.05))), 4.0)
                    contrast = min(crop_std / 64.0, 3.0)
                    vis[i, f_idx] = (
                        bbox_diff_mean,
                        bbox_diff_std,
                        head_diff,
                        body_diff,
                        ratio,
                        grad_e,
                        contrast,
                        1.0,
                    )
            prev_gray = gray
    finally:
        cap.release()
    vis[~observation_mask] = 0.0
    return vis


def extract_features_v2(
    xy: np.ndarray,
    confidence: np.ndarray,
    point_mask: np.ndarray,
    observation_mask: np.ndarray,
    boxes_norm: np.ndarray,
    timestamps: np.ndarray,
    *,
    clip_scale: float | None = None,
    social_context: np.ndarray | None = None,
    wall_context: np.ndarray | None = None,
    visual_raw: np.ndarray | None = None,
    scale_jitter: float = 1.0,
) -> np.ndarray:
    """Extract 99-dim ego-centric, scale-normalized, micro-motion, social, spatial, and visual features."""
    if clip_scale is None or social_context is None:
        comp_scale, comp_social = compute_clip_scale_and_social(
            xy, point_mask, observation_mask, boxes_norm, timestamps
        )
        if clip_scale is None:
            clip_scale = comp_scale
        if social_context is None:
            social_context = comp_social

    if wall_context is None:
        wall_context = compute_wall_context(
            xy, point_mask, observation_mask, boxes_norm, float(clip_scale)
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

    # 1. Ego-centric local positions [N, T, 7, 2] -> 14
    rel = (xy - center[..., None, :]) / scale_val
    ego_f = np.sum(rel * u_f[..., None, :], axis=-1)
    ego_r = np.sum(rel * u_r[..., None, :], axis=-1)
    ego_local = np.stack([ego_f, ego_r], axis=-1)
    ego_local = np.where(point_mask[..., None], ego_local, 0.0)
    ego_local = np.clip(ego_local, -6.0, 6.0).astype(np.float32)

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

    if t > 1:
        dt = np.maximum(np.diff(timestamps).astype(np.float32), 1e-4)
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
    torso_ratio = np.where(body_anchor_valid, norm_body / scale_val, 0.0)
    torso_ratio = np.clip(torso_ratio, 0.0, 4.0).astype(np.float32)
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
        dist = np.clip(np.where(ok, dist, 0.0), 0.0, 4.0).astype(np.float32)
        return dist, ok.astype(np.float32)

    d_nose_neck, m_nn = _pair_dist(0, 3)
    ok_nc = point_mask[..., 0] & observation_mask
    d_nose_center = np.clip(
        np.where(ok_nc, np.linalg.norm(xy[..., 0, :] - center, axis=-1) / scale_val, 0.0),
        0.0,
        4.0,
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
        observation_mask,
        np.minimum(bw, bh) / np.maximum(np.maximum(bw, bh), 1e-4),
        0.0,
    ).astype(np.float32)

    geometry = np.stack(
        [
            d_nose_neck, m_nn,
            d_nose_center, m_nc,
            d_nose_tail, m_nt,
            d_ear_span, m_es,
            d_hip_width, m_hw,
            hb_cos, hb_sin, hb_ok.astype(np.float32),
            bbox_aspect,
        ],
        axis=-1,
    )

    # 6. Local masked temporal micro-motion features (w=9, w=25) -> 12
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

    # 7. Social (6) + Wall (2) + Visual (8 + 2 smoothed = 10)
    social_f = social_context.astype(np.float32)
    wall_f = wall_context.astype(np.float32)
    vis_f = np.where(observation_mask[..., None], visual_raw.astype(np.float32), 0.0)
    vis_valid = (vis_f[..., 7] > 0.5) & observation_mask
    vis_head_w9, _ = _masked_window_mean_std(vis_f[..., 2], vis_valid, 9)
    vis_ratio_w9, _ = _masked_window_mean_std(vis_f[..., 4], vis_valid, 9)
    vis_smooth = np.stack([vis_head_w9, vis_ratio_w9], axis=-1).astype(np.float32)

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
        ],
        axis=-1,
    ).astype(np.float32)

    if features.shape[-1] != FEATURE_DIM_V2 or not np.isfinite(features).all():
        raise ValueError(f"Invalid V2 features shape/finiteness: {features.shape}")
    features[~observation_mask] = 0.0
    return features


def _linear_resample_time(arr: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Linearly interpolate array ``[N, T, ...]`` at fractional frame positions ``pos``."""
    t_old = arr.shape[1]
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, t_old - 1)
    frac = (pos - lo).astype(np.float32)
    extra_dims = (1, len(pos)) + (1,) * (arr.ndim - 2)
    w_hi = frac.reshape(extra_dims)
    return ((1.0 - w_hi) * arr[:, lo] + w_hi * arr[:, hi]).astype(arr.dtype)


def augment_sample_v2(
    sample: dict[str, Any],
    rng: np.random.Generator,
    aug_cfg: dict[str, Any],
    *,
    train_crop_frames: int | None = None,
) -> dict[str, Any]:
    """Apply online temporal crop, smooth speed stretch, rotation, mirror, scale, and smooth noise."""
    out = dict(sample)
    xy = sample["xy"].numpy().copy()
    confidence = sample["confidence"].numpy().copy()
    point_mask = sample["point_mask"].numpy().copy()
    observation_mask = sample["observation_mask"].numpy().copy()
    boxes_norm = sample["boxes_norm"].numpy().copy()
    timestamps = sample["time"].numpy().copy()
    social = sample["social_context"].numpy().copy()
    wall = sample["wall_context"].numpy().copy() if "wall_context" in sample else np.zeros((xy.shape[0], xy.shape[1], 2), dtype=np.float32)
    vis = sample["visual_raw"].numpy().copy() if "visual_raw" in sample else np.zeros((xy.shape[0], xy.shape[1], 8), dtype=np.float32)
    frame_targets = sample["frame_targets"].numpy().copy()
    frame_known = sample["frame_known"].numpy().copy()
    clip_scale = float(sample["clip_scale"])

    n, t = observation_mask.shape

    # 1. Optional random contiguous temporal crop (always applied when T > train_crop_frames)
    if train_crop_frames is not None and t > int(train_crop_frames):
        crop_len = int(train_crop_frames)
        max_start = t - crop_len
        pos_mask = (frame_targets > 0.5) & frame_known
        pos_t = np.flatnonzero(pos_mask.any(axis=(0, 2)))
        if pos_t.size > 0 and float(rng.random()) < 0.65:
            anchor_t = int(rng.choice(pos_t))
            lo = max(0, anchor_t - crop_len + 1)
            hi = min(max_start, anchor_t)
            start = int(rng.integers(lo, hi + 1)) if hi >= lo else 0
        else:
            start = int(rng.integers(0, max_start + 1))
        end = start + crop_len
        xy = xy[:, start:end]
        confidence = confidence[:, start:end]
        point_mask = point_mask[:, start:end]
        observation_mask = observation_mask[:, start:end]
        boxes_norm = boxes_norm[:, start:end]
        timestamps = timestamps[start:end] - timestamps[start]
        social = social[:, start:end]
        wall = wall[:, start:end]
        vis = vis[:, start:end]
        frame_targets = frame_targets[:, start:end]
        frame_known = frame_known[:, start:end]
        t = crop_len

    apply_aug = float(rng.random()) < float(aug_cfg.get("aug_prob", 0.7))
    scale_jitter = 1.0

    if apply_aug:
        # 2. Smooth linear temporal speed stretch
        speed_prob = float(aug_cfg.get("speed_prob", 0.35))
        if t >= 12 and float(rng.random()) < speed_prob:
            lo_sp, hi_sp = aug_cfg.get("speed_range", [0.88, 1.12])
            factor = float(rng.uniform(float(lo_sp), float(hi_sp)))
            new_t = max(8, int(round(t / factor)))
            if new_t != t:
                pos = np.linspace(0.0, float(t - 1), new_t)
                idx_nn = np.clip(np.round(pos).astype(np.int64), 0, t - 1)
                lo_idx = np.floor(pos).astype(np.int64)
                hi_idx = np.minimum(lo_idx + 1, t - 1)
                both_obs = observation_mask[:, lo_idx] & observation_mask[:, hi_idx]
                xy_lin = _linear_resample_time(xy, pos)
                xy = np.where(both_obs[..., None, None], xy_lin, xy[:, idx_nn])
                boxes_norm = np.where(both_obs[..., None], _linear_resample_time(boxes_norm, pos), boxes_norm[:, idx_nn])
                confidence = _linear_resample_time(confidence, pos)
                social = _linear_resample_time(social, pos)
                wall = _linear_resample_time(wall, pos)
                vis = _linear_resample_time(vis, pos)
                point_mask = point_mask[:, idx_nn]
                observation_mask = observation_mask[:, idx_nn]
                frame_targets = frame_targets[:, idx_nn]
                frame_known = frame_known[:, idx_nn]
                dt_step = float(np.median(np.diff(timestamps))) if t > 1 else (1.0 / 30.0)
                timestamps = np.arange(new_t, dtype=np.float32) * dt_step
                t = new_t

        # 3. Horizontal mirror with canonical left/right keypoint swap
        if float(rng.random()) < float(aug_cfg.get("mirror_prob", 0.5)):
            xy[..., 0] = -xy[..., 0]
            x1 = -boxes_norm[..., 2].copy()
            x2 = -boxes_norm[..., 0].copy()
            boxes_norm[..., 0] = x1
            boxes_norm[..., 2] = x2
            swap = list(LEFT_RIGHT_SWAP)
            xy = xy[:, :, swap, :]
            confidence = confidence[:, :, swap]
            point_mask = point_mask[:, :, swap]

        # 4. Random 2D rotation
        if float(rng.random()) < float(aug_cfg.get("rotate_prob", 0.5)):
            ang = float(rng.uniform(-math.pi, math.pi))
            c, s = math.cos(ang), math.sin(ang)
            rot = np.array([[c, -s], [s, c]], dtype=np.float32)
            xy = xy @ rot.T
            corners = np.stack(
                [
                    np.stack([boxes_norm[..., 0], boxes_norm[..., 1]], axis=-1),
                    np.stack([boxes_norm[..., 2], boxes_norm[..., 1]], axis=-1),
                    np.stack([boxes_norm[..., 0], boxes_norm[..., 3]], axis=-1),
                    np.stack([boxes_norm[..., 2], boxes_norm[..., 3]], axis=-1),
                ],
                axis=2,
            )
            c_rot = corners @ rot.T
            boxes_norm = np.concatenate([c_rot.min(axis=2), c_rot.max(axis=2)], axis=-1).astype(np.float32)

        # 5. Scale jitter (0.80x ~ 1.25x simulates camera height)
        lo_s, hi_s = aug_cfg.get("scale_jitter_range", [0.80, 1.25])
        scale_jitter = float(rng.uniform(float(lo_s), float(hi_s)))

        # 6. Temporally smoothed keypoint jitter (avoids 30Hz finite-diff velocity explosion)
        noise_std = float(aug_cfg.get("noise_std", 0.008))
        if noise_std > 0.0 and t >= 5:
            raw_j = rng.normal(0.0, noise_std * clip_scale, size=xy.shape).astype(np.float32)
            padded_j = np.pad(raw_j, ((0, 0), (2, 2), (0, 0), (0, 0)), mode="edge")
            smooth_j = sum(padded_j[:, k : k + t] for k in range(5)) / 5.0
            xy = np.where(point_mask[..., None], xy + smooth_j, 0.0)
        vis_ok = vis[..., 7] > 0.5
        if vis_ok.any():
            v_scale = float(rng.uniform(0.90, 1.10))
            vis[..., :7] = np.where(vis_ok[..., None], vis[..., :7] * v_scale, 0.0)

        # 7. Mild keypoint dropout + short single-keypoint occlusion burst
        kp_drop = float(aug_cfg.get("kp_drop_prob", 0.008))
        if kp_drop > 0.0:
            drop_rand = rng.random(point_mask.shape) < kp_drop
            candidate = point_mask & (~drop_rand)
            fallback = observation_mask & (candidate.sum(axis=-1) == 0)
            point_mask = np.where(fallback[..., None], point_mask, candidate)

        burst_prob = float(aug_cfg.get("burst_drop_prob", 0.06))
        if burst_prob > 0.0 and t >= 5 and float(rng.random()) < burst_prob:
            mi = int(rng.integers(0, n))
            kp_i = int(rng.integers(0, 7))
            dur = int(rng.integers(3, min(7, t) + 1))
            st_f = int(rng.integers(0, t - dur + 1))
            candidate_slice = point_mask[mi, st_f : st_f + dur].copy()
            candidate_slice[:, kp_i] = False
            safe_rows = (~observation_mask[mi, st_f : st_f + dur]) | (candidate_slice.sum(axis=-1) >= 1)
            point_mask[mi, st_f : st_f + dur, kp_i] = np.where(
                safe_rows, False, point_mask[mi, st_f : st_f + dur, kp_i]
            )

    features = extract_features_v2(
        xy,
        confidence,
        point_mask,
        observation_mask,
        boxes_norm,
        timestamps,
        clip_scale=clip_scale,
        social_context=social,
        wall_context=wall,
        visual_raw=vis,
        scale_jitter=scale_jitter,
    )

    out["xy"] = torch.from_numpy(xy.astype(np.float32))
    out["confidence"] = torch.from_numpy(confidence.astype(np.float32))
    out["point_mask"] = torch.from_numpy(point_mask)
    out["observation_mask"] = torch.from_numpy(observation_mask)
    out["features"] = torch.from_numpy(features)
    out["time"] = torch.from_numpy(timestamps.astype(np.float32))
    out["frame_targets"] = torch.from_numpy(frame_targets)
    out["frame_known"] = torch.from_numpy(frame_known)
    return out


_FAST_SCALE_PROP_IDX = np.array(
    list(range(0, 14)) + list(range(28, 42)) + [49, 51, 53, 55, 57, 59, 61, 63] + list(range(69, 81)) + [85],
    dtype=np.int64,
)
_FAST_SPEED_PROP_IDX = np.array(
    list(range(28, 42)) + [51, 53, 54, 69, 71, 72, 75, 77, 78, 85],
    dtype=np.int64,
)
_FAST_MIRROR_NEG_IDX = np.array(
    [1, 3, 5, 7, 9, 11, 13, 29, 31, 33, 35, 37, 39, 41, 54, 66],
    dtype=np.int64,
)
_FAST_NOISE_CONT_IDX = np.array(
    list(range(0, 14)) + list(range(28, 42)) + [49, 51, 53, 54, 55, 57, 59, 61, 63, 65, 66, 68]
    + list(range(69, 81)) + [85],
    dtype=np.int64,
)
_FAST_KP_SWAP = np.array(LEFT_RIGHT_SWAP, dtype=np.int64)


def augment_features_v2_fast(
    sample: dict[str, Any],
    rng: np.random.Generator,
    aug_cfg: dict[str, Any],
    *,
    train_crop_frames: int | None = None,
) -> dict[str, Any]:
    """Fast mathematically equivalent V2 augmentation directly on precomputed 99-dim features."""
    out = dict(sample)
    feats = sample["features"].numpy().copy()
    obs = sample["observation_mask"].numpy().copy()
    ts = sample["time"].numpy().copy()
    ft = sample["frame_targets"].numpy().copy()
    fk = sample["frame_known"].numpy().copy()
    n, t, d = feats.shape
    assert d == FEATURE_DIM_V2

    # 1. Contiguous random crop
    if train_crop_frames is not None and t > int(train_crop_frames):
        crop_len = int(train_crop_frames)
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
        feats = feats[:, start:end]
        obs = obs[:, start:end]
        ts = ts[start:end] - ts[start]
        ft = ft[:, start:end]
        fk = fk[:, start:end]
        t = crop_len

    if float(rng.random()) < float(aug_cfg.get("aug_prob", 0.7)):
        # 2. Exact horizontal mirror in ego-centric coordinates
        if float(rng.random()) < float(aug_cfg.get("mirror_prob", 0.5)):
            el = feats[:, :, 0:14].reshape(n, t, 7, 2)[:, :, _FAST_KP_SWAP, :]
            feats[:, :, 0:14] = el.reshape(n, t, 14)
            feats[:, :, 14:21] = feats[:, :, 14:21][:, :, _FAST_KP_SWAP]
            feats[:, :, 21:28] = feats[:, :, 21:28][:, :, _FAST_KP_SWAP]
            ed = feats[:, :, 28:42].reshape(n, t, 7, 2)[:, :, _FAST_KP_SWAP, :]
            feats[:, :, 28:42] = ed.reshape(n, t, 14)
            feats[:, :, 42:49] = feats[:, :, 42:49][:, :, _FAST_KP_SWAP]
            feats[:, :, _FAST_MIRROR_NEG_IDX] *= -1.0

        # 3. Exact uniform scale jitter on length/velocity features
        lo_s, hi_s = aug_cfg.get("scale_jitter_range", [0.85, 1.15])
        s_jit = float(rng.uniform(float(lo_s), float(hi_s)))
        if s_jit != 1.0:
            feats[:, :, _FAST_SCALE_PROP_IDX] *= (1.0 / s_jit)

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
                # Preserve crisp binary mask channels
                for m_sl in (slice(21, 28), slice(42, 49)):
                    feats[:, :, m_sl] = (feats[:, :, m_sl] >= 0.5).astype(np.float32)
                for m_i in (50, 52, 56, 58, 60, 62, 64, 67, 86, 96):
                    feats[:, :, m_i] = (feats[:, :, m_i] >= 0.5).astype(np.float32)
                feats[:, :, _FAST_SPEED_PROP_IDX] *= factor
                obs = obs[:, idx_nn]
                ft = ft[:, idx_nn]
                fk = fk[:, idx_nn]
                dt_step = float(np.median(np.diff(ts))) if t > 1 else (1.0 / 30.0)
                ts = np.arange(new_t, dtype=np.float32) * dt_step
                t = new_t

        # 5. Mild visual contrast/diff jitter
        vis_ok = feats[:, :, 96] > 0.5
        if vis_ok.any():
            v_sc = float(rng.uniform(0.90, 1.10))
            for vi in (89, 90, 91, 92, 93, 94, 95, 97, 98):
                feats[:, :, vi] = np.where(vis_ok, feats[:, :, vi] * v_sc, 0.0)

        # 6. Mild continuous feature jitter + short single-keypoint burst occlusion
        f_noise = float(aug_cfg.get("feature_noise_std", 0.02))
        if f_noise > 0.0:
            jitter = rng.normal(0.0, f_noise, size=(n, t, len(_FAST_NOISE_CONT_IDX))).astype(np.float32)
            feats[:, :, _FAST_NOISE_CONT_IDX] += jitter

        if t >= 5 and float(rng.random()) < float(aug_cfg.get("burst_drop_prob", 0.08)):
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
    return out


def smooth_probabilities(probs: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """Apply centered masked moving-average temporal smoothing over ``probs[N, T, K]``."""
    w = int(window)
    if w <= 1:
        return probs.copy()
    if w % 2 == 0:
        raise ValueError(f"smooth_window must be odd and >= 1, got {w}")
    n, _, k = probs.shape
    half = w // 2
    valid_f = valid.astype(np.float64)[..., None]
    clean = np.where(valid[..., None], probs.astype(np.float64), 0.0)
    padded_v = np.pad(valid_f, ((0, 0), (half, half), (0, 0)), mode="constant", constant_values=0.0)
    padded_x = np.pad(clean, ((0, 0), (half, half), (0, 0)), mode="constant", constant_values=0.0)
    cs_v = np.concatenate([np.zeros((n, 1, 1), dtype=np.float64), np.cumsum(padded_v, axis=1)], axis=1)
    cs_x = np.concatenate([np.zeros((n, 1, k), dtype=np.float64), np.cumsum(padded_x, axis=1)], axis=1)
    cnt = cs_v[:, w:] - cs_v[:, :-w]
    s = cs_x[:, w:] - cs_x[:, :-w]
    out = np.where(valid[..., None] & (cnt > 0.0), s / np.maximum(cnt, 1.0), 0.0)
    return out.astype(probs.dtype)


def hysteresis_frame_mask(
    probs: np.ndarray,
    valid: np.ndarray,
    high_thresholds: float | list[float],
    low_thresholds: float | list[float],
    min_frames: int = 5,
    max_gap: int = 2,
) -> np.ndarray:
    """Decode hysteresis + observed-only gap bridging + min-duration frame mask ``[N, T, K]``."""
    n, t, k = probs.shape
    hi = [float(high_thresholds)] * k if isinstance(high_thresholds, (int, float)) else [float(x) for x in high_thresholds]
    lo = [float(low_thresholds)] * k if isinstance(low_thresholds, (int, float)) else [float(x) for x in low_thresholds]
    out = np.zeros((n, t, k), dtype=bool)
    min_len = max(1, int(min_frames))
    gap_lim = max(0, int(max_gap))

    for i in range(n):
        obs_row = valid[i]
        # Split strictly at missing observations (~obs_row) so gaps never get bridged across missingness.
        obs_ext = np.pad(obs_row, (1, 1), constant_values=False).astype(np.int8)
        blk_starts = np.flatnonzero(np.diff(obs_ext) == 1)
        blk_ends = np.flatnonzero(np.diff(obs_ext) == -1)
        for cls in range(k):
            p_cls = probs[i, :, cls]
            h_thr, l_thr = hi[cls], min(lo[cls], hi[cls])
            for bs, be in zip(blk_starts.tolist(), blk_ends.tolist()):
                cand = (p_cls[bs:be] >= l_thr).copy()
                if gap_lim > 0 and cand.size > 2:
                    # Bridge short dips strictly inside [bs, be)
                    off_ext = np.pad(~cand, (1, 1), constant_values=False).astype(np.int8)
                    gs = np.flatnonzero(np.diff(off_ext) == 1)
                    ge = np.flatnonzero(np.diff(off_ext) == -1)
                    for a, b in zip(gs.tolist(), ge.tolist()):
                        if a > 0 and b < len(cand) and (b - a) <= gap_lim:
                            cand[a:b] = True
                # Keep segments that reach high_thr and satisfy min_len
                c_ext = np.pad(cand, (1, 1), constant_values=False).astype(np.int8)
                ss = np.flatnonzero(np.diff(c_ext) == 1)
                se = np.flatnonzero(np.diff(c_ext) == -1)
                for a, b in zip(ss.tolist(), se.tolist()):
                    if (b - a) >= min_len and float(p_cls[bs + a : bs + b].max()) >= h_thr:
                        out[i, bs + a : bs + b, cls] = True
    return out


def decode_hysteresis_events(
    probability: np.ndarray,
    valid: np.ndarray,
    times: np.ndarray,
    fps: float,
    ids: list[int],
    class_names: tuple[str, ...],
    high_thresholds: float | list[float],
    low_thresholds: float | list[float],
    min_frames: int = 5,
    max_gap: int = 2,
) -> list[dict]:
    """Decode contiguous hysteresis events without bridging unobserved gaps."""
    mask = hysteresis_frame_mask(
        probability, valid, high_thresholds, low_thresholds, min_frames=min_frames, max_gap=max_gap
    )
    events = []
    for i, tid in enumerate(ids):
        for k, name in enumerate(class_names):
            active = valid[i] & mask[i, :, k]
            extended = np.pad(active, (1, 1), constant_values=False).astype(np.int8)
            starts = np.flatnonzero(np.diff(extended) == 1)
            ends = np.flatnonzero(np.diff(extended) == -1)
            for start, end in zip(starts.tolist(), ends.tolist()):
                end_time = float(times[end]) if end < len(times) else float(times[-1] + 1.0 / fps)
                events.append(
                    {
                        "behavior": name,
                        "mouse_ids": [tid],
                        "start_frame": start,
                        "end_frame_exclusive": end,
                        "start_time": float(times[start]),
                        "end_time": end_time,
                        "mean_probability": float(probability[i, start:end, k].mean()),
                    }
                )
    return events
