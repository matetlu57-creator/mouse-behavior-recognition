"""Domain-invariant spatio-temporal node, edge, and hypergraph features for group behavior."""
from __future__ import annotations

from typing import Any

import numpy as np


NODE_FEAT_DIM = 21
EDGE_FEAT_DIM = 14
HYPER_FEAT_DIM = 30


def _convex_hull_area_2d(pts: np.ndarray) -> float:
    """Compute 2D convex hull area via Andrew's monotone chain for a small point set [M, 2]."""
    n = len(pts)
    if n < 3:
        return 0.0
    # Sort lexicographically by (x, y)
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    p = pts[order]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for pt in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0.0:
            lower.pop()
        lower.append(pt)
    upper: list[np.ndarray] = []
    for pt in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0.0:
            upper.pop()
        upper.append(pt)
    hull = np.array(lower[:-1] + upper[:-1], dtype=np.float64)
    if len(hull) < 3:
        return 0.0
    x, y = hull[:, 0], hull[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return area


def _safe_diff(arr: np.ndarray, valid: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Temporal derivative along last-before-feature or T axis without crossing gaps."""
    out = np.zeros_like(arr, dtype=np.float32)
    t_len = timestamps.shape[0]
    if t_len < 2:
        return out
    dt = np.maximum(timestamps[1:] - timestamps[:-1], 1e-3).astype(np.float32)
    pair = valid[..., 1:] & valid[..., :-1]
    # Expand dt to match arr[..., 1:]
    shape = (1,) * (arr.ndim - 1) + (t_len - 1,)
    dt_view = dt.reshape(shape)
    diff = (arr[..., 1:] - arr[..., :-1]) / dt_view
    out[..., 1:] = np.where(pair, diff, 0.0)
    return np.clip(out, -25.0, 25.0)


def augment_subgroup_raw(
    sample: dict[str, Any],
    rng: np.random.Generator,
    *,
    distractor_prob: float = 0.25,
) -> dict[str, Any]:
    """Apply label-preserving geometric, permutation, scale, and occlusion augmentations."""
    c = sample["center_xy"].copy()
    v = sample["velocity_xy"].copy()
    h = sample["heading_xy"].copy()
    torso = sample["torso_ratio"].copy()
    conf = sample["mean_conf"].copy()
    valid = sample["valid_mask"].copy()
    kps = sample["kps_xy"].copy()
    kpm = sample["kps_mask"].copy()
    gt_mem = sample["gt_member_mask"].copy()

    # Optional bystander distractor injection on positive samples (teaches member pruning)
    dist_payload = sample.get("distractors")
    if (
        sample.get("is_positive", False)
        and dist_payload is not None
        and rng.random() < distractor_prob
        and c.shape[0] <= 6
    ):
        n_d = dist_payload["center_xy"].shape[0]
        if n_d > 0:
            pick = int(rng.integers(0, n_d))
            # Ensure distractor has matching T length
            if dist_payload["center_xy"].shape[1] == c.shape[1]:
                c = np.concatenate([c, dist_payload["center_xy"][pick:pick + 1]], axis=0)
                v = np.concatenate([v, dist_payload["velocity_xy"][pick:pick + 1]], axis=0)
                h = np.concatenate([h, dist_payload["heading_xy"][pick:pick + 1]], axis=0)
                torso = np.concatenate([torso, dist_payload["torso_ratio"][pick:pick + 1]], axis=0)
                conf = np.concatenate([conf, dist_payload["mean_conf"][pick:pick + 1]], axis=0)
                valid = np.concatenate([valid, dist_payload["valid_mask"][pick:pick + 1]], axis=0)
                kps = np.concatenate([kps, dist_payload["kps_xy"][pick:pick + 1]], axis=0)
                kpm = np.concatenate([kpm, dist_payload["kps_mask"][pick:pick + 1]], axis=0)
                gt_mem = np.concatenate([gt_mem, np.array([0.0], dtype=np.float32)], axis=0)

    k_cnt, t_len = c.shape[:2]

    # 1. Random 2D rotation + optional reflection
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)
    c = c @ rot.T
    v = v @ rot.T
    h = h @ rot.T
    kps = kps @ rot.T
    if rng.random() < 0.5:
        c[..., 0] = -c[..., 0]
        v[..., 0] = -v[..., 0]
        h[..., 0] = -h[..., 0]
        kps[..., 0] = -kps[..., 0]

    # 2. Isotropic BL scale jitter (+/- 12%)
    scale_j = float(rng.uniform(0.88, 1.12))
    c *= scale_j
    v *= scale_j
    kps *= scale_j
    torso *= scale_j

    # 3. Mild Gaussian jitter
    c = np.where(valid[..., None], c + rng.normal(0.0, 0.025, size=c.shape).astype(np.float32), 0.0)
    v = np.where(valid[..., None], v + rng.normal(0.0, 0.04, size=v.shape).astype(np.float32), 0.0)
    kps = np.where(kpm[..., None], kps + rng.normal(0.0, 0.025, size=kps.shape).astype(np.float32), 0.0)

    # 4. Random burst occlusion of 1 mouse (simulating Huddling tracker dropout)
    if k_cnt >= 4 and t_len >= 20 and rng.random() < 0.35:
        drop_idx = int(rng.integers(0, k_cnt))
        # Ensure we don't drop a mouse into < 3 remaining valid mice
        drop_len = int(rng.integers(max(2, t_len // 10), max(3, t_len // 4)))
        drop_st = int(rng.integers(0, max(1, t_len - drop_len)))
        valid[drop_idx, drop_st:drop_st + drop_len] = False
        c[drop_idx, drop_st:drop_st + drop_len] = 0.0
        v[drop_idx, drop_st:drop_st + drop_len] = 0.0
        h[drop_idx, drop_st:drop_st + drop_len] = 0.0
        kpm[drop_idx, drop_st:drop_st + drop_len] = False
        kps[drop_idx, drop_st:drop_st + drop_len] = 0.0

    # 5. Mouse slot permutation
    perm = rng.permutation(k_cnt)
    return {
        **sample,
        "center_xy": c[perm],
        "velocity_xy": v[perm],
        "heading_xy": h[perm],
        "torso_ratio": torso[perm],
        "mean_conf": conf[perm],
        "valid_mask": valid[perm],
        "kps_xy": kps[perm],
        "kps_mask": kpm[perm],
        "gt_member_mask": gt_mem[perm],
    }


def extract_subgroup_tensors(sample: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute rotation-, translation-, and resolution-invariant node/edge/hyper tensors."""
    c = sample["center_xy"].astype(np.float32)       # [K, T, 2]
    v = sample["velocity_xy"].astype(np.float32)     # [K, T, 2]
    h = sample["heading_xy"].astype(np.float32)      # [K, T, 2]
    torso = sample["torso_ratio"].astype(np.float32) # [K, T]
    conf = sample["mean_conf"].astype(np.float32)    # [K, T]
    valid = sample["valid_mask"].astype(bool)        # [K, T]
    kps = sample["kps_xy"].astype(np.float32)        # [K, T, 7, 2]
    kpm = sample["kps_mask"].astype(bool)            # [K, T, 7]
    ts = sample["timestamps"].astype(np.float32)     # [T]
    duration_s = float(sample["duration_s"])

    k_cnt, t_len = c.shape[:2]
    k_obs = valid.sum(axis=0).astype(np.float32)     # [T]
    frame_valid = k_obs > 0
    safe_k = np.maximum(k_obs, 1.0)

    # Instantaneous group centroid & group velocity [T, 2]
    p_c = (c * valid[..., None]).sum(axis=0) / safe_k[:, None]
    v_g = (v * valid[..., None]).sum(axis=0) / safe_k[:, None]

    # Initial & final anchor centroids (mean of first/last 25% valid frames -> rotation-equivariant!)
    valid_steps = np.flatnonzero(frame_valid)
    if len(valid_steps) > 0:
        q = max(1, len(valid_steps) // 4)
        p_c_start = np.mean(p_c[valid_steps[:q]], axis=0)
        p_c_end = np.mean(p_c[valid_steps[-q:]], axis=0)
    else:
        p_c_start = np.zeros(2, dtype=np.float32)
        p_c_end = np.zeros(2, dtype=np.float32)

    # Displacements from p_c(t), p_c_start, p_c_end
    rel_c = c - p_c[None, :, :]
    r_c = np.linalg.norm(rel_c, axis=-1)
    u_r = np.where(r_c[..., None] > 1e-4, rel_c / np.maximum(r_c[..., None], 1e-6), 0.0)

    rel_start = c - p_c_start[None, None, :]
    r_start = np.linalg.norm(rel_start, axis=-1)
    u_rs = np.where(r_start[..., None] > 1e-4, rel_start / np.maximum(r_start[..., None], 1e-6), 0.0)

    rel_end = c - p_c_end[None, None, :]
    r_end = np.linalg.norm(rel_end, axis=-1)
    u_re = np.where(r_end[..., None] > 1e-4, rel_end / np.maximum(r_end[..., None], 1e-6), 0.0)

    speed = np.linalg.norm(v, axis=-1)
    v_g_speed = np.linalg.norm(v_g, axis=-1)
    u_v = np.where(speed[..., None] > 0.15, v / np.maximum(speed[..., None], 1e-6), 0.0)
    u_vg = np.where(v_g_speed[:, None] > 0.15, v_g / np.maximum(v_g_speed[:, None], 1e-6), 0.0)

    v_rad = (v * u_r).sum(axis=-1)
    v_tan = np.abs(v[..., 0] * u_r[..., 1] - v[..., 1] * u_r[..., 0])
    v_rad_start = (v * u_rs).sum(axis=-1)
    v_rad_end = (v * u_re).sum(axis=-1)
    cos_v_vg = (u_v * u_vg[None, :, :]).sum(axis=-1)
    cos_h_vg = (h * u_vg[None, :, :]).sum(axis=-1)
    cos_h_ur = (h * u_r).sum(axis=-1)
    cos_h_v = (h * u_v).sum(axis=-1)

    t_norm = (np.arange(t_len, dtype=np.float32) / max(t_len - 1, 1))[None, :].repeat(k_cnt, axis=0)
    log_dur = np.full((k_cnt, t_len), np.log1p(duration_s), dtype=np.float32)
    vg_sp_b = np.broadcast_to(v_g_speed[None, :], (k_cnt, t_len))

    # Window-level per-mouse displacement, straightness, and compact/sync fraction
    disp_vec = np.zeros((k_cnt, 2), dtype=np.float32)
    net_disp_i = np.zeros(k_cnt, dtype=np.float32)
    net_straight_i = np.zeros(k_cnt, dtype=np.float32)
    for i in range(k_cnt):
        v_idx = np.flatnonzero(valid[i])
        if len(v_idx) >= 2:
            d_vec = c[i, v_idx[-1]] - c[i, v_idx[0]]
            disp_vec[i] = d_vec
            n_d = float(np.linalg.norm(d_vec))
            net_disp_i[i] = n_d
            path_len = float(np.linalg.norm(c[i, v_idx[1:]] - c[i, v_idx[:-1]], axis=-1).sum())
            if path_len > 1e-3:
                net_straight_i[i] = float(np.clip(n_d / (path_len + 1e-4), 0.0, 1.0))

    compact_or_sync_mask = (
        ((r_c < 1.8) & (k_obs[None, :] >= 3)) | ((speed > 0.30) & (cos_v_vg > 0.50))
    ) & valid
    compact_sync_frac_i = compact_or_sync_mask.sum(axis=1).astype(np.float32) / np.maximum(
        valid.sum(axis=1).astype(np.float32), 1.0
    )

    net_disp_b = np.broadcast_to(net_disp_i[:, None], (k_cnt, t_len))
    net_straight_b = np.broadcast_to(net_straight_i[:, None], (k_cnt, t_len))
    compact_sync_b = np.broadcast_to(compact_sync_frac_i[:, None], (k_cnt, t_len))

    node_feats = np.stack(
        [
            r_c,
            r_start,
            r_end,
            r_c - r_start,
            v_rad,
            v_tan,
            v_rad_start,
            v_rad_end,
            speed,
            vg_sp_b,
            cos_v_vg,
            cos_h_vg,
            cos_h_ur,
            cos_h_v,
            torso,
            conf,
            t_norm,
            log_dur,
            net_disp_b,
            net_straight_b,
            compact_sync_b,
        ],
        axis=-1,
    ).astype(np.float32)
    node_feats = np.where(valid[..., None], node_feats, 0.0)

    # --- Pairwise Edge Features [K, K, T, 14] ---
    diff_c = c[:, None, :, :] - c[None, :, :, :]  # [K, K, T, 2]
    d_ij = np.linalg.norm(diff_c, axis=-1)        # [K, K, T]
    pair_valid = valid[:, None, :] & valid[None, :, :]

    # Min keypoint-to-keypoint distance across 7x7 keypoints [K, K, T]
    # kps: [K, T, 7, 2], kpm: [K, T, 7]
    kp_diff = kps[:, None, :, :, None, :] - kps[None, :, :, None, :, :]  # [K, K, T, 7, 7, 2]
    kp_dist = np.linalg.norm(kp_diff, axis=-1)                            # [K, K, T, 7, 7]
    kp_pair_mask = kpm[:, None, :, :, None] & kpm[None, :, :, None, :]    # [K, K, T, 7, 7]
    kp_dist_masked = np.where(kp_pair_mask, kp_dist, np.float32(1e4))
    d_min_ij = kp_dist_masked.min(axis=(-2, -1))
    d_min_ij = np.where(kp_pair_mask.any(axis=(-2, -1)), d_min_ij, d_ij)

    dd_dt = _safe_diff(d_ij, pair_valid, ts)
    cos_vi_vj = (u_v[:, None, :, :] * u_v[None, :, :, :]).sum(axis=-1)
    s_i = speed[:, None, :]
    s_j = speed[None, :, :]
    speed_sim = np.minimum(s_i, s_j) / (np.maximum(s_i, s_j) + 0.1)
    cos_hi_hj = (h[:, None, :, :] * h[None, :, :, :]).sum(axis=-1)
    rel_v = v[None, :, :, :] - v[:, None, :, :]
    rel_speed = np.linalg.norm(rel_v, axis=-1)
    contact_flag = (d_min_ij < 0.65).astype(np.float32)

    # Approach alignment: dot(v_j - v_i, p_j - p_i) / (||v_j-v_i|| * d_ij)
    p_ji = c[None, :, :, :] - c[:, None, :, :]
    approach_cos = (rel_v * p_ji).sum(axis=-1) / (rel_speed * d_ij + 1e-3)
    approach_cos = np.clip(approach_cos, -1.0, 1.0)

    # Pairwise net displacement cosine, signed net distance change, and end-vs-start speed/dist ratio
    disp_norms = np.linalg.norm(disp_vec, axis=-1)
    u_disp = np.where(disp_norms[:, None] > 0.15, disp_vec / np.maximum(disp_norms[:, None], 1e-6), 0.0)
    cos_disp = np.clip((u_disp[:, None, :] * u_disp[None, :, :]).sum(axis=-1), -1.0, 1.0)
    cos_disp_b = np.broadcast_to(cos_disp[:, :, None], (k_cnt, k_cnt, t_len))

    log_d_ratio = np.zeros((k_cnt, k_cnt), dtype=np.float32)
    sd_ratio = np.zeros((k_cnt, k_cnt), dtype=np.float32)
    for i in range(k_cnt):
        for j in range(i + 1, k_cnt):
            ov_idx = np.flatnonzero(pair_valid[i, j])
            if len(ov_idx) >= 2:
                q_ij = max(1, len(ov_idx) // 4)
                s_idx, e_idx = ov_idx[:q_ij], ov_idx[-q_ij:]
                d_st = float(np.mean(d_ij[i, j, s_idx]))
                d_en = float(np.mean(d_ij[i, j, e_idx]))
                ldr = float(np.clip(np.log((d_en + 0.1) / (d_st + 0.1)), -4.0, 4.0))
                sp_st = float(np.mean(0.5 * (speed[i, s_idx] + speed[j, s_idx])))
                sp_en = float(np.mean(0.5 * (speed[i, e_idx] + speed[j, e_idx])))
                sd_st = (sp_st + 0.1) / (d_st + 0.25)
                sd_en = (sp_en + 0.1) / (d_en + 0.25)
                sdr = float(np.clip(np.log((sd_en + 0.05) / (sd_st + 0.05)), -4.0, 4.0))
                log_d_ratio[i, j] = log_d_ratio[j, i] = ldr
                sd_ratio[i, j] = sd_ratio[j, i] = sdr
    log_d_ratio_b = np.broadcast_to(log_d_ratio[:, :, None], (k_cnt, k_cnt, t_len))
    sd_ratio_b = np.broadcast_to(sd_ratio[:, :, None], (k_cnt, k_cnt, t_len))

    edge_feats = np.stack(
        [
            d_ij,
            np.log1p(d_ij),
            d_min_ij,
            dd_dt,
            cos_vi_vj,
            speed_sim,
            cos_hi_hj,
            rel_speed,
            contact_flag,
            approach_cos,
            pair_valid.astype(np.float32),
            cos_disp_b,
            log_d_ratio_b,
            sd_ratio_b,
        ],
        axis=-1,
    ).astype(np.float32)
    edge_feats = np.where(pair_valid[..., None], edge_feats, 0.0)

    # --- Hyperedge / Collective Group Features [T, 30] ---
    tri_mask = np.triu(np.ones((k_cnt, k_cnt), dtype=bool), k=1)[:, :, None]
    upper_valid = pair_valid & tri_mask  # [K, K, T]

    d_min_t = np.zeros(t_len, dtype=np.float32)
    d_p25_t = np.zeros(t_len, dtype=np.float32)
    d_med_t = np.zeros(t_len, dtype=np.float32)
    d_mean_t = np.zeros(t_len, dtype=np.float32)
    d_max_t = np.zeros(t_len, dtype=np.float32)
    frac_lt_5cm = np.zeros(t_len, dtype=np.float32)
    frac_lt_18 = np.zeros(t_len, dtype=np.float32)
    hull_log_area = np.zeros(t_len, dtype=np.float32)
    has_pairs = upper_valid.any(axis=(0, 1))

    for t in range(t_len):
        if has_pairs[t]:
            vals = d_ij[:, :, t][upper_valid[:, :, t]]
            d_min_t[t] = float(vals.min())
            d_p25_t[t] = float(np.percentile(vals, 25))
            d_med_t[t] = float(np.median(vals))
            d_mean_t[t] = float(vals.mean())
            d_max_t[t] = float(vals.max())
            frac_lt_5cm[t] = float((vals < 1.053).mean())
            frac_lt_18[t] = float((vals < 1.8).mean())
        obs_t = valid[:, t]
        if int(obs_t.sum()) >= 3:
            hull_log_area[t] = np.log1p(_convex_hull_area_2d(c[obs_t, t]))

    d_mean_dt = _safe_diff(d_mean_t, has_pairs, ts)
    d_max_dt = _safe_diff(d_max_t, has_pairs, ts)

    rg_t = np.sqrt(((r_c ** 2) * valid).sum(axis=0) / safe_k)
    drg_dt = _safe_diff(rg_t, frame_valid, ts)

    # Initial-region vacancy (Dispersal signature) & final convergence (Aggregation signature)
    r_start_masked = np.where(valid, r_start, np.float32(1e4))
    min_r_start = np.where(frame_valid, r_start_masked.min(axis=0), 0.0)
    mean_r_start = (r_start * valid).sum(axis=0) / safe_k
    mean_r_end = (r_end * valid).sum(axis=0) / safe_k

    # Vicsek collective polarization
    pol_unit = np.linalg.norm((u_v * valid[..., None]).sum(axis=0), axis=-1) / safe_k
    pol_weighted = np.linalg.norm((v * valid[..., None]).sum(axis=0), axis=-1) / (
        (speed * valid).sum(axis=0) + 0.1
    )
    mean_speed_t = (speed * valid).sum(axis=0) / safe_k
    frac_moving = ((speed > 0.35) & valid).sum(axis=0) / safe_k

    # Collective window-level kinematic & structural dynamics (+8 features)
    if len(valid_steps) >= 2:
        net_c_disp = float(np.linalg.norm(p_c[valid_steps[-1]] - p_c[valid_steps[0]]))
        c_path = float(np.linalg.norm(p_c[valid_steps[1:]] - p_c[valid_steps[:-1]], axis=-1).sum())
        c_straight = float(np.clip(net_c_disp / (c_path + 1e-4), 0.0, 1.0)) if c_path > 1e-3 else 0.0
    else:
        net_c_disp = 0.0
        c_straight = 0.0

    pair_steps = np.flatnonzero(has_pairs)
    if len(pair_steps) >= 2:
        qp = max(1, len(pair_steps) // 4)
        mean_d_start = float(np.mean(d_mean_t[pair_steps[:qp]]))
        mean_d_end = float(np.mean(d_mean_t[pair_steps[-qp:]]))
        log_sep_ratio = float(np.clip(np.log((mean_d_end + 0.1) / (mean_d_start + 0.1)), -4.0, 4.0))
        delta_sep = float(mean_d_end - mean_d_start)
    else:
        log_sep_ratio = 0.0
        delta_sep = 0.0

    if len(valid_steps) > 0:
        step_sync = (k_obs >= 3) & (pol_unit > 0.5) & (mean_speed_t > 0.3)
        sync_frac = float(step_sync[valid_steps].mean())
        step_compact = has_pairs & (k_obs >= 3) & (d_med_t < 2.0)
        compact_frac = float(step_compact[valid_steps].mean())
    else:
        sync_frac = 0.0
        compact_frac = 0.0

    active_disp = (valid.sum(axis=1) >= 2) & (disp_norms > 0.15)
    if int(active_disp.sum()) >= 2:
        net_disp_align = float(np.linalg.norm(u_disp[active_disp].sum(axis=0)) / float(active_disp.sum()))
    else:
        net_disp_align = 0.0

    if len(pair_steps) >= 4:
        d_seq = d_mean_t[pair_steps]
        if float(np.std(d_seq)) > 1e-5:
            ranks = np.argsort(np.argsort(d_seq)).astype(np.float32)
            t_ranks = np.arange(len(d_seq), dtype=np.float32)
            r_cent = ranks - ranks.mean()
            t_cent = t_ranks - t_ranks.mean()
            denom = float(np.linalg.norm(r_cent) * np.linalg.norm(t_cent))
            disp_mono = float(np.dot(r_cent, t_cent) / max(denom, 1e-6))
        else:
            disp_mono = 0.0
    else:
        disp_mono = 0.0

    net_c_disp_b = np.full(t_len, net_c_disp, dtype=np.float32)
    c_straight_b = np.full(t_len, c_straight, dtype=np.float32)
    log_sep_b = np.full(t_len, log_sep_ratio, dtype=np.float32)
    delta_sep_b = np.full(t_len, delta_sep, dtype=np.float32)
    sync_frac_b = np.full(t_len, sync_frac, dtype=np.float32)
    compact_frac_b = np.full(t_len, compact_frac, dtype=np.float32)
    net_disp_align_b = np.full(t_len, net_disp_align, dtype=np.float32)
    disp_mono_b = np.full(t_len, disp_mono, dtype=np.float32)

    hyper_feats = np.stack(
        [
            k_obs / 6.0,
            (k_obs >= 3).astype(np.float32),
            d_min_t,
            d_p25_t,
            d_med_t,
            d_mean_t,
            d_max_t,
            d_mean_dt,
            d_max_dt,
            rg_t,
            drg_dt,
            hull_log_area,
            frac_lt_5cm,
            frac_lt_18,
            min_r_start,
            mean_r_start,
            mean_r_end,
            pol_unit,
            pol_weighted,
            mean_speed_t,
            v_g_speed,
            frac_moving,
            net_c_disp_b,
            c_straight_b,
            log_sep_b,
            delta_sep_b,
            sync_frac_b,
            compact_frac_b,
            net_disp_align_b,
            disp_mono_b,
        ],
        axis=-1,
    ).astype(np.float32)
    hyper_feats = np.where(frame_valid[:, None], hyper_feats, 0.0)

    # Clean any accidental non-finite values
    node_feats = np.nan_to_num(node_feats, nan=0.0, posinf=0.0, neginf=0.0)
    edge_feats = np.nan_to_num(edge_feats, nan=0.0, posinf=0.0, neginf=0.0)
    hyper_feats = np.nan_to_num(hyper_feats, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "node_feats": node_feats,
        "edge_feats": edge_feats,
        "hyper_feats": hyper_feats,
        "node_mask": valid,
        "time_mask": np.ones(t_len, dtype=bool),
        "mouse_mask": valid.any(axis=1),
        "gt_member_mask": sample["gt_member_mask"].astype(np.float32),
        "duration_s": np.float32(duration_s),
    }
