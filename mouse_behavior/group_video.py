"""End-to-end video subgroup proposal, deep inference, linking, and physical rule decoding."""
from __future__ import annotations

from collections import defaultdict
import copy
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

from .group_data import (
    DISPERSION_MIN_SEPARATION_CM,
    GROUP_LABEL_NAMES,
    GROUP_LABEL_ZH,
    MAX_WINDOW_STEPS,
    MIN_DURATION_RULES_SEC,
    Resampled10HzClip,
    TARGET_HZ,
    load_group_clip,
    resample_tracks_10hz,
    slice_or_resample_subgroup,
)
from .group_features import extract_subgroup_tensors


def _connected_components(adj: np.ndarray) -> list[list[int]]:
    """Connected components from boolean adjacency matrix [N, N]."""
    n = adj.shape[0]
    visited = [False] * n
    comps: list[list[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(adj[u]):
                vi = int(v)
                if not visited[vi]:
                    visited[vi] = True
                    stack.append(vi)
        comps.append(sorted(comp))
    return comps


def _extract_local_subgroups(
    comp: list[int],
    dist_mat: np.ndarray,
    *,
    max_group_size: int = 6,
    dedup_jaccard: float = 0.65,
    max_cliques: int = 3,
) -> list[list[int]]:
    """Split oversized connected components (> max_group_size) into tight local 3..5 mouse cliques."""
    if len(comp) <= max_group_size:
        return [comp]
    candidates: list[tuple[float, list[int]]] = []
    seen: set[tuple[int, ...]] = set()
    for anchor in comp:
        others = [m for m in comp if m != anchor]
        others.sort(key=lambda m: float(dist_mat[anchor, m]))
        for k in (3, 4, 5):
            if len(others) + 1 >= k:
                cand = tuple(sorted([anchor] + others[: k - 1]))
                if cand not in seen:
                    seen.add(cand)
                    sub_d = dist_mat[np.ix_(cand, cand)]
                    tri = np.triu_indices(len(cand), k=1)
                    mean_d = float(np.mean(sub_d[tri])) if len(tri[0]) else 0.0
                    candidates.append((mean_d, list(cand)))
    candidates.sort(key=lambda item: (item[0], len(item[1])))
    subgroups: list[list[int]] = []
    if len(comp) <= 16:
        subgroups.append(comp)
    for _, cand in candidates:
        if all(_jaccard(cand, prev) < dedup_jaccard for prev in subgroups):
            subgroups.append(cand)
            if len(subgroups) >= max_cliques:
                break
    return subgroups


def _jaccard(a: set[int] | Sequence[int], b: set[int] | Sequence[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def propose_window_subgroups(
    clip10: Resampled10HzClip,
    start_step: int,
    end_step: int,
) -> list[list[int]]:
    """High-recall physical graph generator for >=3-mouse subgroup proposals in [start_step, end_step)."""
    t_len = end_step - start_step
    if t_len < 10:
        return []
    min_obs = max(3, int(0.20 * t_len))
    active = [
        i for i in range(len(clip10.ids))
        if int(clip10.valid_mask[i, start_step:end_step].sum()) >= min_obs
    ]
    if len(active) < 3:
        return []

    idx_arr = np.asarray(active, dtype=np.int64)
    c = clip10.center_xy[idx_arr, start_step:end_step]     # [M, T, 2]
    v = clip10.velocity_xy[idx_arr, start_step:end_step]   # [M, T, 2]
    m = clip10.valid_mask[idx_arr, start_step:end_step]    # [M, T]
    m_cnt = len(active)

    diff = c[:, None, :, :] - c[None, :, :, :]
    dist = np.linalg.norm(diff, axis=-1)                   # [M, M, T]
    pm = m[:, None, :] & m[None, :, :]

    q = max(2, t_len // 4)
    q_init = min(15, max(3, t_len // 5))
    d_med = np.full((m_cnt, m_cnt), 1e4, dtype=np.float32)
    d_start = np.full((m_cnt, m_cnt), 1e4, dtype=np.float32)
    d_start_init = np.full((m_cnt, m_cnt), 1e4, dtype=np.float32)
    d_end = np.full((m_cnt, m_cnt), 1e4, dtype=np.float32)
    v_cos = np.zeros((m_cnt, m_cnt), dtype=np.float32)

    spd = np.linalg.norm(v, axis=-1)
    u_v = np.where(spd[..., None] > 0.30, v / np.maximum(spd[..., None], 1e-6), 0.0)
    moving_frac = ((spd > 0.30) & m).sum(axis=1) / np.maximum(m.sum(axis=1), 1)
    p75_spd = np.array([
        float(np.percentile(spd[i, m[i]], 75)) if m[i].any() else 0.0
        for i in range(m_cnt)
    ])

    min_sync_frames = max(4, int(0.15 * t_len))
    for i in range(m_cnt):
        for j in range(i + 1, m_cnt):
            ov = pm[i, j]
            if int(ov.sum()) >= 2:
                val = float(np.median(dist[i, j, ov]))
                d_med[i, j] = d_med[j, i] = val
            ov_s = pm[i, j, :q]
            if int(ov_s.sum()) >= 2:
                val_s = float(np.median(dist[i, j, :q][ov_s]))
                d_start[i, j] = d_start[j, i] = val_s
            ov_si = pm[i, j, :q_init]
            if int(ov_si.sum()) >= 2:
                val_si = float(np.median(dist[i, j, :q_init][ov_si]))
                d_start_init[i, j] = d_start_init[j, i] = val_si
            ov_e = pm[i, j, -q:]
            if int(ov_e.sum()) >= 2:
                val_e = float(np.median(dist[i, j, -q:][ov_e]))
                d_end[i, j] = d_end[j, i] = val_e
            ov_mv = ov & (spd[i] > 0.30) & (spd[j] > 0.30)
            if int(ov_mv.sum()) >= min_sync_frames:
                cs = (u_v[i, ov_mv] * u_v[j, ov_mv]).sum(axis=-1)
                v_cos[i, j] = v_cos[j, i] = float(np.median(cs))

    raw_groups: list[list[int]] = []

    # 1. Compact mean/end (Huddling + Social clustering)
    for thr_m, thr_e in ((2.3, 2.1), (3.2, 2.7)):
        adj = (d_med < thr_m) | (d_end < thr_e)
        np.fill_diagonal(adj, False)
        for comp in _connected_components(adj):
            if len(comp) >= 3:
                raw_groups.extend(_extract_local_subgroups(comp, d_end, max_group_size=6))

    # 2. Compact start / Expanding (Dispersal)
    disp_adjs = [
        d_start_init < 2.6,
        (d_start_init < 3.6) & (d_end < 1e3) & (d_end > d_start_init + 0.6),
        (d_start_init < 4.5) & (d_end < 1e3) & (d_end > d_start_init * 1.15) & (d_end > 2.0),
    ]
    for adj in disp_adjs:
        np.fill_diagonal(adj, False)
        for comp in _connected_components(adj):
            if len(comp) >= 3:
                raw_groups.extend(_extract_local_subgroups(comp, d_start_init, max_group_size=6))

    # 3. Co-moving velocity aligned (Group locomotion / Synchrony: cos > 0.50, speed > 0.30 BL/s)
    is_mover = (moving_frac >= 0.30) | (p75_spd >= 0.45)
    for cos_thr, dist_thr in ((0.55, 8.5), (0.50, 5.5)):
        adj = (v_cos > cos_thr) & (d_med < dist_thr) & is_mover[:, None] & is_mover[None, :]
        np.fill_diagonal(adj, False)
        for comp in _connected_components(adj):
            if len(comp) >= 3:
                raw_groups.extend(_extract_local_subgroups(comp, d_med, max_group_size=5))

    # Map back to clip10 indices and deduplicate overlapping candidates (Jaccard >= 0.80)
    unique_groups: list[list[int]] = []
    seen_exact: set[tuple[int, ...]] = set()
    for g in raw_groups:
        mapped = tuple(sorted(active[x] for x in g))
        if mapped in seen_exact or len(mapped) < 3:
            continue
        seen_exact.add(mapped)
        if all(_jaccard(mapped, prev) < 0.80 for prev in unique_groups):
            unique_groups.append(list(mapped))
            if len(unique_groups) >= 12:
                break
    return unique_groups


def generate_video_proposals(clip10: Resampled10HzClip) -> list[dict[str, Any]]:
    """Generate multi-scale sliding-window subgroup proposals across an entire 10 Hz video."""
    t_len = len(clip10.timestamps_10hz)
    win_specs: list[tuple[int, int]] = []
    if t_len <= 240:
        win_specs.append((0, t_len))
    if t_len >= 85:
        for st in range(0, t_len - 45 + 1, 25):
            win_specs.append((st, min(t_len, st + 50)))
        if t_len > 50:
            win_specs.append((max(0, t_len - 50), t_len))
    if t_len >= 135:
        for st in range(0, t_len - 85 + 1, 45):
            win_specs.append((st, min(t_len, st + 90)))
        if t_len > 90:
            win_specs.append((max(0, t_len - 90), t_len))
    if t_len > MAX_WINDOW_STEPS:
        for st in range(0, max(1, t_len - 120 + 1), 45):
            win_specs.append((st, min(t_len, st + 120)))
        win_specs.append((max(0, t_len - 120), t_len))

    # Deduplicate exact (start, end)
    unique_wins = sorted(set(win_specs))
    proposals: list[dict[str, Any]] = []
    for st, en in unique_wins:
        for mem_idx in propose_window_subgroups(clip10, st, en):
            item = slice_or_resample_subgroup(clip10, mem_idx, st, en)
            item["start_step"] = st
            item["end_step"] = en
            item["member_indices"] = mem_idx
            proposals.append(item)
    return proposals


def collate_feature_dicts(items: list[dict[str, np.ndarray]]) -> dict[str, Tensor]:
    """Pad variable (K, T) extracted feature dicts into batched PyTorch tensors."""
    bsz = len(items)
    k_max = max(int(x["node_feats"].shape[0]) for x in items)
    t_max = max(int(x["node_feats"].shape[1]) for x in items)
    d_node = items[0]["node_feats"].shape[-1]
    d_edge = items[0]["edge_feats"].shape[-1]
    d_hyper = items[0]["hyper_feats"].shape[-1]

    node_feats = np.zeros((bsz, k_max, t_max, d_node), dtype=np.float32)
    edge_feats = np.zeros((bsz, k_max, k_max, t_max, d_edge), dtype=np.float32)
    hyper_feats = np.zeros((bsz, t_max, d_hyper), dtype=np.float32)
    node_mask = np.zeros((bsz, k_max, t_max), dtype=bool)
    time_mask = np.zeros((bsz, t_max), dtype=bool)
    mouse_mask = np.zeros((bsz, k_max), dtype=bool)
    gt_member_mask = np.zeros((bsz, k_max), dtype=np.float32)
    duration_s = np.zeros(bsz, dtype=np.float32)

    for b, x in enumerate(items):
        k, t = x["node_feats"].shape[:2]
        node_feats[b, :k, :t] = x["node_feats"]
        edge_feats[b, :k, :k, :t] = x["edge_feats"]
        hyper_feats[b, :t] = x["hyper_feats"]
        node_mask[b, :k, :t] = x["node_mask"]
        time_mask[b, :t] = x["time_mask"]
        mouse_mask[b, :k] = x["mouse_mask"]
        gt_member_mask[b, :k] = x["gt_member_mask"]
        duration_s[b] = x["duration_s"]

    return {
        "node_feats": torch.from_numpy(node_feats),
        "edge_feats": torch.from_numpy(edge_feats),
        "hyper_feats": torch.from_numpy(hyper_feats),
        "node_mask": torch.from_numpy(node_mask),
        "time_mask": torch.from_numpy(time_mask),
        "mouse_mask": torch.from_numpy(mouse_mask),
        "gt_member_mask": torch.from_numpy(gt_member_mask),
        "duration_s": torch.from_numpy(duration_s),
    }


DEFAULT_PHYSICS_BOUNDS: dict[str, dict[str, float]] = {
    "aggregation": {
        "min_duration_s": float(MIN_DURATION_RULES_SEC["aggregation"]),
        "max_delta_sep_cm": -0.44,
        "max_sep_ratio": 0.937,
        "max_final_mean_sep_cm": 13.0,
    },
    "huddle": {
        "min_duration_s": float(MIN_DURATION_RULES_SEC["huddle"]),
        "max_final_mean_sep_cm": 11.52,
        "max_mean_sep_cm": 12.0,
        "max_delta_sep_cm": 3.489,
        "max_net_centroid_disp_bl": 2.016,
    },
    "synchrony": {
        "min_duration_s": float(MIN_DURATION_RULES_SEC["synchrony"]),
        "min_alignment": 0.521,
        "min_net_centroid_disp_bl": 3.647,
        "min_path_straightness": 0.627,
        "min_pair_disp_cos": 0.533,
        "min_sync_frac": 0.38,
        "min_mean_speed_bl_s": 0.832,
        "max_delta_sep_cm": 4.0,
        "max_sep_ratio": 1.30,
    },
    "dispersion": {
        "min_duration_s": float(MIN_DURATION_RULES_SEC["dispersion"]),
        "min_final_mean_sep_cm": float(DISPERSION_MIN_SEPARATION_CM),
        "min_delta_sep_cm": 2.781,
        "min_sep_ratio": 1.142,
    },
}


def calibrate_physics_bounds(stats: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    """Derive Train-calibrated physical gate bounds from train_physics_stats.json."""
    bounds = copy.deepcopy(DEFAULT_PHYSICS_BOUNDS)
    if not stats:
        return bounds

    per_cls = stats.get("per_class") if isinstance(stats.get("per_class"), dict) else stats
    if not isinstance(per_cls, dict):
        return bounds

    def _q(cls_name: str, metric: str, q_key: str) -> float | None:
        cls_obj = per_cls.get(cls_name)
        if not isinstance(cls_obj, dict):
            return None
        q_map = cls_obj.get("quantiles", cls_obj)
        m_obj = q_map.get(metric)
        if isinstance(m_obj, dict) and q_key in m_obj and m_obj[q_key] is not None:
            return float(m_obj[q_key])
        return None

    # Aggregation: must converge inward (negative delta_sep, sep_ratio < 1)
    agg_d_p95 = _q("aggregation", "delta_sep_cm", "p95")
    if agg_d_p95 is not None:
        bounds["aggregation"]["max_delta_sep_cm"] = round(min(-0.2, agg_d_p95 + 5.0), 3)
    agg_sr_p95 = _q("aggregation", "sep_ratio", "p95")
    if agg_sr_p95 is not None:
        bounds["aggregation"]["max_sep_ratio"] = round(min(0.96, max(0.75, agg_sr_p95 * 1.55)), 3)
    agg_fs_p95 = _q("aggregation", "final_mean_sep_cm", "p95")
    if agg_fs_p95 is not None:
        bounds["aggregation"]["max_final_mean_sep_cm"] = round(max(12.0, agg_fs_p95 * 1.35), 3)

    # Huddle: sustained compact >= 5s, low final separation, low expansion, low centroid drift
    hud_fs_p95 = _q("huddle", "final_mean_sep_cm", "p95")
    if hud_fs_p95 is not None:
        bounds["huddle"]["max_final_mean_sep_cm"] = round(max(10.0, hud_fs_p95 * 1.20), 3)
        bounds["huddle"]["max_mean_sep_cm"] = round(max(10.5, hud_fs_p95 * 1.25), 3)
    hud_d_p95 = _q("huddle", "delta_sep_cm", "p95")
    if hud_d_p95 is not None:
        bounds["huddle"]["max_delta_sep_cm"] = round(min(3.5, max(0.5, hud_d_p95 + 0.5)), 3)
    hud_cd_p95 = _q("huddle", "net_centroid_disp_bl", "p95")
    if hud_cd_p95 is not None:
        bounds["huddle"]["max_net_centroid_disp_bl"] = round(max(2.0, hud_cd_p95 * 1.50), 3)

    # Synchrony: sustained >= 3s directional alignment + centroid travel + straightness + pair displacement cos + sync_frac + speed + non-dispersal
    syn_al_p05 = _q("synchrony", "mean_velocity_alignment", "p05")
    if syn_al_p05 is not None:
        bounds["synchrony"]["min_alignment"] = round(max(0.50, min(0.65, syn_al_p05 * 0.90)), 3)
    syn_cd_p05 = _q("synchrony", "net_centroid_disp_bl", "p05")
    if syn_cd_p05 is not None:
        bounds["synchrony"]["min_net_centroid_disp_bl"] = round(max(3.4, syn_cd_p05 * 0.78), 3)
    syn_st_p05 = _q("synchrony", "path_straightness", "p05")
    if syn_st_p05 is not None:
        bounds["synchrony"]["min_path_straightness"] = round(max(0.60, min(0.80, syn_st_p05 * 0.80)), 3)
    syn_pdc_p05 = _q("synchrony", "pair_disp_cos", "p05")
    if syn_pdc_p05 is not None:
        bounds["synchrony"]["min_pair_disp_cos"] = round(max(0.48, min(0.70, syn_pdc_p05 * 0.82)), 3)
    syn_sf_p05 = _q("synchrony", "sync_frac", "p05")
    if syn_sf_p05 is not None:
        bounds["synchrony"]["min_sync_frac"] = round(max(0.38, min(0.65, syn_sf_p05 * 0.70)), 3)
    syn_spd_p05 = _q("synchrony", "mean_speed_bl_s", "p05")
    if syn_spd_p05 is not None:
        bounds["synchrony"]["min_mean_speed_bl_s"] = round(max(0.65, min(1.20, syn_spd_p05 * 0.50)), 3)
    syn_d_p95 = _q("synchrony", "delta_sep_cm", "p95")
    if syn_d_p95 is not None:
        bounds["synchrony"]["max_delta_sep_cm"] = round(max(4.0, syn_d_p95 + 10.0), 3)
    syn_sr_p95 = _q("synchrony", "sep_ratio", "p95")
    if syn_sr_p95 is not None:
        bounds["synchrony"]["max_sep_ratio"] = round(max(1.30, min(1.45, syn_sr_p95 * 1.9)), 3)

    # Dispersion: >= 5s, final sep > 5cm & positive expansion
    disp_d_p05 = _q("dispersion", "delta_sep_cm", "p05")
    if disp_d_p05 is not None:
        bounds["dispersion"]["min_delta_sep_cm"] = round(max(0.5, min(3.5, disp_d_p05 * 0.40)), 3)
    disp_sr_p05 = _q("dispersion", "sep_ratio", "p05")
    if disp_sr_p05 is not None:
        bounds["dispersion"]["min_sep_ratio"] = round(max(1.05, min(1.25, disp_sr_p05 * 0.85)), 3)

    return bounds


def load_physics_bounds(stats_json_path: str | Path | None = None) -> dict[str, dict[str, float]]:
    """Load Train-calibrated physical bounds from JSON if available, else return safe defaults."""
    if stats_json_path is None:
        return copy.deepcopy(DEFAULT_PHYSICS_BOUNDS)
    p = Path(stats_json_path)
    if not p.is_file():
        return copy.deepcopy(DEFAULT_PHYSICS_BOUNDS)
    with p.open("r", encoding="utf-8-sig") as handle:
        stats = json.load(handle)
    return calibrate_physics_bounds(stats)


def compute_physical_metrics(
    clip10: Resampled10HzClip,
    member_indices: list[int],
    start_step: int,
    end_step: int,
) -> dict[str, float]:
    """Compute exact biological verification metrics (distance in cm, alignment, travel, duration)."""
    c = clip10.center_xy[member_indices, start_step:end_step]
    v = clip10.velocity_xy[member_indices, start_step:end_step]
    m = clip10.valid_mask[member_indices, start_step:end_step]
    t_len = c.shape[1]
    k_cnt = len(member_indices)
    px_to_cm = clip10.torso_px * clip10.cm_per_pixel  # ~4.75 cm per BL

    diff = c[:, None, :, :] - c[None, :, :, :]
    dist_bl = np.linalg.norm(diff, axis=-1)
    dist_cm = dist_bl * px_to_cm
    tri = np.triu(np.ones((k_cnt, k_cnt), dtype=bool), k=1)[..., None]
    pm = (m[:, None, :] & m[None, :, :]) & tri

    q = max(2, t_len // 4)
    start_vals = dist_cm[:, :, :q][pm[:, :, :q]]
    end_vals = dist_cm[:, :, -q:][pm[:, :, -q:]]
    final_mean_sep = float(np.mean(end_vals)) if len(end_vals) else 0.0
    final_min_sep = float(np.min(dist_cm[:, :, -1][pm[:, :, -1]])) if pm[:, :, -1].any() else (
        float(np.median(end_vals)) if len(end_vals) else 0.0
    )
    start_mean_sep = float(np.mean(start_vals)) if len(start_vals) else 0.0
    delta_sep_cm = final_mean_sep - start_mean_sep
    sep_ratio = final_mean_sep / max(start_mean_sep, 1e-3)

    pair_cnt_t = pm.sum(axis=(0, 1))
    valid_pair_t = pair_cnt_t > 0
    mean_sep_t_cm = np.where(valid_pair_t, (dist_cm * pm).sum(axis=(0, 1)) / np.maximum(pair_cnt_t, 1), np.nan)
    mean_sep_cm = float(np.nanmean(mean_sep_t_cm)) if valid_pair_t.any() else 0.0
    mean_sep_t_bl = mean_sep_t_cm / max(px_to_cm, 1e-6)
    compact_frac = float(np.nanmean(mean_sep_t_bl[valid_pair_t] < 2.8)) if valid_pair_t.any() else 0.0

    # Centroid trajectory (matches group_data.compute_clip_physics_metrics)
    k_obs = m.sum(axis=0)
    vt_c = np.flatnonzero(k_obs >= 1)
    centroid_t = (c * m[..., None]).sum(axis=0) / np.maximum(k_obs, 1)[:, None]
    if len(vt_c) >= 2:
        c_seq = centroid_t[vt_c]
        net_centroid_disp_bl = float(np.linalg.norm(c_seq[-1] - c_seq[0]))
        centroid_path_len_bl = float(np.linalg.norm(np.diff(c_seq, axis=0), axis=-1).sum())
        path_straightness = (
            float(np.clip(net_centroid_disp_bl / max(centroid_path_len_bl, 1e-6), 0.0, 1.0))
            if centroid_path_len_bl > 1e-4 else 0.0
        )
    else:
        net_centroid_disp_bl = 0.0
        path_straightness = 0.0

    # Pairwise net displacement cosine (active members with disp norm > 0.15 BL)
    disp_vecs: list[np.ndarray] = []
    for i in range(k_cnt):
        vt_i = np.flatnonzero(m[i])
        if len(vt_i) >= 2:
            d_vec = c[i, vt_i[-1]] - c[i, vt_i[0]]
            if float(np.linalg.norm(d_vec)) > 0.15:
                disp_vecs.append(d_vec / float(np.linalg.norm(d_vec)))
    pair_cos_vals: list[float] = []
    for i in range(len(disp_vecs)):
        for j in range(i + 1, len(disp_vecs)):
            pair_cos_vals.append(float(np.dot(disp_vecs[i], disp_vecs[j])))
    pair_disp_cos = float(np.mean(pair_cos_vals)) if pair_cos_vals else 0.0

    # Polarization & speed
    spd = np.linalg.norm(v, axis=-1)
    u_v = np.where(spd[..., None] > 0.2, v / np.maximum(spd[..., None], 1e-6), 0.0)
    pol = np.linalg.norm((u_v * m[..., None]).sum(axis=0), axis=-1) / np.maximum(k_obs, 1)
    valid_t = k_obs >= min(k_cnt, 3)
    mean_pol = float(pol[valid_t].mean()) if valid_t.any() else 0.0
    mean_spd_t = (spd * m).sum(axis=0) / np.maximum(k_obs, 1)
    mean_speed_bl_s = float(spd[m].mean()) if m.any() else 0.0
    sync_frac = float(((pol >= 0.50) & (mean_spd_t >= 0.30))[valid_t].mean()) if valid_t.any() else 0.0

    return {
        "member_count": float(k_cnt),
        "duration_s": float((end_step - start_step) / TARGET_HZ),
        "start_mean_sep_cm": round(start_mean_sep, 2),
        "final_mean_sep_cm": round(final_mean_sep, 2),
        "final_min_sep_cm": round(final_min_sep, 2),
        "mean_sep_cm": round(mean_sep_cm, 2),
        "delta_sep_cm": round(delta_sep_cm, 2),
        "sep_ratio": round(sep_ratio, 3),
        "net_centroid_disp_bl": round(net_centroid_disp_bl, 3),
        "path_straightness": round(path_straightness, 3),
        "pair_disp_cos": round(pair_disp_cos, 3),
        "mean_velocity_alignment": round(mean_pol, 3),
        "mean_speed_bl_s": round(mean_speed_bl_s, 3),
        "sync_frac": round(sync_frac, 3),
        "compact_frac": round(compact_frac, 3),
    }


def _passes_physical_gate(
    cls_name: str,
    metrics: dict[str, float],
    bounds: dict[str, dict[str, float]],
) -> bool:
    """Apply Train-calibrated biological & physical consistency gates."""
    if metrics["member_count"] < 3:
        return False
    b = bounds.get(cls_name, {})
    min_dur = float(b.get("min_duration_s", MIN_DURATION_RULES_SEC[cls_name]))
    if metrics["duration_s"] < min_dur:
        return False

    if cls_name == "aggregation":
        if metrics["delta_sep_cm"] > float(b.get("max_delta_sep_cm", 0.5)):
            return False
        if metrics["sep_ratio"] > float(b.get("max_sep_ratio", 1.15)):
            return False
        if metrics["final_mean_sep_cm"] > float(b.get("max_final_mean_sep_cm", 16.0)):
            return False
    elif cls_name == "huddle":
        if metrics["final_mean_sep_cm"] > float(b.get("max_final_mean_sep_cm", 11.52)):
            return False
        if metrics["mean_sep_cm"] > float(b.get("max_mean_sep_cm", 12.0)):
            return False
        if metrics["delta_sep_cm"] > float(b.get("max_delta_sep_cm", 3.489)):
            return False
        if metrics["net_centroid_disp_bl"] > float(b.get("max_net_centroid_disp_bl", 2.016)):
            return False
    elif cls_name == "synchrony":
        if metrics["mean_velocity_alignment"] < float(b.get("min_alignment", 0.50)):
            return False
        if metrics["net_centroid_disp_bl"] < float(b.get("min_net_centroid_disp_bl", 3.4)):
            return False
        if metrics["path_straightness"] < float(b.get("min_path_straightness", 0.60)):
            return False
        if metrics["pair_disp_cos"] < float(b.get("min_pair_disp_cos", 0.48)):
            return False
        if metrics["sync_frac"] < float(b.get("min_sync_frac", 0.38)):
            return False
        if metrics["mean_speed_bl_s"] < float(b.get("min_mean_speed_bl_s", 0.65)):
            return False
        if metrics["delta_sep_cm"] > float(b.get("max_delta_sep_cm", 4.0)):
            return False
        if metrics["sep_ratio"] > float(b.get("max_sep_ratio", 1.30)):
            return False
    elif cls_name == "dispersion":
        if metrics["final_mean_sep_cm"] <= float(b.get("min_final_mean_sep_cm", DISPERSION_MIN_SEPARATION_CM)):
            return False
        if metrics["delta_sep_cm"] < float(b.get("min_delta_sep_cm", 0.5)):
            return False
        if metrics["sep_ratio"] < float(b.get("min_sep_ratio", 1.05)):
            return False
    return True


def _nms_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Same-class dedup + Temporal Containment Cross-Class NMS."""
    ordered = sorted(events, key=lambda e: (-e["confidence"], -e["duration_s"]))
    kept: list[dict[str, Any]] = []
    for ev in ordered:
        s_ev = set(ev["mouse_ids"])
        dur_ev = max(1e-6, float(ev["end_time"]) - float(ev["start_time"]))
        suppress = False
        evict_indices: list[int] = []

        for idx, k_ev in enumerate(kept):
            s_k = set(k_ev["mouse_ids"])
            dur_k = max(1e-6, float(k_ev["end_time"]) - float(k_ev["start_time"]))
            inter = max(0.0, min(ev["end_time"], k_ev["end_time"]) - max(ev["start_time"], k_ev["start_time"]))
            if inter <= 0.0:
                continue
            union = max(1e-6, max(ev["end_time"], k_ev["end_time"]) - min(ev["start_time"], k_ev["start_time"]))
            t_iou = inter / union
            m_jac = _jaccard(s_ev, s_k)
            ov_coef = len(s_ev & s_k) / max(1, min(len(s_ev), len(s_k)))
            t_contain_ev_in_k = inter / dur_ev
            t_contain_k_in_ev = inter / dur_k
            t_contain_min = inter / min(dur_ev, dur_k)

            if k_ev["behavior"] == ev["behavior"]:
                if (t_iou >= 0.30 or t_contain_min >= 0.70) and (ov_coef >= 0.50):
                    suppress = True
                    break
            else:
                if t_iou >= 0.70 and m_jac >= 0.70:
                    suppress = True
                    break
                if ov_coef >= 0.65:
                    # Shorter candidate temporally contained inside a higher-scoring or longer macro event
                    if dur_k >= dur_ev and t_contain_ev_in_k >= 0.75:
                        suppress = True
                        break
                    # Longer macro event (especially dispersion) evicts spurious contained sub-event
                    if t_contain_k_in_ev >= 0.75 and (
                        (ev["behavior"] == "dispersion" and dur_ev > dur_k)
                        or (dur_ev >= 1.35 * dur_k and ev["confidence"] >= 0.80 * k_ev["confidence"])
                    ):
                        evict_indices.append(idx)

        if not suppress:
            if evict_indices:
                evict_set = set(evict_indices)
                kept = [k_ev for idx, k_ev in enumerate(kept) if idx not in evict_set]
            kept.append(ev)

    kept.sort(key=lambda e: (e["start_time"], e["behavior"]))
    return kept


def decode_video_group_events(
    clip10: Resampled10HzClip,
    proposals: list[dict[str, Any]],
    clip_probs: np.ndarray,    # [P, 5]
    frame_probs: np.ndarray,   # [P, T_max, 5]
    member_probs: np.ndarray,  # [P, K_max]
    *,
    class_thresholds: dict[str, float] | None = None,
    member_threshold: float = 0.35,
    enforce_rules: bool = True,
    physics_bounds: dict[str, dict[str, float]] | None = None,
    stats_json: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Refine members, link across windows, and apply Train-calibrated physical rules & NMS."""
    if class_thresholds is None:
        class_thresholds = {name: 0.45 for name in GROUP_LABEL_NAMES[1:]}
    if physics_bounds is None:
        physics_bounds = load_physics_bounds(stats_json)

    thr_vec = np.array([float(class_thresholds.get(name, 0.45)) for name in GROUP_LABEL_NAMES[1:]], dtype=np.float32)

    # Step 1: Filter positive window proposals, refine member sets, and apply second-best physical fallback
    win_dets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, prop in enumerate(proposals):
        probs = clip_probs[i]
        eligible_pos = [
            pos for pos in range(4)
            if float(probs[pos + 1]) >= float(thr_vec[pos]) and float(probs[pos + 1]) >= float(probs[0])
        ]
        if not eligible_pos:
            continue
        eligible_pos.sort(
            key=lambda pos: float(probs[pos + 1]) / max(float(thr_vec[pos]), 1e-4),
            reverse=True,
        )

        mem_idx = list(prop["member_indices"])
        k_len = len(mem_idx)
        m_scores = member_probs[i, :k_len]
        kept_pos = [j for j in range(k_len) if float(m_scores[j]) >= member_threshold]
        if len(kept_pos) >= 3:
            refined_idx = [mem_idx[j] for j in kept_pos]
        else:
            refined_idx = mem_idx

        st, en = int(prop["start_step"]), int(prop["end_step"])
        chosen_pos: int | None = None
        if enforce_rules:
            win_metrics = compute_physical_metrics(clip10, refined_idx, st, en)
            for pos in eligible_pos:
                if _passes_physical_gate(GROUP_LABEL_NAMES[pos + 1], win_metrics, physics_bounds):
                    chosen_pos = pos
                    break
            if chosen_pos is None:
                continue
        else:
            chosen_pos = eligible_pos[0]

        cls_id = chosen_pos + 1
        cls_name = GROUP_LABEL_NAMES[cls_id]
        score = float(probs[cls_id])
        t_real = min(en - st, frame_probs.shape[1])
        win_dets[cls_name].append({
            "behavior": cls_name,
            "score": score,
            "member_indices": refined_idx,
            "mouse_ids": [clip10.ids[idx] for idx in refined_idx],
            "start_step": st,
            "end_step": en,
            "frame_curve": frame_probs[i, :t_real, cls_id],
        })

    # Step 2: Link overlapping/adjacent windows of same behavior & Jaccard >= 0.45
    events: list[dict[str, Any]] = []
    t_total = len(clip10.timestamps_10hz)
    for cls_name, dets in win_dets.items():
        dets.sort(key=lambda d: (d["start_step"], -d["score"]))
        clusters: list[list[dict[str, Any]]] = []
        for det in dets:
            placed = False
            for cl in clusters:
                cl_end = max(x["end_step"] for x in cl)
                cl_members = set().union(*(x["mouse_ids"] for x in cl))
                if det["start_step"] <= cl_end + 10 and _jaccard(det["mouse_ids"], cl_members) >= 0.45:
                    cl.append(det)
                    placed = True
                    break
            if not placed:
                clusters.append([det])

        for cl in clusters:
            best_det = max(cl, key=lambda x: x["score"])
            st = min(x["start_step"] for x in cl)
            en = max(x["end_step"] for x in cl)
            # Weighted member consensus across windows in cluster
            mem_votes: dict[int, float] = defaultdict(float)
            total_w = 0.0
            for x in cl:
                total_w += x["score"]
                for idx in x["member_indices"]:
                    mem_votes[idx] += x["score"]
            merged_idx = sorted([idx for idx, w in mem_votes.items() if w >= 0.40 * total_w])
            if len(merged_idx) < 3:
                merged_idx = sorted(best_det["member_indices"])

            # Refine boundaries using aggregated frame curve if > 12s; keep exact span when compact
            curve_sum = np.zeros(en - st, dtype=np.float32)
            curve_cnt = np.zeros(en - st, dtype=np.float32)
            for x in cl:
                xs, xe = x["start_step"] - st, x["end_step"] - st
                c_res = x["frame_curve"]
                if len(c_res) != (xe - xs):
                    c_res = np.interp(
                        np.linspace(0, len(c_res) - 1, xe - xs),
                        np.arange(len(c_res)),
                        c_res,
                    ).astype(np.float32)
                curve_sum[xs:xe] += c_res * x["score"]
                curve_cnt[xs:xe] += x["score"]
            curve = curve_sum / np.maximum(curve_cnt, 1e-6)
            if (en - st) > 120:
                active_steps = np.flatnonzero(curve >= 0.30)
                if len(active_steps) >= 20:
                    st_ref = st + int(active_steps[0])
                    en_ref = st + int(active_steps[-1]) + 1
                    st, en = st_ref, en_ref

            st = max(0, min(st, t_total - 1))
            en = max(st + 1, min(en, t_total))
            metrics = compute_physical_metrics(clip10, merged_idx, st, en)

            if enforce_rules and not _passes_physical_gate(cls_name, metrics, physics_bounds):
                continue

            start_frame = int(clip10.raw_frame_bounds[st, 0])
            end_frame = int(clip10.raw_frame_bounds[en - 1, 1]) - 1
            events.append({
                "mouse_ids": [int(clip10.ids[idx]) for idx in merged_idx],
                "behavior": cls_name,
                "behavior_zh": GROUP_LABEL_ZH[cls_name],
                "start_time": round(float(st / TARGET_HZ), 3),
                "end_time": round(float(en / TARGET_HZ), 3),
                "duration_s": round(float(metrics["duration_s"]), 3),
                "start_frame": start_frame,
                "end_frame": end_frame,
                "confidence": round(float(best_det["score"]), 4),
                "metrics": metrics,
            })

    # Step 3: Same-class dedup + Temporal Containment Cross-Class NMS
    return _nms_events(events)


@torch.no_grad()
def predict_video_directory(
    directory: str | Path,
    models: Sequence[torch.nn.Module],
    device: torch.device,
    *,
    class_thresholds: dict[str, float] | None = None,
    enforce_rules: bool = True,
    batch_size: int = 32,
    physics_bounds: dict[str, dict[str, float]] | None = None,
    stats_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run complete end-to-end group recognition on a tracked video directory without GT mouse_ids."""
    clip = load_group_clip(directory, require_annotations=False)
    clip10 = resample_tracks_10hz(clip)
    proposals = generate_video_proposals(clip10)
    if not proposals:
        return {
            "clip_id": clip.clip_id,
            "session_id": clip.session_id,
            "duration_s": round(clip10.duration_s, 3),
            "torso_px": round(clip.torso_px, 2),
            "cm_per_pixel": round(clip.cm_per_pixel, 6),
            "proposal_count": 0,
            "events": [],
        }

    feat_dicts = [extract_subgroup_tensors(p) for p in proposals]
    all_clip_probs: list[np.ndarray] = []
    all_frame_probs: list[np.ndarray] = []
    all_member_probs: list[np.ndarray] = []
    max_t = max(int(x["node_feats"].shape[1]) for x in feat_dicts)
    max_k = max(int(x["node_feats"].shape[0]) for x in feat_dicts)

    for st in range(0, len(feat_dicts), batch_size):
        chunk = feat_dicts[st:st + batch_size]
        batch = collate_feature_dicts(chunk)
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        c_prob_sum = None
        f_prob_sum = None
        m_prob_sum = None
        for mdl in models:
            mdl.eval()
            out = mdl(
                batch_dev["node_feats"],
                batch_dev["edge_feats"],
                batch_dev["hyper_feats"],
                batch_dev["node_mask"],
                batch_dev["time_mask"],
                batch_dev["mouse_mask"],
                batch_dev["duration_s"],
            )
            logits = out["clip_logits"].float()
            temp = getattr(mdl, "_calib_temperature", None)
            bias = getattr(mdl, "_calib_logit_bias", None)
            if temp is not None:
                logits = logits / max(1e-3, float(temp))
            if bias is not None:
                logits = logits + torch.as_tensor(bias, dtype=logits.dtype, device=logits.device)
            cp = torch.softmax(logits, dim=-1).cpu().numpy()
            fp = torch.softmax(out["frame_logits"], dim=-1).cpu().numpy()
            mp = torch.sigmoid(out["member_logits"]).cpu().numpy()
            c_prob_sum = cp if c_prob_sum is None else (c_prob_sum + cp)
            f_prob_sum = fp if f_prob_sum is None else (f_prob_sum + fp)
            m_prob_sum = mp if m_prob_sum is None else (m_prob_sum + mp)

        n_m = float(len(models))
        cp_avg = c_prob_sum / n_m
        fp_avg = f_prob_sum / n_m
        mp_avg = m_prob_sum / n_m

        # Pad chunk outputs to global (max_t, max_k)
        fp_pad = np.zeros((len(chunk), max_t, fp_avg.shape[-1]), dtype=np.float32)
        fp_pad[:, : fp_avg.shape[1]] = fp_avg
        mp_pad = np.zeros((len(chunk), max_k), dtype=np.float32)
        mp_pad[:, : mp_avg.shape[1]] = mp_avg

        all_clip_probs.append(cp_avg)
        all_frame_probs.append(fp_pad)
        all_member_probs.append(mp_pad)

    clip_probs = np.concatenate(all_clip_probs, axis=0)
    frame_probs = np.concatenate(all_frame_probs, axis=0)
    member_probs = np.concatenate(all_member_probs, axis=0)

    events = decode_video_group_events(
        clip10,
        proposals,
        clip_probs,
        frame_probs,
        member_probs,
        class_thresholds=class_thresholds,
        enforce_rules=enforce_rules,
        physics_bounds=physics_bounds,
        stats_json=stats_json,
    )
    return {
        "clip_id": clip.clip_id,
        "session_id": clip.session_id,
        "duration_s": round(clip10.duration_s, 3),
        "torso_px": round(clip.torso_px, 2),
        "cm_per_pixel": round(clip.cm_per_pixel, 6),
        "proposal_count": len(proposals),
        "events": events,
    }
