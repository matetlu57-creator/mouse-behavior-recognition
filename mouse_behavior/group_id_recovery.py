"""Inference-stage Region-Occupancy & ID Disappear/Reappear Associator for occluded Huddling/Dispersal."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .group_data import Resampled10HzClip


@dataclass
class RecoveryEvent:
    mouse_id: int
    mouse_index: int
    step: int
    time_s: float
    zone_id: int
    reason: str  # "occluded_in_zone" | "uncovered_inside" | "emerged_outside"


@dataclass
class TrackedZone:
    zone_id: int
    start_step: int
    last_step: int
    centroid_history: list[tuple[int, np.ndarray, float]] = field(default_factory=list)
    visible_members_ever: set[int] = field(default_factory=set)
    occluded_pool: dict[int, int] = field(default_factory=dict)  # mouse_index -> expire_step
    recovered_events: list[RecoveryEvent] = field(default_factory=list)
    step_all_members: dict[int, set[int]] = field(default_factory=dict)
    step_recovered_members: dict[int, set[int]] = field(default_factory=dict)


@dataclass
class ZoneRecoveryTrace:
    clip_id: str
    zones: list[TrackedZone]
    step_zone_snapshots: dict[int, list[dict[str, Any]]] = field(default_factory=dict)


class RegionOccupancyTracker:
    """Tracks compact mouse zones across 10Hz bins and recovers disappeared/reappeared mouse IDs."""

    def __init__(
        self,
        *,
        zone_pair_dist_bl: float = 2.6,
        min_visible_seed: int = 2,
        zone_match_dist_bl: float = 2.4,
        occlusion_ttl_steps: int = 150,  # 15.0s at 10 Hz
        outward_radial_vel_bl_s: float = 0.12,
        max_exit_annulus_mult: float = 3.2,
    ) -> None:
        self.zone_pair_dist_bl = zone_pair_dist_bl
        self.min_visible_seed = min_visible_seed
        self.zone_match_dist_bl = zone_match_dist_bl
        self.occlusion_ttl_steps = occlusion_ttl_steps
        self.outward_radial_vel_bl_s = outward_radial_vel_bl_s
        self.max_exit_annulus_mult = max_exit_annulus_mult

    def analyze(self, clip10: Resampled10HzClip) -> ZoneRecoveryTrace:
        c = clip10.center_xy    # [N, T, 2]
        v = clip10.velocity_xy  # [N, T, 2]
        m = clip10.valid_mask   # [N, T]
        n_mice, t_len = m.shape
        trace = ZoneRecoveryTrace(clip_id=clip10.clip_id, zones=[])
        if n_mice < 2 or t_len == 0:
            return trace

        prev_pos: dict[int, np.ndarray] = {}
        active_zones: list[TrackedZone] = []
        next_zone_id = 1
        zone_last_members: dict[int, set[int]] = {}
        zone_last_centroid: dict[int, np.ndarray] = {}
        zone_last_radius: dict[int, float] = {}

        for t in range(t_len):
            vis_idx = np.flatnonzero(m[:, t]).tolist()
            # 1) Build compact spatial components among currently observed mice
            comp_list: list[list[int]] = []
            if len(vis_idx) >= self.min_visible_seed:
                pts = c[vis_idx, t]
                dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
                adj = dmat <= self.zone_pair_dist_bl
                seen = [False] * len(vis_idx)
                for i in range(len(vis_idx)):
                    if seen[i]:
                        continue
                    stack = [i]
                    seen[i] = True
                    group = []
                    while stack:
                        u = stack.pop()
                        group.append(vis_idx[u])
                        for w in np.flatnonzero(adj[u]):
                            if not seen[w]:
                                seen[w] = True
                                stack.append(int(w))
                    if len(group) >= self.min_visible_seed:
                        comp_list.append(sorted(group))

            matched_zone_ids: set[int] = set()
            # 2) Match components to active zones or spawn new ones
            for group in comp_list:
                g_pts = c[group, t]
                g_cent = g_pts.mean(axis=0)
                g_rad = float(max(1.8, np.linalg.norm(g_pts - g_cent[None, :], axis=-1).max() + 0.6))
                g_set = set(group)

                best_z: TrackedZone | None = None
                best_score = -1.0
                for z in active_zones:
                    if z.zone_id in matched_zone_ids or (t - z.last_step) > 20:
                        continue
                    prev_cent = zone_last_centroid[z.zone_id]
                    dist_c = float(np.linalg.norm(g_cent - prev_cent))
                    ov = len(g_set & zone_last_members[z.zone_id])
                    if dist_c <= self.zone_match_dist_bl or ov >= 1:
                        score = ov * 2.0 - dist_c * 0.4
                        if score > best_score:
                            best_score = score
                            best_z = z

                if best_z is None:
                    best_z = TrackedZone(zone_id=next_zone_id, start_step=t, last_step=t)
                    next_zone_id += 1
                    active_zones.append(best_z)
                    trace.zones.append(best_z)
                    zone_last_members[best_z.zone_id] = set()
                    zone_last_centroid[best_z.zone_id] = g_cent
                    zone_last_radius[best_z.zone_id] = g_rad

                matched_zone_ids.add(best_z.zone_id)
                prev_mems = zone_last_members[best_z.zone_id]
                prev_cent = zone_last_centroid[best_z.zone_id]
                prev_rad = zone_last_radius[best_z.zone_id]

                # Prune expired occlusion entries
                best_z.occluded_pool = {
                    idx: exp for idx, exp in best_z.occluded_pool.items() if exp >= t
                }

                # Check Rule A: Disappeared INSIDE this zone
                disappeared = [idx for idx in prev_mems if idx not in g_set and not m[idx, t]]
                for idx in disappeared:
                    lp = prev_pos.get(idx)
                    if lp is None or float(np.linalg.norm(lp - prev_cent)) <= (prev_rad + 0.8):
                        best_z.occluded_pool[idx] = t + self.occlusion_ttl_steps
                        best_z.recovered_events.append(
                            RecoveryEvent(
                                mouse_id=int(clip10.ids[idx]),
                                mouse_index=idx,
                                step=t,
                                time_s=round(float(t / 10.0), 2),
                                zone_id=best_z.zone_id,
                                reason="occluded_in_zone",
                            )
                        )

                # Check Rule B: Reappeared INSIDE this zone (same occluded ID or new tracker ID uncovered inside)
                newly_visible_in_zone = [
                    idx for idx in g_set if idx not in prev_mems and (idx in best_z.occluded_pool or len(best_z.occluded_pool) > 0)
                ]
                for idx in newly_visible_in_zone:
                    best_z.recovered_events.append(
                        RecoveryEvent(
                            mouse_id=int(clip10.ids[idx]),
                            mouse_index=idx,
                            step=t,
                            time_s=round(float(t / 10.0), 2),
                            zone_id=best_z.zone_id,
                            reason="uncovered_inside",
                        )
                    )
                    best_z.occluded_pool.pop(idx, None)

                best_z.last_step = t
                best_z.centroid_history.append((t, g_cent.copy(), g_rad))
                best_z.visible_members_ever.update(g_set)
                zone_last_members[best_z.zone_id] = g_set
                zone_last_centroid[best_z.zone_id] = g_cent
                zone_last_radius[best_z.zone_id] = g_rad

            # 3) Check Rule C on all recently active zones (even after members start dispersing below min_visible_seed)
            for z in active_zones:
                if (t - z.last_step) > 80:
                    continue
                z.occluded_pool = {idx: exp for idx, exp in z.occluded_pool.items() if exp >= t}
                z_cent = zone_last_centroid[z.zone_id]
                z_rad = zone_last_radius[z.zone_id]
                vis_in_z = set()
                if z.zone_id in matched_zone_ids:
                    vis_in_z = set(zone_last_members[z.zone_id])

                # Also capture mice already inside or emerging radially outward from zone
                emerged_set: set[int] = set(z.occluded_pool.keys())
                if z.occluded_pool or vis_in_z:
                    for idx in vis_idx:
                        if idx in vis_in_z:
                            continue
                        pos = c[idx, t]
                        offset = pos - z_cent
                        dist = float(np.linalg.norm(offset))
                        if dist <= z_rad + 0.6:
                            if z.occluded_pool or idx in z.visible_members_ever:
                                emerged_set.add(idx)
                                if idx in z.occluded_pool:
                                    z.recovered_events.append(
                                        RecoveryEvent(
                                            mouse_id=int(clip10.ids[idx]),
                                            mouse_index=idx,
                                            step=t,
                                            time_s=round(float(t / 10.0), 2),
                                            zone_id=z.zone_id,
                                            reason="uncovered_inside",
                                        )
                                    )
                                    z.occluded_pool.pop(idx, None)
                        elif z_rad < dist <= z_rad * self.max_exit_annulus_mult and dist > 1e-4:
                            rad_vel = float(np.dot(v[idx, t], offset / dist))
                            if rad_vel >= self.outward_radial_vel_bl_s and (
                                z.occluded_pool or idx in z.visible_members_ever
                            ):
                                emerged_set.add(idx)
                                z.visible_members_ever.add(idx)
                                if not any(
                                    ev.mouse_index == idx and abs(ev.step - t) <= 10 and ev.reason == "emerged_outside"
                                    for ev in z.recovered_events
                                ):
                                    z.recovered_events.append(
                                        RecoveryEvent(
                                            mouse_id=int(clip10.ids[idx]),
                                            mouse_index=idx,
                                            step=t,
                                            time_s=round(float(t / 10.0), 2),
                                            zone_id=z.zone_id,
                                            reason="emerged_outside",
                                        )
                                    )
                                z.occluded_pool.pop(idx, None)

                all_step = vis_in_z | emerged_set
                rec_step = {ev.mouse_index for ev in z.recovered_events if (t - 25) <= ev.step <= t} | set(z.occluded_pool.keys())
                if len(all_step) >= 3:
                    z.step_all_members[t] = all_step
                    if rec_step:
                        z.step_recovered_members[t] = rec_step
                    trace.step_zone_snapshots.setdefault(t, []).append({
                        "zone_id": z.zone_id,
                        "members": sorted(all_step),
                        "recovered": sorted(rec_step),
                        "centroid": z_cent.copy(),
                    })

            for idx in vis_idx:
                prev_pos[idx] = c[idx, t].copy()

        return trace


def _jaccard_idx(a: set[int] | list[int], b: set[int] | list[int]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / max(1, len(sa | sb))


def augment_proposals_with_zone_recovery(
    clip10: Resampled10HzClip,
    proposals: list[dict[str, Any]],
    trace: ZoneRecoveryTrace,
) -> list[dict[str, Any]]:
    """Recover Stage-1 candidate subgroups when occluded mice push a visible pair to >=3."""
    if not trace.zones:
        return proposals
    out = list(proposals)
    window_buckets: dict[tuple[int, int], list[set[int]]] = {}
    for p in proposals:
        key = (int(p["start_step"]), int(p["end_step"]))
        window_buckets.setdefault(key, []).append(set(p["member_indices"]))

    # Find contiguous step intervals from existing proposals or clip windows
    all_windows = sorted(window_buckets.keys())
    if not all_windows:
        t_len = len(clip10.timestamps_10hz)
        if t_len >= 30:
            all_windows = [(0, min(t_len, 150))]

    for st, en in all_windows:
        existing = window_buckets.setdefault((st, en), [])
        for z in trace.zones:
            steps_in = [t for t in z.step_all_members if st <= t < en]
            if len(steps_in) < max(5, (en - st) // 4):
                continue
            cand_set: set[int] = set()
            rec_set: set[int] = set()
            for t in steps_in:
                cand_set.update(z.step_all_members.get(t, ()))
                rec_set.update(z.step_recovered_members.get(t, ()))
            if len(cand_set) < 3 or len(cand_set) > 8 or not rec_set:
                continue
            if any(_jaccard_idx(cand_set, ex) >= 0.80 for ex in existing):
                continue
            existing.append(cand_set)
            out.append({
                "start_step": st,
                "end_step": en,
                "member_indices": sorted(cand_set),
                "has_recovered_ids": True,
                "recovered_indices": sorted(rec_set),
                "zone_id": z.zone_id,
            })
    return out


def enrich_events_with_recovered_ids(
    clip10: Resampled10HzClip,
    events: list[dict[str, Any]],
    trace: ZoneRecoveryTrace,
) -> list[dict[str, Any]]:
    """Attach zone-occluded / uncovered / emerged mouse IDs to Huddling & Dispersal events."""
    if not events or not trace.zones:
        return events

    id_to_idx = {int(tid): idx for idx, tid in enumerate(clip10.ids)}
    for ev in events:
        if ev.get("behavior") not in ("Huddling", "Dispersal"):
            ev.setdefault("recovered_mouse_ids", [])
            continue
        ev_st = int(round(float(ev["start_time"]) * 10.0))
        ev_en = int(round(float(ev["end_time"]) * 10.0))
        ev_idxs = {id_to_idx[m] for m in ev["mouse_ids"] if m in id_to_idx}

        best_zone: TrackedZone | None = None
        best_ov = 0
        for z in trace.zones:
            ov_steps = [t for t in z.step_all_members if (ev_st - 10) <= t <= (ev_en + 10)]
            if not ov_steps:
                continue
            z_all = set().union(*(z.step_all_members[t] for t in ov_steps))
            shared = len(ev_idxs & z_all)
            if shared >= 2 and shared > best_ov:
                best_ov = shared
                best_zone = z

        if best_zone is None:
            ev.setdefault("recovered_mouse_ids", [])
            continue

        added_mids: list[int] = []
        evidence: list[dict[str, Any]] = []
        current_set = set(int(m) for m in ev["mouse_ids"])
        for rec in best_zone.recovered_events:
            if (ev_st - 15) <= rec.step <= (ev_en + 15) and rec.reason in (
                "occluded_in_zone", "uncovered_inside", "emerged_outside"
            ):
                if rec.mouse_id not in current_set:
                    current_set.add(rec.mouse_id)
                    added_mids.append(rec.mouse_id)
                evidence.append({
                    "mouse_id": rec.mouse_id,
                    "time_s": rec.time_s,
                    "reason": rec.reason,
                    "zone_id": rec.zone_id,
                })
        if added_mids:
            ev["mouse_ids"] = sorted(current_set)
            ev["recovered_mouse_ids"] = sorted(set(added_mids))
            ev["recovery_evidence"] = evidence
        else:
            ev.setdefault("recovered_mouse_ids", [])
    return events
