"""Cross-domain 10 Hz group-behavior data loader, calibration, and subgroup builder."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np


KEYPOINT_NAMES = (
    "nose",
    "left_ear",
    "right_ear",
    "base_of_neck",
    "left_hip",
    "right_hip",
    "base_of_tail",
)

GROUP_LABEL_NAMES = (
    "none",
    "aggregation",
    "huddle",
    "synchrony",
    "dispersion",
)

GROUP_LABEL_TO_ID = {name: i for i, name in enumerate(GROUP_LABEL_NAMES)}

GROUP_LABEL_ZH = {
    "none": "非目标群体行为",
    "aggregation": "社会聚集",
    "huddle": "扎堆",
    "synchrony": "群体同步运动",
    "dispersion": "群体分散",
}

TARGET_FOLDER_TO_LABEL = {
    "Social clustering": "aggregation",
    "Huddling": "huddle",
    "Group locomotion": "synchrony",
    "Dispersal": "dispersion",
}

DATASET_BEHAVIOR_NAMES = (
    "none",
    "Social clustering",
    "Huddling",
    "Group locomotion",
    "Dispersal",
)

LABEL_ID_TO_DATASET_NAME = {i: name for i, name in enumerate(DATASET_BEHAVIOR_NAMES)}

LEGACY_TO_DATASET_NAME = {
    "none": "none",
    "aggregation": "Social clustering",
    "huddle": "Huddling",
    "synchrony": "Group locomotion",
    "dispersion": "Dispersal",
}

DATASET_NAME_TO_LABEL_ID = {name: i for i, name in enumerate(DATASET_BEHAVIOR_NAMES)}

DATASET_BEHAVIOR_ZH = {
    "none": "无群体目标行为",
    "Social clustering": "社会聚集",
    "Huddling": "扎堆",
    "Group locomotion": "群体同步运动",
    "Dispersal": "群体分散",
}

NEGATIVE_SOURCE_FOLDERS = (
    "Together",
    "Isolation",
    "Moving",
    "Static",
    "Rearing",
    "Grooming",
    "Attack",
    "Chasing",
    "Approach",
    "Snout-head_contact",
    "Snout-rear_contact",
)

MIN_DURATION_RULES_SEC = {
    "aggregation": 3.0,
    "huddle": 5.0,
    "synchrony": 3.0,
    "dispersion": 5.0,
}

DISPERSION_MIN_SEPARATION_CM = 5.0
TORSO_CM_REF = 4.75
TARGET_HZ = 10.0
MAX_WINDOW_STEPS = 160  # 16.0 s at 10 Hz


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _point_name(value: str) -> str:
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def canonical_session_id(video_filename: str | None) -> str:
    if not video_filename:
        return "UNKNOWN"
    stem = Path(str(video_filename)).stem
    return re.sub(r"_part\d+.*$", "", stem)


def _extract_events(annotation: Any) -> list[dict[str, Any]]:
    if isinstance(annotation, list):
        return [x for x in annotation if isinstance(x, dict)]
    if isinstance(annotation, dict) and isinstance(annotation.get("events"), list):
        return [x for x in annotation["events"] if isinstance(x, dict)]
    if isinstance(annotation, dict) and "behavior" in annotation:
        return [annotation]
    return []


@dataclass
class GroupClipRaw:
    directory: Path
    clip_id: str
    session_id: str
    width: int
    height: int
    fps: float
    frame_count: int
    torso_px: float
    cm_per_pixel: float
    ids: list[int]
    timestamps: np.ndarray        # [T_raw] float64 seconds from clip start
    raw_xy: np.ndarray            # [N, T_raw, 7, 2] float32 pixels
    confidence: np.ndarray        # [N, T_raw, 7] float32
    point_mask: np.ndarray        # [N, T_raw, 7] bool
    observation_mask: np.ndarray  # [N, T_raw] bool
    boxes: np.ndarray             # [N, T_raw, 4] float32 pixels
    box_valid: np.ndarray         # [N, T_raw] bool
    annotations: list[dict[str, Any]]
    metadata: dict[str, Any]
    source_video: str = ""
    source_start_frame: int = 0


def _extract_source_span(metadata: dict[str, Any]) -> tuple[str, int, int] | None:
    """Return (video_filename, start_frame, end_frame) across metadata v1/v2 schemas."""
    src = metadata.get("source")
    if not isinstance(src, dict):
        return None
    video_filename = str(src.get("video_filename") or "").strip()
    if not video_filename:
        return None
    clip_src = src.get("clip") if isinstance(src.get("clip"), dict) else {}
    sf = src.get("start_frame", clip_src.get("start_frame"))
    ef = src.get("end_frame", clip_src.get("end_frame"))
    if sf is None or ef is None:
        return None
    return video_filename, int(sf), int(ef)


def _estimate_torso_px(
    raw_xy: np.ndarray,
    point_mask: np.ndarray,
    width: int,
    height: int,
    metadata: dict[str, Any],
) -> tuple[float, float]:
    """Return (torso_px, cm_per_pixel) using distance_scale or self-calibration."""
    ds = metadata.get("distance_scale")
    if isinstance(ds, dict) and ds.get("cm_per_pixel") is not None:
        cm_px = float(ds["cm_per_pixel"])
        if math.isfinite(cm_px) and cm_px > 0:
            return TORSO_CM_REF / cm_px, cm_px

    # neck=3, tail=6
    neck_tail_valid = point_mask[..., 3] & point_mask[..., 6]
    if int(neck_tail_valid.sum()) >= 5:
        diffs = raw_xy[..., 3, :] - raw_xy[..., 6, :]
        dists = np.linalg.norm(diffs, axis=-1)[neck_tail_valid]
        max_dim = float(max(width, height))
        dists = dists[(dists > 8.0) & (dists < 0.45 * max_dim)]
        if len(dists) >= 5:
            torso_px = float(np.median(dists))
            return torso_px, TORSO_CM_REF / torso_px

    # fallback: nose(0) to tail(6)
    nose_tail_valid = point_mask[..., 0] & point_mask[..., 6]
    if int(nose_tail_valid.sum()) >= 5:
        diffs = raw_xy[..., 0, :] - raw_xy[..., 6, :]
        dists = np.linalg.norm(diffs, axis=-1)[nose_tail_valid]
        max_dim = float(max(width, height))
        dists = dists[(dists > 12.0) & (dists < 0.65 * max_dim)]
        if len(dists) >= 5:
            torso_px = 0.678 * float(np.median(dists))
            return torso_px, TORSO_CM_REF / torso_px

    torso_px = 0.025 * float(max(width, height))
    return torso_px, TORSO_CM_REF / torso_px


def load_group_clip(
    directory: str | Path,
    *,
    confidence_threshold: float = 0.2,
    require_annotations: bool = True,
) -> GroupClipRaw:
    """Load a clip directory into raw pixel coordinates without mouse-count cap."""
    directory = Path(directory).expanduser().resolve()
    meta_path = directory / "metadata.json"
    tracks_path = directory / "tracks.json"
    anno_path = directory / "annotation.json"
    if not meta_path.is_file() or not tracks_path.is_file():
        raise FileNotFoundError(f"Missing metadata.json or tracks.json in {directory}")

    metadata = _read_json(meta_path)
    tracks = _read_json(tracks_path)
    annotations = _extract_events(_read_json(anno_path)) if anno_path.is_file() else []
    if require_annotations and not annotations:
        raise ValueError(f"No annotations found in {directory}")

    clip = metadata["clip"]
    frame_count = int(clip["frame_count"])
    width = int(clip["width"])
    height = int(clip["height"])
    fps = float(clip["fps"])
    frame_origin = int(metadata.get("tracks", {}).get("frame_origin", 0))
    time_origin = float(metadata.get("tracks", {}).get("time_origin", 0.0))

    raw_names = [_point_name(n) for n in metadata["pose"]["keypoint_names"]]
    permutation = [raw_names.index(n) for n in KEYPOINT_NAMES]

    row_map: dict[int, dict[str, Any]] = {}
    id_set: set[int] = set()
    for row in tracks:
        if not isinstance(row, dict):
            continue
        frame = int(row["frame"]) - frame_origin
        if not (0 <= frame < frame_count):
            continue
        row_map[frame] = row
        for det in row.get("detections") or []:
            if isinstance(det, dict) and det.get("track_id") is not None:
                id_set.add(int(det["track_id"]))

    ids = sorted(id_set)
    if not ids:
        raise ValueError(f"No tracked detections found in {directory}")
    id_index = {tid: i for i, tid in enumerate(ids)}
    n_mice = len(ids)

    raw_xy = np.zeros((n_mice, frame_count, 7, 2), dtype=np.float32)
    confidence = np.zeros((n_mice, frame_count, 7), dtype=np.float32)
    point_mask = np.zeros((n_mice, frame_count, 7), dtype=bool)
    observation_mask = np.zeros((n_mice, frame_count), dtype=bool)
    boxes = np.zeros((n_mice, frame_count, 4), dtype=np.float32)
    box_valid = np.zeros((n_mice, frame_count), dtype=bool)
    timestamps = np.arange(frame_count, dtype=np.float64) / max(fps, 1e-3)

    for frame, row in row_map.items():
        if row.get("time") is not None:
            t_val = float(row["time"]) - time_origin
            if math.isfinite(t_val):
                timestamps[frame] = t_val
        for det in row.get("detections") or []:
            if not isinstance(det, dict) or det.get("track_id") is None:
                continue
            idx = id_index[int(det["track_id"])]
            box = det.get("box")
            has_valid_box = False
            if box is not None and len(box) == 4:
                b_arr = np.asarray(box, dtype=np.float32)
                if np.isfinite(b_arr).all() and b_arr[2] > b_arr[0] and b_arr[3] > b_arr[1]:
                    boxes[idx, frame] = b_arr
                    box_valid[idx, frame] = True
                    has_valid_box = True

            raw_kp = det.get("keypoints") or []
            has_valid_kp = False
            if len(raw_kp) == 7:
                cleaned_kp = [
                    [np.nan, np.nan, 0.0] if (pt is None or len(pt) < 3 or pt[0] is None or pt[1] is None or pt[2] is None)
                    else [float(pt[0]), float(pt[1]), float(pt[2])]
                    for pt in raw_kp
                ]
                kp = np.asarray(cleaned_kp, dtype=np.float32)[permutation]
                valid = np.isfinite(kp).all(axis=-1)
                valid &= (kp[:, 2] >= confidence_threshold) & (kp[:, 2] <= 1.0)
                valid &= (kp[:, 0] >= -5.0) & (kp[:, 0] <= width + 5.0)
                valid &= (kp[:, 1] >= -5.0) & (kp[:, 1] <= height + 5.0)
                raw_xy[idx, frame] = np.where(valid[:, None], kp[:, :2], 0.0)
                confidence[idx, frame] = np.where(valid, kp[:, 2], 0.0)
                point_mask[idx, frame] = valid
                has_valid_kp = bool(valid.any())
            if has_valid_kp or has_valid_box:
                observation_mask[idx, frame] = True

    # Ensure strictly increasing timestamps
    if frame_count >= 2:
        t0 = timestamps[0]
        timestamps = timestamps - t0
        if not (np.diff(timestamps) > 0).all():
            timestamps = np.arange(frame_count, dtype=np.float64) / max(fps, 1e-3)
    else:
        timestamps = np.zeros(1, dtype=np.float64)

    torso_px, cm_per_pixel = _estimate_torso_px(raw_xy, point_mask, width, height, metadata)
    src = metadata.get("source") or {}
    session_id = canonical_session_id(src.get("video_filename"))
    span = _extract_source_span(metadata)

    return GroupClipRaw(
        directory=directory,
        clip_id=f"{directory.parent.name}/{directory.name}",
        session_id=session_id,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        torso_px=torso_px,
        cm_per_pixel=cm_per_pixel,
        ids=ids,
        timestamps=timestamps,
        raw_xy=raw_xy,
        confidence=confidence,
        point_mask=point_mask,
        observation_mask=observation_mask,
        boxes=boxes,
        box_valid=box_valid,
        annotations=annotations,
        metadata=metadata,
        source_video=span[0] if span else str(src.get("video_filename") or ""),
        source_start_frame=span[1] if span else 0,
    )


@dataclass
class Resampled10HzClip:
    clip_id: str
    session_id: str
    ids: list[int]
    fps_raw: float
    frame_count_raw: int
    torso_px: float
    cm_per_pixel: float
    duration_s: float
    timestamps_10hz: np.ndarray  # [T] float32
    center_xy: np.ndarray        # [N, T, 2] float32 (BL units)
    velocity_xy: np.ndarray      # [N, T, 2] float32 (BL/s)
    heading_xy: np.ndarray       # [N, T, 2] float32 unit vector
    torso_ratio: np.ndarray      # [N, T] float32 (torso / L_torso)
    mean_conf: np.ndarray        # [N, T] float32
    valid_mask: np.ndarray       # [N, T] bool
    kps_xy: np.ndarray           # [N, T, 7, 2] float32 (BL units)
    kps_mask: np.ndarray         # [N, T, 7] bool
    raw_frame_bounds: np.ndarray # [T, 2] int32 [start_raw, end_raw_excl]


def _compute_centers_and_velocities_raw(clip: GroupClipRaw) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute raw-rate centers (BL), support signature, heading, torso ratio, and smoothed velocity (BL/s)."""
    n_mice, t_raw, _ = clip.point_mask.shape
    scale = max(clip.torso_px, 1e-3)
    xy_bl = clip.raw_xy / scale
    pm = clip.point_mask

    # Prefer exact neck(3)+tail(6) midpoint; otherwise torso mean; otherwise all-kp mean.
    has_neck_tail = pm[..., 3] & pm[..., 6]
    torso_pm = pm[..., [3, 4, 5, 6]]
    has_torso = torso_pm.any(axis=-1)

    center = np.zeros((n_mice, t_raw, 2), dtype=np.float32)
    support_sig = np.zeros((n_mice, t_raw), dtype=np.int32)

    # Bitmask of keypoints used for center calculation
    bit_weights = (1 << np.arange(7, dtype=np.int32)).reshape(1, 1, 7)

    # 1. Exact neck+tail midpoint
    nt_mid = 0.5 * (xy_bl[..., 3, :] + xy_bl[..., 6, :])
    # 2. Torso subset mean
    t_cnt = np.maximum(torso_pm.sum(axis=-1, keepdims=True), 1)
    t_mean = (xy_bl[..., [3, 4, 5, 6], :] * torso_pm[..., None]).sum(axis=2) / t_cnt
    # 3. All valid mean
    a_cnt = np.maximum(pm.sum(axis=-1, keepdims=True), 1)
    a_mean = (xy_bl * pm[..., None]).sum(axis=2) / a_cnt
    # 4. SAM2 box-only fallback
    has_any_kp = pm.any(axis=-1)
    box_only = (~has_any_kp) & clip.box_valid
    box_center = 0.5 * (clip.boxes[..., :2] + clip.boxes[..., 2:]) / scale

    center = np.where(has_neck_tail[..., None], nt_mid, np.where(has_torso[..., None], t_mean, a_mean))
    center = np.where(box_only[..., None], box_center, center)
    valid = has_any_kp | box_only
    center = np.where(valid[..., None], center, 0.0)

    sig_all = (pm.astype(np.int32) * bit_weights).sum(axis=-1)
    sig_torso = (torso_pm.astype(np.int32) * (1 << np.array([3, 4, 5, 6], dtype=np.int32)).reshape(1, 1, 4)).sum(axis=-1)
    support_sig = np.where(has_neck_tail, (1 << 3) | (1 << 6), np.where(has_torso, sig_torso, sig_all))
    support_sig = np.where(box_only, -1, support_sig)

    # Heading: tail(6)->neck(3), fallback tail(6)->nose(0), fallback hips->ears
    head_vec = np.zeros((n_mice, t_raw, 2), dtype=np.float32)
    v_nt = xy_bl[..., 3, :] - xy_bl[..., 6, :]
    v_no = xy_bl[..., 0, :] - xy_bl[..., 6, :]
    has_no = pm[..., 0] & pm[..., 6]
    head_vec = np.where(has_neck_tail[..., None], v_nt, np.where(has_no[..., None], v_no, 0.0))
    norms = np.linalg.norm(head_vec, axis=-1, keepdims=True)
    heading_xy = np.where(norms > 1e-4, head_vec / np.maximum(norms, 1e-6), 0.0).astype(np.float32)

    # Torso length ratio
    torso_dist = np.linalg.norm(v_nt, axis=-1)
    torso_ratio = np.where(has_neck_tail, torso_dist, 1.0).astype(np.float32)

    # Smoothed center (only averaging same-support neighbors within +/-2 frames)
    smooth_c = center.copy()
    if t_raw >= 3:
        weights = (-2, -1, 0, 1, 2)
        kernels = (0.1, 0.2, 0.4, 0.2, 0.1)
        num = np.zeros_like(center)
        den = np.zeros((n_mice, t_raw, 1), dtype=np.float32)
        for off, w in zip(weights, kernels):
            if off == 0:
                m = valid
                num += np.where(m[..., None], center * w, 0.0)
                den += np.where(m[..., None], w, 0.0)
            elif off < 0:
                k = -off
                m = valid[:, k:] & valid[:, :-k] & (support_sig[:, k:] == support_sig[:, :-k])
                num[:, k:] += np.where(m[..., None], center[:, :-k] * w, 0.0)
                den[:, k:] += np.where(m[..., None], w, 0.0)
            else:
                k = off
                m = valid[:, :-k] & valid[:, k:] & (support_sig[:, :-k] == support_sig[:, k:])
                num[:, :-k] += np.where(m[..., None], center[:, k:] * w, 0.0)
                den[:, :-k] += np.where(m[..., None], w, 0.0)
        smooth_c = np.where(den > 0, num / np.maximum(den, 1e-6), center)

    # Central/backward difference velocity across matched support_sig only
    vel = np.zeros_like(center)
    ts = clip.timestamps
    if t_raw >= 2:
        # Backward difference first, then upgrade interior points with central difference
        dt_b = np.maximum(ts[1:] - ts[:-1], 1e-4).astype(np.float32)
        m_b = valid[:, 1:] & valid[:, :-1] & (support_sig[:, 1:] == support_sig[:, :-1]) & (dt_b[None, :] <= 0.35)
        vel[:, 1:] = np.where(m_b[..., None], (smooth_c[:, 1:] - smooth_c[:, :-1]) / dt_b[None, :, None], 0.0)
        if t_raw >= 3:
            dt_c = np.maximum(ts[2:] - ts[:-2], 1e-4).astype(np.float32)
            m_c = valid[:, 2:] & valid[:, :-2] & (support_sig[:, 2:] == support_sig[:, :-2]) & (dt_c[None, :] <= 0.5)
            vel_c = (smooth_c[:, 2:] - smooth_c[:, :-2]) / dt_c[None, :, None]
            vel[:, 1:-1] = np.where(m_c[..., None], vel_c, vel[:, 1:-1])

    # Clamp extreme tracker teleport glitches (> 25 BL/s ~ 120 cm/s)
    speed = np.linalg.norm(vel, axis=-1, keepdims=True)
    vel = np.where(speed > 25.0, vel * (25.0 / np.maximum(speed, 1e-6)), vel).astype(np.float32)
    # Use velocity direction as fallback heading for box-only SAM2 detections when moving
    vel_norm = np.linalg.norm(vel, axis=-1, keepdims=True)
    no_head = np.linalg.norm(heading_xy, axis=-1, keepdims=True) < 1e-4
    heading_xy = np.where(
        no_head & box_only[..., None] & (vel_norm > 0.35),
        vel / np.maximum(vel_norm, 1e-6),
        heading_xy,
    ).astype(np.float32)
    return smooth_c, vel, heading_xy, torso_ratio, valid


def resample_tracks_10hz(clip: GroupClipRaw, target_hz: float = TARGET_HZ) -> Resampled10HzClip:
    """Resample raw ~30 Hz trajectories into uniform 10 Hz bins in Body-Length (BL) units."""
    smooth_c, vel, heading_xy, torso_ratio, valid = _compute_centers_and_velocities_raw(clip)
    scale = max(clip.torso_px, 1e-3)
    kps_bl = (clip.raw_xy / scale).astype(np.float32)

    dt_raw_med = float(np.median(np.diff(clip.timestamps))) if len(clip.timestamps) >= 2 else 1.0 / max(clip.fps, 1.0)
    total_dur = float(clip.timestamps[-1] + dt_raw_med) if len(clip.timestamps) >= 1 else 1.0 / target_hz
    t_steps = max(1, int(round(total_dur * target_hz)))

    n_mice = len(clip.ids)
    center_10 = np.zeros((n_mice, t_steps, 2), dtype=np.float32)
    vel_10 = np.zeros((n_mice, t_steps, 2), dtype=np.float32)
    head_10 = np.zeros((n_mice, t_steps, 2), dtype=np.float32)
    torso_10 = np.ones((n_mice, t_steps), dtype=np.float32)
    conf_10 = np.zeros((n_mice, t_steps), dtype=np.float32)
    valid_10 = np.zeros((n_mice, t_steps), dtype=bool)
    kps_10 = np.zeros((n_mice, t_steps, 7, 2), dtype=np.float32)
    kpm_10 = np.zeros((n_mice, t_steps, 7), dtype=bool)
    raw_bounds = np.zeros((t_steps, 2), dtype=np.int32)

    bin_idx = np.clip((clip.timestamps * target_hz).astype(np.int32), 0, t_steps - 1)
    kp_has_any = clip.point_mask.any(axis=-1)
    mean_conf_raw = np.where(
        kp_has_any,
        (clip.confidence * clip.point_mask).sum(axis=-1) / np.maximum(clip.point_mask.sum(axis=-1), 1),
        np.where(clip.box_valid, 0.5, 0.0),
    ).astype(np.float32)

    for b in range(t_steps):
        frames = np.flatnonzero(bin_idx == b)
        if len(frames) == 0:
            approx = min(clip.frame_count - 1, max(0, int(round((b / target_hz) * clip.fps))))
            raw_bounds[b] = [approx, min(clip.frame_count, approx + 1)]
            continue
        raw_bounds[b] = [int(frames[0]), int(frames[-1]) + 1]
        v_b = valid[:, frames]  # [N, F]
        cnt = v_b.sum(axis=1)   # [N]
        has_obs = cnt > 0
        valid_10[:, b] = has_obs
        denom = np.maximum(cnt, 1)[:, None].astype(np.float32)
        center_10[:, b] = (smooth_c[:, frames] * v_b[..., None]).sum(axis=1) / denom
        vel_10[:, b] = (vel[:, frames] * v_b[..., None]).sum(axis=1) / denom
        h_sum = (heading_xy[:, frames] * v_b[..., None]).sum(axis=1)
        h_norm = np.linalg.norm(h_sum, axis=-1, keepdims=True)
        head_10[:, b] = np.where(h_norm > 1e-4, h_sum / np.maximum(h_norm, 1e-6), 0.0)
        torso_10[:, b] = np.where(has_obs, (torso_ratio[:, frames] * v_b).sum(axis=1) / denom[:, 0], 1.0)
        conf_10[:, b] = np.where(has_obs, (mean_conf_raw[:, frames] * v_b).sum(axis=1) / denom[:, 0], 0.0)

        kp_m_b = clip.point_mask[:, frames]  # [N, F, 7]
        kp_cnt = kp_m_b.sum(axis=1)          # [N, 7]
        kpm_10[:, b] = kp_cnt > 0
        kps_10[:, b] = (kps_bl[:, frames] * kp_m_b[..., None]).sum(axis=1) / np.maximum(kp_cnt, 1)[..., None]

    timestamps_10 = (np.arange(t_steps, dtype=np.float32) + 0.5) / float(target_hz)
    return Resampled10HzClip(
        clip_id=clip.clip_id,
        session_id=clip.session_id,
        ids=clip.ids,
        fps_raw=clip.fps,
        frame_count_raw=clip.frame_count,
        torso_px=clip.torso_px,
        cm_per_pixel=clip.cm_per_pixel,
        duration_s=total_dur,
        timestamps_10hz=timestamps_10,
        center_xy=center_10,
        velocity_xy=vel_10,
        heading_xy=head_10,
        torso_ratio=torso_10,
        mean_conf=conf_10,
        valid_mask=valid_10,
        kps_xy=kps_10,
        kps_mask=kpm_10,
        raw_frame_bounds=raw_bounds,
    )


def slice_or_resample_subgroup(
    clip10: Resampled10HzClip,
    member_indices: list[int],
    start_step: int,
    end_step: int,
    *,
    max_steps: int = MAX_WINDOW_STEPS,
    distractor_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Extract a subgroup window [K, T, ...] preserving full start-to-end dynamics up to max_steps."""
    sub_indices = list(member_indices)
    is_member = [1.0] * len(member_indices)
    if distractor_indices:
        sub_indices.extend(distractor_indices)
        is_member.extend([0.0] * len(distractor_indices))

    length = end_step - start_step
    if length <= max_steps:
        idx = np.arange(start_step, end_step, dtype=np.int64)
    else:
        idx = np.unique(np.round(np.linspace(start_step, end_step - 1, max_steps)).astype(np.int64))

    ts = clip10.timestamps_10hz[idx]
    duration_s = float((end_step - start_step) / TARGET_HZ)
    return {
        "clip_id": clip10.clip_id,
        "session_id": clip10.session_id,
        "mouse_ids": [clip10.ids[i] for i in sub_indices],
        "gt_member_mask": np.asarray(is_member, dtype=np.float32),
        "torso_px": float(clip10.torso_px),
        "cm_per_pixel": float(clip10.cm_per_pixel),
        "duration_s": duration_s,
        "timestamps": (ts - ts[0]).astype(np.float32),
        "center_xy": clip10.center_xy[sub_indices][:, idx].astype(np.float32),
        "velocity_xy": clip10.velocity_xy[sub_indices][:, idx].astype(np.float32),
        "heading_xy": clip10.heading_xy[sub_indices][:, idx].astype(np.float32),
        "torso_ratio": clip10.torso_ratio[sub_indices][:, idx].astype(np.float32),
        "mean_conf": clip10.mean_conf[sub_indices][:, idx].astype(np.float32),
        "valid_mask": clip10.valid_mask[sub_indices][:, idx].astype(bool),
        "kps_xy": clip10.kps_xy[sub_indices][:, idx].astype(np.float32),
        "kps_mask": clip10.kps_mask[sub_indices][:, idx].astype(bool),
    }


def _looks_like_unannotated_positive(
    clip10: Resampled10HzClip,
    indices: list[int],
    start_step: int,
    end_step: int,
) -> bool:
    """Conservative physics filter to avoid putting unannotated positive bystander groups into negative set."""
    if len(indices) < 3:
        return False
    dur = (end_step - start_step) / TARGET_HZ
    c = clip10.center_xy[indices, start_step:end_step]     # [K, T, 2]
    v = clip10.velocity_xy[indices, start_step:end_step]   # [K, T, 2]
    m = clip10.valid_mask[indices, start_step:end_step]    # [K, T]
    t_len = c.shape[1]
    if t_len < 15:
        return False

    # Pairwise distances [K, K, T]
    diff = c[:, None, :, :] - c[None, :, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    pm = m[:, None, :] & m[None, :, :]
    tri = np.triu(np.ones((len(indices), len(indices)), dtype=bool), k=1)[..., None]
    pm = pm & tri

    frame_has_pair = pm.any(axis=(0, 1))
    if int(frame_has_pair.sum()) < 10:
        return False
    mean_d = np.where(frame_has_pair, (dist * pm).sum(axis=(0, 1)) / np.maximum(pm.sum(axis=(0, 1)), 1), np.nan)

    # 1) Unannotated huddle: compact < 1.8 BL for >= 4.5s
    if dur >= 4.5 and float(np.nanmean(mean_d < 1.8)) > 0.75:
        return True

    # 2) Unannotated synchrony: moving speed > 0.6 BL/s with polarization > 0.78 for >= 2.8s
    spd = np.linalg.norm(v, axis=-1)
    u_v = np.where(spd[..., None] > 0.2, v / np.maximum(spd[..., None], 1e-6), 0.0)
    k_obs = m.sum(axis=0)
    pol = np.linalg.norm((u_v * m[..., None]).sum(axis=0), axis=-1) / np.maximum(k_obs, 1)
    mean_spd = (spd * m).sum(axis=0) / np.maximum(k_obs, 1)
    if dur >= 2.8 and float(((pol > 0.78) & (mean_spd > 0.6) & (k_obs >= 3)).mean()) > 0.65:
        return True

    # 3) Clear convergence (>3.5 -> <1.8 BL) or dispersal (<1.8 -> >3.5 BL)
    q = max(3, t_len // 4)
    if not (np.isfinite(mean_d[:q]).any() and np.isfinite(mean_d[-q:]).any()):
        return False
    d_start = float(np.nanmedian(mean_d[:q]))
    d_end = float(np.nanmedian(mean_d[-q:]))
    if math.isfinite(d_start) and math.isfinite(d_end):
        if dur >= 2.8 and d_start > 3.5 and d_end < 1.8:
            return True
        if dur >= 4.5 and d_start < 1.8 and d_end > 3.5:
            return True
    return False


def _pick_bystander_distractors(
    clip10: Resampled10HzClip,
    member_indices: list[int],
    start_step: int,
    end_step: int,
    max_distractors: int = 3,
) -> list[int]:
    """Select active non-member bystander mice near the subgroup for member-pruning training."""
    member_set = set(member_indices)
    c_mem = clip10.center_xy[member_indices, start_step:end_step]
    m_mem = clip10.valid_mask[member_indices, start_step:end_step]
    mem_cnt = np.maximum(m_mem.sum(axis=0, keepdims=True), 1)
    centroid = (c_mem * m_mem[..., None]).sum(axis=0) / mem_cnt.T  # [T, 2]
    mem_valid_t = m_mem.any(axis=0)

    candidates: list[tuple[float, int]] = []
    min_obs = max(3, int(0.25 * (end_step - start_step)))
    for i in range(len(clip10.ids)):
        if i in member_set:
            continue
        obs = clip10.valid_mask[i, start_step:end_step]
        if int(obs.sum()) < min_obs:
            continue
        both = obs & mem_valid_t
        if not both.any():
            continue
        dist = float(np.median(np.linalg.norm(clip10.center_xy[i, start_step:end_step][both] - centroid[both], axis=-1)))
        candidates.append((dist, i))
    candidates.sort(key=lambda x: x[0])
    return [i for _, i in candidates[:max_distractors]]


def build_dataset_samples(
    dataset_root: str | Path,
    *,
    dataset_tag: str,
    max_huddle_windows_per_clip: int = 4,
    max_negatives_target: int = 260,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build positive and verified-negative subgroup samples from a 4-file dataset root."""
    root = Path(dataset_root)
    rng = np.random.default_rng(seed)
    samples: list[dict[str, Any]] = []
    audit: dict[str, Any] = {
        "dataset_root": str(root),
        "dataset_tag": dataset_tag,
        "positive_clips": Counter(),
        "positive_samples": Counter(),
        "negative_samples": Counter(),
        "sessions": set(),
        "torso_px_values": [],
        "skipped_clips": [],
    }

    # 1. Positive clips from the 4 target folders
    for folder, label_name in TARGET_FOLDER_TO_LABEL.items():
        cdir = root / folder
        if not cdir.is_dir():
            continue
        label_id = GROUP_LABEL_TO_ID[label_name]
        for sdir in sorted([p for p in cdir.iterdir() if p.is_dir()]):
            try:
                clip = load_group_clip(sdir, require_annotations=True)
            except Exception as exc:
                audit["skipped_clips"].append((f"{folder}/{sdir.name}", str(exc)))
                continue

            clip10 = resample_tracks_10hz(clip)
            audit["positive_clips"][label_name] += 1
            audit["sessions"].add(clip.session_id)
            audit["torso_px_values"].append(float(clip.torso_px))

            ev = clip.annotations[0]
            gt_mids = [int(m) for m in (ev.get("mouse_ids") or [])]
            id_to_idx = {tid: idx for idx, tid in enumerate(clip10.ids)}
            mem_idx = [id_to_idx[m] for m in gt_mids if m in id_to_idx]

            t_len = len(clip10.timestamps_10hz)
            # Determine windows
            if label_name == "huddle" and t_len > MAX_WINDOW_STEPS:
                win_len = 80  # 8.0s
                n_wins = min(max_huddle_windows_per_clip, max(1, (t_len - win_len) // 60 + 1))
                starts = np.unique(np.round(np.linspace(0, t_len - win_len, n_wins)).astype(int))
                windows = [(int(s), int(s + win_len)) for s in starts]
            else:
                windows = [(0, t_len)]

            for st, en in windows:
                active_mem = [i for i in mem_idx if int(clip10.valid_mask[i, st:en].sum()) >= 2]
                if len(active_mem) < 3:
                    # Fallback for heavy Huddling occlusion: pick top active annotated IDs or fallback clip active IDs
                    ranked = sorted(mem_idx, key=lambda i: int(clip10.valid_mask[i, st:en].sum()), reverse=True)
                    active_mem = [i for i in ranked if int(clip10.valid_mask[i].sum()) >= 2][:max(3, len(ranked))]
                if len(active_mem) < 3:
                    continue

                item = slice_or_resample_subgroup(clip10, active_mem, st, en)
                distractors = _pick_bystander_distractors(clip10, active_mem, st, en, max_distractors=3)
                distractor_payload = (
                    slice_or_resample_subgroup(clip10, distractors, st, en)
                    if distractors else None
                )
                item["label_id"] = label_id
                item["label_name"] = label_name
                item["source_folder"] = folder
                item["is_positive"] = True
                item["distractors"] = distractor_payload
                samples.append(item)
                audit["positive_samples"][label_name] += 1

    # 2. Clean negative samples from non-target folders
    neg_candidates: list[tuple[str, Path]] = []
    for folder in NEGATIVE_SOURCE_FOLDERS:
        cdir = root / folder
        if not cdir.is_dir():
            continue
        for sdir in sorted([p for p in cdir.iterdir() if p.is_dir()]):
            neg_candidates.append((folder, sdir))

    # Shuffle deterministically, keeping Together & Isolation prioritized as hardest negatives
    together_iso = [x for x in neg_candidates if x[0] in ("Together", "Isolation")]
    others = [x for x in neg_candidates if x[0] not in ("Together", "Isolation")]
    rng.shuffle(together_iso)
    rng.shuffle(others)
    ordered_negs = together_iso + others

    neg_count = 0
    for folder, sdir in ordered_negs:
        if neg_count >= max_negatives_target:
            break
        try:
            clip = load_group_clip(sdir, require_annotations=True)
        except Exception:
            continue
        if clip.frame_count < 60:  # >= 2.0s at 30 Hz so duration isn't a trivial shortcut
            continue
        clip10 = resample_tracks_10hz(clip)
        t_len = len(clip10.timestamps_10hz)
        st = 0
        en = min(t_len, 100) if t_len > 120 else t_len
        if en - st < 20:
            continue

        ev = clip.annotations[0]
        id_to_idx = {tid: idx for idx, tid in enumerate(clip10.ids)}
        protagonists = [id_to_idx[int(m)] for m in (ev.get("mouse_ids") or []) if int(m) in id_to_idx]
        active_all = [
            i for i in range(len(clip10.ids))
            if int(clip10.valid_mask[i, st:en].sum()) >= max(5, int(0.4 * (en - st)))
        ]
        if len(active_all) < 3:
            continue

        chosen: list[int] = []
        if folder == "Together" and len(protagonists) == 2:
            # Pick a 3rd mouse far from the pair (> 2.2 BL median distance)
            pair_c = 0.5 * (clip10.center_xy[protagonists[0], st:en] + clip10.center_xy[protagonists[1], st:en])
            pair_m = clip10.valid_mask[protagonists[0], st:en] & clip10.valid_mask[protagonists[1], st:en]
            far_cands = []
            for i in active_all:
                if i in protagonists:
                    continue
                both = pair_m & clip10.valid_mask[i, st:en]
                if not both.any():
                    continue
                d = float(np.median(np.linalg.norm(clip10.center_xy[i, st:en][both] - pair_c[both], axis=-1)))
                if d > 2.2:
                    far_cands.append((d, i))
            if far_cands:
                far_cands.sort(reverse=True)
                chosen = list(protagonists) + [far_cands[0][1]]
        else:
            # Include protagonists + 1..3 other active mice
            chosen = [i for i in protagonists if i in active_all][:2]
            rem = [i for i in active_all if i not in chosen]
            if len(chosen) + len(rem) < 3:
                continue
            target_k = int(rng.choice([3, 3, 4, 5]))
            need = max(0, min(len(rem), target_k - len(chosen)))
            if need > 0:
                chosen.extend(rng.choice(rem, size=need, replace=False).tolist())

        if len(chosen) < 3:
            continue
        if _looks_like_unannotated_positive(clip10, chosen, st, en):
            continue

        item = slice_or_resample_subgroup(clip10, chosen, st, en)
        item["label_id"] = 0
        item["label_name"] = "none"
        item["source_folder"] = folder
        item["is_positive"] = False
        item["distractors"] = None
        samples.append(item)
        audit["negative_samples"][folder] += 1
        audit["sessions"].add(clip.session_id)
        neg_count += 1

    audit["positive_clips"] = dict(audit["positive_clips"])
    audit["positive_samples"] = dict(audit["positive_samples"])
    audit["negative_samples"] = dict(audit["negative_samples"])
    audit["sessions"] = sorted(audit["sessions"])
    t_vals = audit.pop("torso_px_values")
    audit["torso_px_summary"] = (
        {
            "min": round(float(min(t_vals)), 2),
            "median": round(float(np.median(t_vals)), 2),
            "max": round(float(max(t_vals)), 2),
        }
        if t_vals else {}
    )
    return samples, audit


def _connected_components_adj(adj: np.ndarray) -> list[list[int]]:
    """Connected components from boolean adjacency matrix [M, M]."""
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


def _extract_local_subgroups_mat(
    comp: list[int],
    dist_mat: np.ndarray,
    *,
    max_group_size: int = 6,
) -> list[list[int]]:
    """Split oversized connected components (> max_group_size) into tight local 3..5 mouse cliques."""
    if len(comp) <= max_group_size:
        return [comp]
    subgroups: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for anchor in comp:
        others = [m for m in comp if m != anchor]
        others.sort(key=lambda m: float(dist_mat[anchor, m]))
        for k in (3, 4, 5):
            if len(others) + 1 >= k:
                cand = tuple(sorted([anchor] + others[: k - 1]))
                if cand not in seen:
                    seen.add(cand)
                    subgroups.append(list(cand))
    return subgroups


def propose_stage1_subgroups_in_window(
    clip10: Resampled10HzClip,
    start_step: int,
    end_step: int,
) -> list[list[int]]:
    """Stage-1-style physical graph generator for >=3-mouse subgroup proposals in [start_step, end_step)."""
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
    c = clip10.center_xy[idx_arr, start_step:end_step]
    v = clip10.velocity_xy[idx_arr, start_step:end_step]
    m = clip10.valid_mask[idx_arr, start_step:end_step]
    m_cnt = len(active)

    diff = c[:, None, :, :] - c[None, :, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    pm = m[:, None, :] & m[None, :, :]

    q = max(2, t_len // 4)
    d_med = np.full((m_cnt, m_cnt), 1e4, dtype=np.float32)
    d_start = np.full((m_cnt, m_cnt), 1e4, dtype=np.float32)
    d_end = np.full((m_cnt, m_cnt), 1e4, dtype=np.float32)
    v_cos = np.zeros((m_cnt, m_cnt), dtype=np.float32)

    spd = np.linalg.norm(v, axis=-1)
    u_v = np.where(spd[..., None] > 0.2, v / np.maximum(spd[..., None], 1e-6), 0.0)
    moving_frac = ((spd > 0.28) & m).sum(axis=1) / np.maximum(m.sum(axis=1), 1)
    p75_spd = np.array([
        float(np.percentile(spd[i, m[i]], 75)) if m[i].any() else 0.0
        for i in range(m_cnt)
    ])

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
            ov_e = pm[i, j, -q:]
            if int(ov_e.sum()) >= 2:
                val_e = float(np.median(dist[i, j, -q:][ov_e]))
                d_end[i, j] = d_end[j, i] = val_e
            ov_mv = ov & (spd[i] > 0.22) & (spd[j] > 0.22)
            if int(ov_mv.sum()) >= 3:
                cs = (u_v[i, ov_mv] * u_v[j, ov_mv]).sum(axis=-1)
                v_cos[i, j] = v_cos[j, i] = float(np.median(cs))

    raw_groups: list[list[int]] = []
    for thr_m, thr_e in ((2.3, 2.1), (3.2, 2.7)):
        adj = (d_med < thr_m) | (d_end < thr_e)
        np.fill_diagonal(adj, False)
        for comp in _connected_components_adj(adj):
            if len(comp) >= 3:
                raw_groups.extend(_extract_local_subgroups_mat(comp, d_end, max_group_size=6))

    for thr_s in (2.3, 3.0):
        adj = d_start < thr_s
        np.fill_diagonal(adj, False)
        for comp in _connected_components_adj(adj):
            if len(comp) >= 3:
                raw_groups.extend(_extract_local_subgroups_mat(comp, d_start, max_group_size=6))

    is_mover = (moving_frac > 0.30) | (p75_spd > 0.45)
    for cos_thr, dist_thr in ((0.45, 8.5), (0.30, 5.5)):
        adj = (v_cos > cos_thr) & (d_med < dist_thr) & is_mover[:, None] & is_mover[None, :]
        np.fill_diagonal(adj, False)
        for comp in _connected_components_adj(adj):
            if len(comp) >= 3:
                raw_groups.extend(_extract_local_subgroups_mat(comp, d_med, max_group_size=5))

    unique_groups: list[list[int]] = []
    seen_exact: set[tuple[int, ...]] = set()
    for g in raw_groups:
        mapped = tuple(sorted(active[x] for x in g))
        if mapped in seen_exact or len(mapped) < 3:
            continue
        seen_exact.add(mapped)
        unique_groups.append(list(mapped))
    return unique_groups


def _jaccard_set(a: list[int] | set[int], b: list[int] | set[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def compute_clip_physics_metrics(
    clip10: Resampled10HzClip,
    member_indices: list[int],
    start_step: int = 0,
    end_step: int | None = None,
) -> dict[str, float]:
    """Compute Train-calibration physics metrics for a positive clip or subgroup window."""
    if end_step is None:
        end_step = len(clip10.timestamps_10hz)
    t_len = end_step - start_step
    c = clip10.center_xy[member_indices, start_step:end_step]
    v = clip10.velocity_xy[member_indices, start_step:end_step]
    m = clip10.valid_mask[member_indices, start_step:end_step]
    px_to_cm = float(clip10.torso_px * clip10.cm_per_pixel)

    diff = c[:, None, :, :] - c[None, :, :, :]
    dist_cm = np.linalg.norm(diff, axis=-1) * px_to_cm
    tri = np.triu(np.ones((len(member_indices), len(member_indices)), dtype=bool), k=1)[..., None]
    pm = (m[:, None, :] & m[None, :, :]) & tri

    q = max(2, t_len // 4)
    start_vals = dist_cm[:, :, :q][pm[:, :, :q]]
    end_vals = dist_cm[:, :, -q:][pm[:, :, -q:]]
    start_mean_sep_cm = float(np.mean(start_vals)) if len(start_vals) else 0.0
    final_mean_sep_cm = float(np.mean(end_vals)) if len(end_vals) else 0.0
    delta_sep_cm = final_mean_sep_cm - start_mean_sep_cm
    sep_ratio = final_mean_sep_cm / max(start_mean_sep_cm, 1e-3)

    k_obs = m.sum(axis=0)
    vt_c = np.flatnonzero(k_obs >= 1)
    cent = (c * m[..., None]).sum(axis=0) / np.maximum(k_obs[:, None], 1)
    if len(vt_c) >= 2:
        c_seq = cent[vt_c]
        net_centroid_disp_bl = float(np.linalg.norm(c_seq[-1] - c_seq[0]))
        path_len_bl = float(np.linalg.norm(np.diff(c_seq, axis=0), axis=-1).sum())
        path_straightness = (
            min(1.0, net_centroid_disp_bl / max(path_len_bl, 1e-6))
            if path_len_bl > 1e-4 else 0.0
        )
    else:
        net_centroid_disp_bl = 0.0
        path_straightness = 0.0

    spd = np.linalg.norm(v, axis=-1)
    u_v = np.where(spd[..., None] > 0.2, v / np.maximum(spd[..., None], 1e-6), 0.0)
    pol = np.linalg.norm((u_v * m[..., None]).sum(axis=0), axis=-1) / np.maximum(k_obs, 1)
    vt_p = k_obs >= 3
    mean_velocity_alignment = float(pol[vt_p].mean()) if vt_p.any() else 0.0

    mean_speed_t = (spd * m).sum(axis=0) / np.maximum(k_obs, 1)
    mean_speed_bl_s = float(mean_speed_t[vt_c].mean()) if len(vt_c) > 0 else 0.0
    step_sync = (k_obs >= 3) & (pol > 0.5) & (mean_speed_t > 0.3)
    sync_frac = float(step_sync[vt_c].mean()) if len(vt_c) > 0 else 0.0

    k_cnt = len(member_indices)
    disp_vecs = np.zeros((k_cnt, 2), dtype=np.float32)
    disp_norms = np.zeros(k_cnt, dtype=np.float32)
    for idx_i in range(k_cnt):
        v_idx = np.flatnonzero(m[idx_i])
        if len(v_idx) >= 2:
            dv = c[idx_i, v_idx[-1]] - c[idx_i, v_idx[0]]
            disp_vecs[idx_i] = dv
            disp_norms[idx_i] = float(np.linalg.norm(dv))
    active_disp = np.flatnonzero((m.sum(axis=1) >= 2) & (disp_norms > 0.15))
    if len(active_disp) >= 2:
        u_d = disp_vecs[active_disp] / np.maximum(disp_norms[active_disp, None], 1e-6)
        cos_vals = [
            float(np.dot(u_d[a_i], u_d[a_j]))
            for a_i in range(len(active_disp))
            for a_j in range(a_i + 1, len(active_disp))
        ]
        pair_disp_cos = float(np.mean(cos_vals)) if cos_vals else 0.0
    else:
        pair_disp_cos = 0.0

    return {
        "duration_s": float(t_len / TARGET_HZ),
        "start_mean_sep_cm": start_mean_sep_cm,
        "final_mean_sep_cm": final_mean_sep_cm,
        "delta_sep_cm": delta_sep_cm,
        "sep_ratio": sep_ratio,
        "net_centroid_disp_bl": net_centroid_disp_bl,
        "mean_velocity_alignment": mean_velocity_alignment,
        "path_straightness": path_straightness,
        "pair_disp_cos": pair_disp_cos,
        "sync_frac": sync_frac,
        "mean_speed_bl_s": mean_speed_bl_s,
    }


def compute_train_physics_stats(dataset_root: str | Path) -> dict[str, Any]:
    """Compute per-class physics quantile statistics strictly from positive Train clips."""
    root = Path(dataset_root)
    metric_names = (
        "duration_s",
        "start_mean_sep_cm",
        "final_mean_sep_cm",
        "delta_sep_cm",
        "sep_ratio",
        "net_centroid_disp_bl",
        "mean_velocity_alignment",
        "path_straightness",
        "pair_disp_cos",
        "sync_frac",
        "mean_speed_bl_s",
    )
    pct_levels = (5, 10, 25, 50, 75, 90, 95)
    pct_keys = tuple(f"p{p:02d}" for p in pct_levels)

    per_class: dict[str, Any] = {}
    total_clips = 0
    for folder, label_name in TARGET_FOLDER_TO_LABEL.items():
        cdir = root / folder
        if not cdir.is_dir():
            continue
        rows: list[dict[str, float]] = []
        for sdir in sorted([p for p in cdir.iterdir() if p.is_dir()]):
            clip = load_group_clip(sdir, require_annotations=True)
            clip10 = resample_tracks_10hz(clip)
            ev = clip.annotations[0]
            gt_mids = [int(m) for m in (ev.get("mouse_ids") or [])]
            id_to_idx = {tid: idx for idx, tid in enumerate(clip10.ids)}
            mem_idx = [id_to_idx[m] for m in gt_mids if m in id_to_idx]
            active_mem = [i for i in mem_idx if int(clip10.valid_mask[i].sum()) >= 2]
            if len(active_mem) < 3:
                ranked = sorted(mem_idx, key=lambda i: int(clip10.valid_mask[i].sum()), reverse=True)
                active_mem = [i for i in ranked if int(clip10.valid_mask[i].sum()) >= 2][:max(3, len(ranked))]
            if len(active_mem) < 3:
                continue
            rows.append(compute_clip_physics_metrics(clip10, active_mem))

        total_clips += len(rows)
        cls_entry: dict[str, Any] = {"count": len(rows)}
        for m_name in metric_names:
            vals = np.array([r[m_name] for r in rows], dtype=np.float64)
            qs = np.percentile(vals, pct_levels) if len(vals) else np.zeros(len(pct_levels))
            cls_entry[m_name] = {k: round(float(v), 4) for k, v in zip(pct_keys, qs)}
        per_class[label_name] = cls_entry

    return {
        "dataset_root": str(root),
        "total_positive_clips": total_clips,
        "quantiles": list(pct_keys),
        "metric_names": list(metric_names),
        "per_class": per_class,
    }


def mine_train_hard_negatives(
    dataset_root: str | Path,
    *,
    seed: int = 42,
    max_stage1_nontarget: int = 180,
    max_dispersal_subwindows: int = 40,
    max_corrupted_subsets: int = 40,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mine deterministic Train-only hard negatives (Stage-1 non-target, non-dispersing Dispersal subwindows, low-overlap bystander subsets)."""
    root = Path(dataset_root)
    rng = np.random.default_rng(seed)
    hard_samples: list[dict[str, Any]] = []
    breakdown: Counter[str] = Counter()
    by_folder: Counter[str] = Counter()
    sessions: set[str] = set()

    def _make_neg_sample(
        clip10: Resampled10HzClip,
        indices: list[int],
        st: int,
        en: int,
        *,
        source_folder: str,
        hard_neg_type: str,
        gt_mem_set: set[int] | None = None,
    ) -> dict[str, Any]:
        item = slice_or_resample_subgroup(clip10, indices, st, en)
        if gt_mem_set is None:
            item["gt_member_mask"] = np.zeros(len(indices), dtype=np.float32)
        else:
            item["gt_member_mask"] = np.asarray(
                [1.0 if idx in gt_mem_set else 0.0 for idx in indices], dtype=np.float32
            )
        item["label_id"] = 0
        item["label_name"] = "none"
        item["source_folder"] = source_folder
        item["is_positive"] = False
        item["is_hard_negative"] = True
        item["sample_weight"] = 1.0
        item["hard_neg_type"] = hard_neg_type
        item["distractors"] = None
        return item

    # 1. Stage-1-style sliding/compact subgroup proposals (>=3 mice) from non-target Train clips
    folder_quotas = {
        "Isolation": 30,
        "Together": 25,
        "Moving": 20,
        "Chasing": 20,
        "Grooming": 20,
        "Rearing": 20,
        "Static": 15,
        "Attack": 10,
        "Approach": 10,
        "Snout-head_contact": 5,
        "Snout-rear_contact": 5,
    }
    stage1_count = 0
    seen_s1_keys: set[tuple[str, int, int, tuple[int, ...]]] = set()
    spillover_pool: list[dict[str, Any]] = []

    for folder in NEGATIVE_SOURCE_FOLDERS:
        cdir = root / folder
        if not cdir.is_dir():
            continue
        clip_dirs = sorted([p for p in cdir.iterdir() if p.is_dir()])
        perm_idx = rng.permutation(len(clip_dirs))
        quota = folder_quotas.get(folder, 15)
        folder_taken = 0

        for idx_c in perm_idx:
            if stage1_count >= max_stage1_nontarget and len(spillover_pool) >= 40:
                break
            sdir = clip_dirs[int(idx_c)]
            try:
                clip = load_group_clip(sdir, require_annotations=True)
            except Exception:
                continue
            if clip.frame_count < 60:
                continue
            clip10 = resample_tracks_10hz(clip)
            t_len = len(clip10.timestamps_10hz)
            if t_len < 25:
                continue

            wins: list[tuple[int, int]] = []
            if t_len <= 75:
                wins.append((0, t_len))
            else:
                for win_sz in (50, 70):
                    if t_len >= win_sz:
                        max_st = t_len - win_sz
                        cand_starts = sorted({0, max_st // 2, max_st})
                        for st in cand_starts:
                            wins.append((int(st), int(st + win_sz)))
            rng.shuffle(wins)

            clip_taken = 0
            for st, en in wins:
                if en - st < 20:
                    continue
                props = propose_stage1_subgroups_in_window(clip10, st, en)
                if not props:
                    continue
                rng.shuffle(props)
                for g in props:
                    if len(g) < 3 or _looks_like_unannotated_positive(clip10, g, st, en):
                        continue
                    key = (clip10.clip_id, st, en, tuple(g))
                    if key in seen_s1_keys:
                        continue
                    seen_s1_keys.add(key)
                    sample = _make_neg_sample(
                        clip10, g, st, en,
                        source_folder=folder,
                        hard_neg_type="stage1_nontarget",
                    )
                    if folder_taken < quota and stage1_count < max_stage1_nontarget:
                        hard_samples.append(sample)
                        breakdown["stage1_nontarget"] += 1
                        by_folder[f"stage1:{folder}"] += 1
                        sessions.add(clip10.session_id)
                        folder_taken += 1
                        stage1_count += 1
                    elif len(spillover_pool) < 60:
                        spillover_pool.append(sample)
                    clip_taken += 1
                    break
                if clip_taken >= 2:
                    break

    if stage1_count < max_stage1_nontarget and spillover_pool:
        rng.shuffle(spillover_pool)
        for sample in spillover_pool[: max_stage1_nontarget - stage1_count]:
            hard_samples.append(sample)
            breakdown["stage1_nontarget"] += 1
            by_folder[f"stage1:{sample['source_folder']}"] += 1
            sessions.add(sample["session_id"])

    # 2a. Contained 4.0-5.5s sub-windows inside longer Dispersal (>=10s) clips ONLY if non-dispersing
    #     (delta_sep_cm <= 2.0 and final_mean_sep_cm <= 15.0)
    disp_dir = root / "Dispersal"
    disp_sub_count = 0
    if disp_dir.is_dir() and max_dispersal_subwindows > 0:
        disp_clips = sorted([p for p in disp_dir.iterdir() if p.is_dir()])
        perm_d = rng.permutation(len(disp_clips))
        for idx_d in perm_d:
            if disp_sub_count >= max_dispersal_subwindows:
                break
            sdir = disp_clips[int(idx_d)]
            try:
                clip = load_group_clip(sdir, require_annotations=True)
            except Exception:
                continue
            clip10 = resample_tracks_10hz(clip)
            t_len = len(clip10.timestamps_10hz)
            if t_len < 100:  # strictly >= 10.0s
                continue

            ev = clip.annotations[0]
            gt_mids = [int(m) for m in (ev.get("mouse_ids") or [])]
            id_to_idx = {tid: idx for idx, tid in enumerate(clip10.ids)}
            mem_idx = sorted([id_to_idx[m] for m in gt_mids if m in id_to_idx])
            gt_set = set(mem_idx)
            if len(mem_idx) < 3:
                continue

            # Candidate 4.0-5.5s windows (45 and 50 steps) across the clip
            win_candidates: list[tuple[int, int]] = []
            for win_sz in (45, 50):
                for st in range(0, t_len - win_sz + 1, 15):
                    win_candidates.append((st, st + win_sz))
            rng.shuffle(win_candidates)

            taken_clip = 0
            last_st = -100
            for st, en in win_candidates:
                if disp_sub_count >= max_dispersal_subwindows or taken_clip >= 2:
                    break
                if abs(st - last_st) < 20:
                    continue
                active_mem = sorted([i for i in mem_idx if int(clip10.valid_mask[i, st:en].sum()) >= 15])
                if len(active_mem) < 3:
                    continue
                w_metrics = compute_clip_physics_metrics(clip10, active_mem, st, en)
                if w_metrics["delta_sep_cm"] <= 2.0 and w_metrics["final_mean_sep_cm"] <= 15.0:
                    hard_samples.append(
                        _make_neg_sample(
                            clip10, active_mem, st, en,
                            source_folder="Dispersal",
                            hard_neg_type="dispersal_subwindow",
                            gt_mem_set=gt_set,
                        )
                    )
                    breakdown["dispersal_subwindow"] += 1
                    by_folder["dispersal_subwindow:Dispersal"] += 1
                    sessions.add(clip10.session_id)
                    disp_sub_count += 1
                    taken_clip += 1
                    last_st = st

    # 2b. Low-overlap bystander subsets: k_keep == 1 GT mouse + 2-3 nearby non-GT mice (0.15 <= Jaccard < 0.30)
    corrupt_count = 0
    per_folder_cap = max(1, max_corrupted_subsets // 2)
    for folder in ("Dispersal", "Huddling"):
        cdir = root / folder
        if not cdir.is_dir() or max_corrupted_subsets <= 0:
            continue
        folder_cnt = 0
        sdirs = sorted([p for p in cdir.iterdir() if p.is_dir()])
        perm_s = rng.permutation(len(sdirs))
        for idx_s in perm_s:
            if corrupt_count >= max_corrupted_subsets or folder_cnt >= per_folder_cap:
                break
            sdir = sdirs[int(idx_s)]
            try:
                clip = load_group_clip(sdir, require_annotations=True)
            except Exception:
                continue
            clip10 = resample_tracks_10hz(clip)
            t_len = len(clip10.timestamps_10hz)
            st = 0
            en = min(t_len, 80) if folder == "Huddling" and t_len > MAX_WINDOW_STEPS else min(t_len, MAX_WINDOW_STEPS)
            if en - st < 20:
                continue

            ev = clip.annotations[0]
            gt_mids = [int(m) for m in (ev.get("mouse_ids") or [])]
            id_to_idx = {tid: idx for idx, tid in enumerate(clip10.ids)}
            mem_idx = sorted([id_to_idx[m] for m in gt_mids if m in id_to_idx])
            gt_set = set(mem_idx)
            if len(mem_idx) < 3:
                continue

            min_obs = max(5, int(0.30 * (en - st)))
            active_gt = [i for i in mem_idx if int(clip10.valid_mask[i, st:en].sum()) >= min_obs]
            if len(active_gt) < 1:
                continue

            # Nearby active non-GT mice
            c_gt = clip10.center_xy[active_gt, st:en]
            m_gt = clip10.valid_mask[active_gt, st:en]
            gt_cent = (c_gt * m_gt[..., None]).sum(axis=0) / np.maximum(m_gt.sum(axis=0)[:, None], 1)
            gt_vt = m_gt.any(axis=0)

            non_gt_dists: list[tuple[float, int]] = []
            for i in range(len(clip10.ids)):
                if i in gt_set:
                    continue
                obs = clip10.valid_mask[i, st:en]
                both = obs & gt_vt
                if int(obs.sum()) < min_obs or not both.any():
                    continue
                d = float(np.median(np.linalg.norm(clip10.center_xy[i, st:en][both] - gt_cent[both], axis=-1)))
                non_gt_dists.append((d, i))
            non_gt_dists.sort(key=lambda x: x[0])
            nearby_non_gt = [i for _, i in non_gt_dists]
            if len(nearby_non_gt) < 2:
                continue

            candidates: list[list[int]] = []
            # Stage-1 proposals with strictly 1 GT mouse + 2-3 non-GT mice and 0.15 <= Jac < 0.30
            for g in propose_stage1_subgroups_in_window(clip10, st, en):
                overlap = len(set(g) & gt_set)
                non_gt_cnt = len(g) - overlap
                jac = _jaccard_set(g, mem_idx)
                if overlap == 1 and non_gt_cnt in (2, 3) and 0.15 <= jac < 0.30:
                    candidates.append(sorted(g))

            # Construct k_keep == 1 GT + 2-3 nearby non-GT subsets (0.15 <= Jac < 0.30)
            for gt_pick in active_gt:
                for k_add in (2, 3):
                    if len(nearby_non_gt) < k_add:
                        continue
                    sub = sorted([gt_pick] + nearby_non_gt[:k_add])
                    jac = _jaccard_set(sub, mem_idx)
                    if 0.15 <= jac < 0.30:
                        candidates.append(sub)

            seen_sub: set[tuple[int, ...]] = set()
            taken_clip = 0
            for sub in candidates:
                if corrupt_count >= max_corrupted_subsets or folder_cnt >= per_folder_cap or taken_clip >= 2:
                    break
                key = tuple(sub)
                if key in seen_sub:
                    continue
                seen_sub.add(key)
                hard_samples.append(
                    _make_neg_sample(
                        clip10, sub, st, en,
                        source_folder=folder,
                        hard_neg_type="corrupted_members",
                        gt_mem_set=gt_set,
                    )
                )
                breakdown["corrupted_members"] += 1
                by_folder[f"corrupted:{folder}"] += 1
                sessions.add(clip10.session_id)
                corrupt_count += 1
                folder_cnt += 1
                taken_clip += 1

    hard_audit = {
        "total_hard_negatives": len(hard_samples),
        "breakdown": dict(breakdown),
        "by_folder": dict(by_folder),
        "sessions": sorted(sessions),
    }
    return hard_samples, hard_audit


def _has_valid_endpoint_pairs(
    clip10: Resampled10HzClip,
    indices: list[int],
    start_step: int,
    end_step: int,
) -> bool:
    """Verify at least 2 pair frames exist in both the start quarter and end quarter."""
    if len(indices) < 3 or (end_step - start_step) < 15:
        return False
    m = clip10.valid_mask[indices, start_step:end_step]
    t_len = m.shape[1]
    tri = np.triu(np.ones((len(indices), len(indices)), dtype=bool), k=1)[..., None]
    pm = (m[:, None, :] & m[None, :, :]) & tri
    q = max(2, t_len // 4)
    start_frames = int(pm[:, :, :q].any(axis=(0, 1)).sum())
    end_frames = int(pm[:, :, -q:].any(axis=(0, 1)).sum())
    return start_frames >= 2 and end_frames >= 2


def _looks_like_unannotated_positive_v3(
    clip10: Resampled10HzClip,
    indices: list[int],
    start_step: int,
    end_step: int,
) -> bool:
    """Strict v3 negative quarantine: reject missing endpoints and all 4 unannotated positive archetypes."""
    if len(indices) < 3:
        return True
    t_len = end_step - start_step
    if t_len < 15:
        return True
    if not _has_valid_endpoint_pairs(clip10, indices, start_step, end_step):
        return True

    dur = float(t_len / TARGET_HZ)
    c = clip10.center_xy[indices, start_step:end_step]
    v = clip10.velocity_xy[indices, start_step:end_step]
    m = clip10.valid_mask[indices, start_step:end_step]

    diff = c[:, None, :, :] - c[None, :, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    tri = np.triu(np.ones((len(indices), len(indices)), dtype=bool), k=1)[..., None]
    pm = (m[:, None, :] & m[None, :, :]) & tri
    pair_cnt_t = pm.sum(axis=(0, 1))
    has_pair = pair_cnt_t > 0
    if int(has_pair.sum()) < 8:
        return True

    mean_d_t = np.where(has_pair, (dist * pm).sum(axis=(0, 1)) / np.maximum(pair_cnt_t, 1), np.nan)
    mean_d = float(np.nanmean(mean_d_t[has_pair]))
    q = max(2, t_len // 4)
    start_vals = dist[:, :, :q][pm[:, :, :q]]
    end_vals = dist[:, :, -q:][pm[:, :, -q:]]
    if len(start_vals) == 0 or len(end_vals) == 0:
        return True
    d_start = float(np.mean(start_vals))
    d_end = float(np.mean(end_vals))
    delta_d = d_end - d_start

    k_obs = m.sum(axis=0)
    vt_c = np.flatnonzero(k_obs >= 1)
    cent = (c * m[..., None]).sum(axis=0) / np.maximum(k_obs[:, None], 1)
    net_c_disp = float(np.linalg.norm(cent[vt_c[-1]] - cent[vt_c[0]])) if len(vt_c) >= 2 else 0.0

    # 1) Unannotated Social clustering
    if dur >= 2.5 and d_start >= 2.3 and d_end <= 2.6 and delta_d <= -0.8:
        return True
    # 2) Unannotated Huddling
    if dur >= 4.0 and mean_d <= 2.5 and net_c_disp <= 2.2:
        return True
    # 3) Unannotated Group locomotion
    spd = np.linalg.norm(v, axis=-1)
    u_v = np.where(spd[..., None] > 0.2, v / np.maximum(spd[..., None], 1e-6), 0.0)
    pol_t = np.linalg.norm((u_v * m[..., None]).sum(axis=0), axis=-1) / np.maximum(k_obs, 1)
    vt_p = k_obs >= 3
    mean_pol = float(pol_t[vt_p].mean()) if vt_p.any() else 0.0
    disp_vecs: list[np.ndarray] = []
    for idx_i in range(len(indices)):
        vi = np.flatnonzero(m[idx_i])
        if len(vi) >= 2:
            dv = c[idx_i, vi[-1]] - c[idx_i, vi[0]]
            if float(np.linalg.norm(dv)) > 0.15:
                disp_vecs.append(dv / float(np.linalg.norm(dv)))
    cos_vals = [float(np.dot(disp_vecs[i], disp_vecs[j])) for i in range(len(disp_vecs)) for j in range(i + 1, len(disp_vecs))]
    pair_disp_cos = float(np.mean(cos_vals)) if cos_vals else 0.0
    if dur >= 2.5 and mean_pol >= 0.46 and pair_disp_cos >= 0.42 and net_c_disp >= 2.4 and delta_d <= 1.2:
        return True
    # 4) Unannotated Dispersal
    if dur >= 4.0 and d_end >= 2.6 and delta_d >= 1.0 and (d_end / max(d_start, 0.2)) >= 1.15:
        return True
    return False


def _build_positive_source_index(dataset_root: Path) -> list[dict[str, Any]]:
    """Index annotated target group clips by source video, frame span, and mouse_ids."""
    index: list[dict[str, Any]] = []
    for folder in TARGET_FOLDER_TO_LABEL:
        cdir = dataset_root / folder
        if not cdir.is_dir():
            continue
        for sdir in sorted([p for p in cdir.iterdir() if p.is_dir()]):
            meta_p = sdir / "metadata.json"
            anno_p = sdir / "annotation.json"
            if not meta_p.is_file() or not anno_p.is_file():
                continue
            try:
                meta = _read_json(meta_p)
                ann_list = _extract_events(_read_json(anno_p))
            except Exception:
                continue
            span = _extract_source_span(meta)
            if span is None or not ann_list:
                continue
            ann = ann_list[0]
            mids = {int(m) for m in (ann.get("mouse_ids") or [])}
            if len(mids) < 3:
                continue
            mp = ann.get("merge_provenance") if isinstance(ann.get("merge_provenance"), dict) else {}
            index.append({
                "behavior": folder,
                "clip_dir": sdir.name,
                "original_clip_id": str(mp.get("original_clip_id") or ""),
                "video_filename": span[0],
                "src_start": span[1],
                "src_end": span[2],
                "mouse_ids": mids,
            })
    return index


def _overlaps_annotated_positive(
    clip: GroupClipRaw,
    clip10: Resampled10HzClip,
    indices: Sequence[int],
    st: int,
    en: int,
    pos_index: Sequence[dict[str, Any]],
) -> bool:
    """Return True if candidate subgroup window overlaps an annotated positive in another folder."""
    if not pos_index or not clip.source_video:
        return False
    cand_mids = {int(clip10.ids[i]) for i in indices}
    if not cand_mids:
        return False
    t_len = len(clip10.raw_frame_bounds)
    if t_len == 0 or st >= t_len or en <= st:
        return False
    end_idx = min(en - 1, t_len - 1)
    abs_start = int(clip.source_start_frame) + int(clip10.raw_frame_bounds[st, 0])
    abs_end = int(clip.source_start_frame) + int(clip10.raw_frame_bounds[end_idx, 1]) - 1
    for entry in pos_index:
        if entry["video_filename"] != clip.source_video:
            continue
        ov = min(abs_end, int(entry["src_end"])) - max(abs_start, int(entry["src_start"])) + 1
        if ov < 10:
            continue
        inter = len(cand_mids & entry["mouse_ids"])
        union = len(cand_mids | entry["mouse_ids"])
        jac = inter / max(1, union)
        if inter >= 2 or jac >= 0.30:
            return True
    return False


def build_dataset_samples_v3(
    dataset_root: str | Path,
    *,
    dataset_tag: str,
    max_huddle_windows_per_clip: int = 4,
    max_negatives_target: int = 160,
    seed: int = 42,
    apply_v3_neg_filter: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build v3 positive + strictly clean negative samples (zero unannotated positive / missing-endpoint leaks)."""
    root = Path(dataset_root)
    rng = np.random.default_rng(seed)
    samples: list[dict[str, Any]] = []
    pos_index = _build_positive_source_index(root) if apply_v3_neg_filter else []
    audit: dict[str, Any] = {
        "dataset_root": str(root),
        "dataset_tag": dataset_tag,
        "positive_clips": Counter(),
        "positive_samples": Counter(),
        "negative_samples": Counter(),
        "rejected_same_source_pos": 0,
        "sessions": set(),
        "torso_px_values": [],
        "skipped_clips": [],
    }

    for folder, legacy_name in TARGET_FOLDER_TO_LABEL.items():
        label_id = GROUP_LABEL_TO_ID[legacy_name]
        ds_name = LABEL_ID_TO_DATASET_NAME[label_id]
        cdir = root / folder
        if not cdir.is_dir():
            continue
        for sdir in sorted([p for p in cdir.iterdir() if p.is_dir()]):
            try:
                clip = load_group_clip(sdir, require_annotations=True)
            except Exception as exc:
                audit["skipped_clips"].append((f"{folder}/{sdir.name}", str(exc)))
                continue

            clip10 = resample_tracks_10hz(clip)
            audit["positive_clips"][ds_name] += 1
            audit["sessions"].add(clip.session_id)
            audit["torso_px_values"].append(float(clip.torso_px))

            ev = clip.annotations[0]
            gt_mids = [int(m) for m in (ev.get("mouse_ids") or [])]
            id_to_idx = {tid: idx for idx, tid in enumerate(clip10.ids)}
            mem_idx = [id_to_idx[m] for m in gt_mids if m in id_to_idx]

            t_len = len(clip10.timestamps_10hz)
            if ds_name == "Huddling" and t_len > MAX_WINDOW_STEPS:
                win_len = 80
                n_wins = min(max_huddle_windows_per_clip, max(1, (t_len - win_len) // 60 + 1))
                starts = np.unique(np.round(np.linspace(0, t_len - win_len, n_wins)).astype(int))
                windows = [(int(s), int(s + win_len)) for s in starts]
            else:
                windows = [(0, t_len)]

            for st, en in windows:
                active_mem = [i for i in mem_idx if int(clip10.valid_mask[i, st:en].sum()) >= 2]
                if len(active_mem) < 3:
                    ranked = sorted(mem_idx, key=lambda i: int(clip10.valid_mask[i, st:en].sum()), reverse=True)
                    active_mem = [i for i in ranked if int(clip10.valid_mask[i].sum()) >= 2][:max(3, len(ranked))]
                if len(active_mem) < 3:
                    continue

                item = slice_or_resample_subgroup(clip10, active_mem, st, en)
                distractors = _pick_bystander_distractors(clip10, active_mem, st, en, max_distractors=3)
                distractor_payload = (
                    slice_or_resample_subgroup(clip10, distractors, st, en)
                    if distractors else None
                )
                item["label_id"] = label_id
                item["label_name"] = ds_name
                item["source_folder"] = folder
                item["is_positive"] = True
                item["is_hard_negative"] = False
                item["hard_neg_type"] = "positive"
                item["sample_weight"] = 1.0
                item["distractors"] = distractor_payload
                samples.append(item)
                audit["positive_samples"][ds_name] += 1

    neg_candidates: list[tuple[str, Path]] = []
    for folder in NEGATIVE_SOURCE_FOLDERS:
        cdir = root / folder
        if not cdir.is_dir():
            continue
        for sdir in sorted([p for p in cdir.iterdir() if p.is_dir()]):
            neg_candidates.append((folder, sdir))

    together_iso = [x for x in neg_candidates if x[0] in ("Together", "Isolation")]
    others = [x for x in neg_candidates if x[0] not in ("Together", "Isolation")]
    rng.shuffle(together_iso)
    rng.shuffle(others)
    ordered_negs = together_iso + others

    neg_count = 0
    for folder, sdir in ordered_negs:
        if neg_count >= max_negatives_target:
            break
        try:
            clip = load_group_clip(sdir, require_annotations=True)
        except Exception:
            continue
        if clip.frame_count < 60:
            continue
        clip10 = resample_tracks_10hz(clip)
        t_len = len(clip10.timestamps_10hz)
        st = 0
        en = min(t_len, 100) if t_len > 120 else t_len
        if en - st < 20:
            continue

        ev = clip.annotations[0]
        id_to_idx = {tid: idx for idx, tid in enumerate(clip10.ids)}
        protagonists = [id_to_idx[int(m)] for m in (ev.get("mouse_ids") or []) if int(m) in id_to_idx]
        active_all = [
            i for i in range(len(clip10.ids))
            if int(clip10.valid_mask[i, st:en].sum()) >= max(5, int(0.4 * (en - st)))
        ]
        if len(active_all) < 3:
            continue

        chosen: list[int] = []
        if folder == "Together" and len(protagonists) == 2:
            pair_c = 0.5 * (clip10.center_xy[protagonists[0], st:en] + clip10.center_xy[protagonists[1], st:en])
            pair_m = clip10.valid_mask[protagonists[0], st:en] & clip10.valid_mask[protagonists[1], st:en]
            far_cands = []
            for i in active_all:
                if i in protagonists:
                    continue
                both = pair_m & clip10.valid_mask[i, st:en]
                if not both.any():
                    continue
                d = float(np.median(np.linalg.norm(clip10.center_xy[i, st:en][both] - pair_c[both], axis=-1)))
                if d > 2.2:
                    far_cands.append((d, i))
            if far_cands:
                far_cands.sort(reverse=True)
                chosen = list(protagonists) + [far_cands[0][1]]
        else:
            chosen = [i for i in protagonists if i in active_all][:2]
            rem = [i for i in active_all if i not in chosen]
            if len(chosen) + len(rem) < 3:
                continue
            target_k = int(rng.choice([3, 3, 4, 5]))
            need = max(0, min(len(rem), target_k - len(chosen)))
            if need > 0:
                chosen.extend(rng.choice(rem, size=need, replace=False).tolist())

        if len(chosen) < 3:
            continue
        if pos_index and _overlaps_annotated_positive(clip, clip10, chosen, st, en, pos_index):
            audit["rejected_same_source_pos"] += 1
            continue
        if apply_v3_neg_filter and _looks_like_unannotated_positive_v3(clip10, chosen, st, en):
            continue
        if not apply_v3_neg_filter and _looks_like_unannotated_positive(clip10, chosen, st, en):
            continue

        item = slice_or_resample_subgroup(clip10, chosen, st, en)
        item["label_id"] = 0
        item["label_name"] = "none"
        item["source_folder"] = folder
        item["is_positive"] = False
        item["is_hard_negative"] = False
        item["hard_neg_type"] = "clean_random"
        item["sample_weight"] = 1.0
        item["distractors"] = None
        samples.append(item)
        audit["negative_samples"][folder] += 1
        audit["sessions"].add(clip.session_id)
        neg_count += 1

    audit["positive_clips"] = dict(audit["positive_clips"])
    audit["positive_samples"] = dict(audit["positive_samples"])
    audit["negative_samples"] = dict(audit["negative_samples"])
    audit["sessions"] = sorted(audit["sessions"])
    t_vals = audit.pop("torso_px_values")
    audit["torso_px_summary"] = (
        {"min": round(float(min(t_vals)), 2), "median": round(float(np.median(t_vals)), 2), "max": round(float(max(t_vals)), 2)}
        if t_vals else {}
    )
    return samples, audit


def mine_train_hard_negatives_v3(
    dataset_root: str | Path,
    *,
    seed: int = 42,
    max_stage1_nontarget: int = 180,
    max_corrupted_subsets: int = 40,
    max_short_sync_negs: int = 0,
    max_short_dispersing_negs: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mine clean Train-only hard negatives with strict endpoint & unannotated-positive filtering."""
    root = Path(dataset_root)
    rng = np.random.default_rng(seed)
    pos_index = _build_positive_source_index(root)
    hard_samples: list[dict[str, Any]] = []
    breakdown: Counter[str] = Counter()
    by_folder: Counter[str] = Counter()
    sessions: set[str] = set()
    rejected_missing_endpoints = 0
    rejected_unannotated_pos = 0
    rejected_same_source_pos = 0

    def _make_neg(
        clip10: Resampled10HzClip,
        indices: list[int],
        st: int,
        en: int,
        *,
        source_folder: str,
        hard_neg_type: str,
        gt_mem_set: set[int] | None = None,
    ) -> dict[str, Any]:
        item = slice_or_resample_subgroup(clip10, indices, st, en)
        if gt_mem_set is None:
            item["gt_member_mask"] = np.zeros(len(indices), dtype=np.float32)
        else:
            item["gt_member_mask"] = np.asarray(
                [1.0 if idx in gt_mem_set else 0.0 for idx in indices], dtype=np.float32
            )
        item["label_id"] = 0
        item["label_name"] = "none"
        item["source_folder"] = source_folder
        item["is_positive"] = False
        item["is_hard_negative"] = True
        item["hard_neg_type"] = hard_neg_type
        item["sample_weight"] = 1.0
        item["distractors"] = None
        return item

    folder_quotas = {
        "Together": 25,
        "Isolation": 30,
        "Moving": 25,
        "Static": 15,
        "Rearing": 20,
        "Grooming": 20,
        "Attack": 10,
        "Chasing": 15,
        "Approach": 10,
        "Snout-head_contact": 5,
        "Snout-rear_contact": 5,
    }
    stage1_count = 0
    seen_s1_keys: set[tuple[str, int, int, tuple[int, ...]]] = set()
    spillover_pool: list[dict[str, Any]] = []

    for folder in NEGATIVE_SOURCE_FOLDERS:
        cdir = root / folder
        if not cdir.is_dir():
            continue
        clip_dirs = sorted([p for p in cdir.iterdir() if p.is_dir()])
        perm_idx = rng.permutation(len(clip_dirs))
        quota = folder_quotas.get(folder, 15)
        folder_taken = 0

        for idx_c in perm_idx:
            if stage1_count >= max_stage1_nontarget and len(spillover_pool) >= 40:
                break
            sdir = clip_dirs[int(idx_c)]
            try:
                clip = load_group_clip(sdir, require_annotations=True)
            except Exception:
                continue
            if clip.frame_count < 60:
                continue
            clip10 = resample_tracks_10hz(clip)
            t_len = len(clip10.timestamps_10hz)
            if t_len < 25:
                continue

            wins: list[tuple[int, int]] = []
            if t_len <= 75:
                wins.append((0, t_len))
            else:
                for win_sz in (50, 70):
                    if t_len >= win_sz:
                        max_st = t_len - win_sz
                        for st in sorted({0, max_st // 2, max_st}):
                            wins.append((int(st), int(st + win_sz)))
            rng.shuffle(wins)

            clip_taken = 0
            for st, en in wins:
                if en - st < 20:
                    continue
                props = propose_stage1_subgroups_in_window(clip10, st, en)
                if not props:
                    continue
                rng.shuffle(props)
                for g in props:
                    if len(g) < 3:
                        continue
                    if not _has_valid_endpoint_pairs(clip10, g, st, en):
                        rejected_missing_endpoints += 1
                        continue
                    if _overlaps_annotated_positive(clip, clip10, g, st, en, pos_index):
                        rejected_same_source_pos += 1
                        continue
                    if _looks_like_unannotated_positive_v3(clip10, g, st, en):
                        rejected_unannotated_pos += 1
                        continue
                    key = (clip10.clip_id, st, en, tuple(g))
                    if key in seen_s1_keys:
                        continue
                    seen_s1_keys.add(key)
                    sample = _make_neg(clip10, g, st, en, source_folder=folder, hard_neg_type="stage1_nontarget")
                    if folder_taken < quota and stage1_count < max_stage1_nontarget:
                        hard_samples.append(sample)
                        breakdown["stage1_nontarget"] += 1
                        by_folder[f"stage1:{folder}"] += 1
                        sessions.add(clip10.session_id)
                        folder_taken += 1
                        stage1_count += 1
                    elif len(spillover_pool) < 60:
                        spillover_pool.append(sample)
                    clip_taken += 1
                    break
                if clip_taken >= 2:
                    break

    if stage1_count < max_stage1_nontarget and spillover_pool:
        rng.shuffle(spillover_pool)
        for sample in spillover_pool[: max_stage1_nontarget - stage1_count]:
            hard_samples.append(sample)
            breakdown["stage1_nontarget"] += 1
            by_folder[f"stage1:{sample['source_folder']}"] += 1
            sessions.add(sample["session_id"])

    # Corrupted member subsets: k_keep == 1 GT + 2-3 nearby non-GT (0.15 <= Jac < 0.30)
    corrupt_count = 0
    for folder, per_folder_cap in (("Dispersal", 20), ("Huddling", 20)):
        cdir = root / folder
        if not cdir.is_dir():
            continue
        folder_cnt = 0
        sdirs = sorted([p for p in cdir.iterdir() if p.is_dir()])
        perm_s = rng.permutation(len(sdirs))
        for idx_s in perm_s:
            if corrupt_count >= max_corrupted_subsets or folder_cnt >= per_folder_cap:
                break
            sdir = sdirs[int(idx_s)]
            try:
                clip = load_group_clip(sdir, require_annotations=True)
            except Exception:
                continue
            clip10 = resample_tracks_10hz(clip)
            t_len = len(clip10.timestamps_10hz)
            st = 0
            en = min(t_len, 80) if folder == "Huddling" and t_len > MAX_WINDOW_STEPS else min(t_len, MAX_WINDOW_STEPS)
            if en - st < 20:
                continue

            ev = clip.annotations[0]
            gt_mids = [int(m) for m in (ev.get("mouse_ids") or [])]
            id_to_idx = {tid: idx for idx, tid in enumerate(clip10.ids)}
            mem_idx = sorted([id_to_idx[m] for m in gt_mids if m in id_to_idx])
            gt_set = set(mem_idx)
            if len(mem_idx) < 3:
                continue

            min_obs = max(5, int(0.30 * (en - st)))
            active_gt = [i for i in mem_idx if int(clip10.valid_mask[i, st:en].sum()) >= min_obs]
            if not active_gt:
                continue

            c_gt = clip10.center_xy[active_gt, st:en]
            m_gt = clip10.valid_mask[active_gt, st:en]
            gt_cent = (c_gt * m_gt[..., None]).sum(axis=0) / np.maximum(m_gt.sum(axis=0)[:, None], 1)
            gt_vt = m_gt.any(axis=0)

            non_gt_dists: list[tuple[float, int]] = []
            for i in range(len(clip10.ids)):
                if i in gt_set:
                    continue
                obs = clip10.valid_mask[i, st:en]
                both = obs & gt_vt
                if int(obs.sum()) < min_obs or not both.any():
                    continue
                d = float(np.median(np.linalg.norm(clip10.center_xy[i, st:en][both] - gt_cent[both], axis=-1)))
                non_gt_dists.append((d, i))
            non_gt_dists.sort(key=lambda x: x[0])
            nearby_non_gt = [i for _, i in non_gt_dists]
            if len(nearby_non_gt) < 2:
                continue

            candidates: list[list[int]] = []
            for g in propose_stage1_subgroups_in_window(clip10, st, en):
                overlap = len(set(g) & gt_set)
                non_gt_cnt = len(g) - overlap
                jac = _jaccard_set(g, mem_idx)
                if overlap == 1 and non_gt_cnt in (2, 3) and 0.15 <= jac < 0.30:
                    candidates.append(sorted(g))
            for gt_pick in active_gt:
                for k_add in (2, 3):
                    if len(nearby_non_gt) < k_add:
                        continue
                    sub = sorted([gt_pick] + nearby_non_gt[:k_add])
                    if 0.15 <= _jaccard_set(sub, mem_idx) < 0.30:
                        candidates.append(sub)

            seen_sub: set[tuple[int, ...]] = set()
            taken_clip = 0
            for sub in candidates:
                if corrupt_count >= max_corrupted_subsets or folder_cnt >= per_folder_cap or taken_clip >= 2:
                    break
                key = tuple(sub)
                if key in seen_sub:
                    continue
                seen_sub.add(key)
                if not _has_valid_endpoint_pairs(clip10, sub, st, en):
                    rejected_missing_endpoints += 1
                    continue
                if _overlaps_annotated_positive(clip, clip10, sub, st, en, pos_index):
                    rejected_same_source_pos += 1
                    continue
                if _looks_like_unannotated_positive_v3(clip10, sub, st, en):
                    rejected_unannotated_pos += 1
                    continue
                hard_samples.append(
                    _make_neg(
                        clip10, sub, st, en,
                        source_folder=folder,
                        hard_neg_type="corrupted_members",
                        gt_mem_set=gt_set,
                    )
                )
                breakdown["corrupted_members"] += 1
                by_folder[f"corrupted:{folder}"] += 1
                sessions.add(clip10.session_id)
                corrupt_count += 1
                folder_cnt += 1
                taken_clip += 1

    # Optional v3.1 hard negatives targeting Group locomotion FPs:
    # (a) <3.0s aligned-motion windows from non-target Train clips
    if max_short_sync_negs > 0:
        ss_count = 0
        seen_ss: set[tuple[str, int, int, tuple[int, ...]]] = set()
        sync_folders = ("Moving", "Rearing", "Approach", "Chasing", "Together", "Isolation")
        for folder in sync_folders:
            if ss_count >= max_short_sync_negs:
                break
            cdir = root / folder
            if not cdir.is_dir():
                continue
            clip_dirs = sorted([p for p in cdir.iterdir() if p.is_dir()])
            for idx_c in rng.permutation(len(clip_dirs)):
                if ss_count >= max_short_sync_negs:
                    break
                try:
                    clip = load_group_clip(clip_dirs[int(idx_c)], require_annotations=True)
                except Exception:
                    continue
                clip10 = resample_tracks_10hz(clip)
                t_len = len(clip10.timestamps_10hz)
                if t_len < 20 or len(clip10.ids) < 3:
                    continue
                cand_wins: list[tuple[int, int]] = []
                for wlen in (20, 24, 27):
                    if t_len >= wlen:
                        for st in range(0, t_len - wlen + 1, max(6, wlen // 2)):
                            cand_wins.append((st, st + wlen))
                rng.shuffle(cand_wins)
                taken_c = 0
                for st, en in cand_wins:
                    if ss_count >= max_short_sync_negs or taken_c >= 2:
                        break
                    for g in propose_stage1_subgroups_in_window(clip10, st, en):
                        if len(g) < 3 or not _has_valid_endpoint_pairs(clip10, g, st, en):
                            continue
                        if _overlaps_annotated_positive(clip, clip10, g, st, en, pos_index):
                            continue
                        c_sub = clip10.center_xy[g, st:en]
                        v_sub = clip10.velocity_xy[g, st:en]
                        m_sub = clip10.valid_mask[g, st:en]
                        k_obs = m_sub.sum(axis=0)
                        vt3 = k_obs >= 3
                        if not vt3.any():
                            continue
                        spd = np.linalg.norm(v_sub, axis=-1)
                        u_v = np.where(spd[..., None] > 0.2, v_sub / np.maximum(spd[..., None], 1e-6), 0.0)
                        pol_t = np.linalg.norm((u_v * m_sub[..., None]).sum(axis=0), axis=-1) / np.maximum(k_obs, 1)
                        mean_pol = float(pol_t[vt3].mean())
                        vt_any = np.flatnonzero(k_obs >= 1)
                        cent = (c_sub * m_sub[..., None]).sum(axis=0) / np.maximum(k_obs[:, None], 1)
                        net_disp = float(np.linalg.norm(cent[vt_any[-1]] - cent[vt_any[0]])) if len(vt_any) >= 2 else 0.0
                        dvecs = []
                        for gi in range(len(g)):
                            vi = np.flatnonzero(m_sub[gi])
                            if len(vi) >= 2:
                                dv = c_sub[gi, vi[-1]] - c_sub[gi, vi[0]]
                                if float(np.linalg.norm(dv)) > 0.15:
                                    dvecs.append(dv / float(np.linalg.norm(dv)))
                        pdc = float(np.mean([float(np.dot(dvecs[a], dvecs[b])) for a in range(len(dvecs)) for b in range(a + 1, len(dvecs))])) if len(dvecs) >= 2 else 0.0
                        if mean_pol >= 0.42 and pdc >= 0.30 and net_disp >= 1.6:
                            key = (clip10.clip_id, st, en, tuple(g))
                            if key in seen_ss:
                                continue
                            seen_ss.add(key)
                            hard_samples.append(
                                _make_neg(clip10, g, st, en, source_folder=folder, hard_neg_type="short_sync_under3s")
                            )
                            breakdown["short_sync_under3s"] += 1
                            by_folder[f"short_sync:{folder}"] += 1
                            sessions.add(clip10.session_id)
                            ss_count += 1
                            taken_c += 1
                            break

    # (b) 3.2s-4.4s expanding Dispersal subwindows (delta_sep_cm > 4.0, sep_ratio > 1.30) -> label 0 (neither GL nor <5s Dispersal)
    if max_short_dispersing_negs > 0:
        sd_dir = root / "Dispersal"
        if sd_dir.is_dir():
            sd_count = 0
            seen_sd: set[tuple[str, int, int, tuple[int, ...]]] = set()
            sdirs = sorted([p for p in sd_dir.iterdir() if p.is_dir()])
            for idx_s in rng.permutation(len(sdirs)):
                if sd_count >= max_short_dispersing_negs:
                    break
                try:
                    clip = load_group_clip(sdirs[int(idx_s)], require_annotations=True)
                except Exception:
                    continue
                clip10 = resample_tracks_10hz(clip)
                t_len = len(clip10.timestamps_10hz)
                if t_len < 34 or len(clip10.ids) < 3:
                    continue
                id_to_idx = {tid: idx for idx, tid in enumerate(clip10.ids)}
                gt_g = sorted([id_to_idx[int(m)] for m in (clip.annotations[0].get("mouse_ids") or []) if int(m) in id_to_idx])
                sub_wins: list[tuple[int, int]] = []
                for wlen in (34, 42):
                    if t_len >= wlen:
                        for st in (0, max(0, (t_len - wlen) // 2), t_len - wlen):
                            sub_wins.append((st, st + wlen))
                taken_d = 0
                for st, en in sorted(set(sub_wins)):
                    if sd_count >= max_short_dispersing_negs or taken_d >= 2:
                        break
                    cand_groups = ([gt_g] if len(gt_g) >= 3 else []) + propose_stage1_subgroups_in_window(clip10, st, en)
                    for g in cand_groups:
                        if len(g) < 3 or not _has_valid_endpoint_pairs(clip10, g, st, en):
                            continue
                        c_sub = clip10.center_xy[g, st:en]
                        m_sub = clip10.valid_mask[g, st:en]
                        diff = c_sub[:, None, :, :] - c_sub[None, :, :, :]
                        dist = np.linalg.norm(diff, axis=-1) * 4.75
                        tri = np.triu(np.ones((len(g), len(g)), dtype=bool), k=1)[..., None]
                        pm = (m_sub[:, None, :] & m_sub[None, :, :]) & tri
                        q = max(2, (en - st) // 4)
                        sv = dist[:, :, :q][pm[:, :, :q]]
                        ev = dist[:, :, -q:][pm[:, :, -q:]]
                        if len(sv) == 0 or len(ev) == 0:
                            continue
                        ds, de = float(np.mean(sv)), float(np.mean(ev))
                        if (de - ds) > 4.0 and (de / max(ds, 1e-4)) > 1.30:
                            key = (clip10.clip_id, st, en, tuple(g))
                            if key in seen_sd:
                                continue
                            seen_sd.add(key)
                            hard_samples.append(
                                _make_neg(clip10, g, st, en, source_folder="Dispersal", hard_neg_type="short_dispersing_subwin")
                            )
                            breakdown["short_dispersing_subwin"] += 1
                            by_folder["short_disp:Dispersal"] += 1
                            sessions.add(clip10.session_id)
                            sd_count += 1
                            taken_d += 1
                            break

    hard_audit = {
        "total_hard_negatives": len(hard_samples),
        "breakdown": dict(breakdown),
        "by_folder": dict(by_folder),
        "rejected_missing_endpoints": rejected_missing_endpoints,
        "rejected_unannotated_pos": rejected_unannotated_pos,
        "rejected_same_source_pos": rejected_same_source_pos,
        "sessions": sorted(sessions),
    }
    return hard_samples, hard_audit


def build_unlabeled_ssl_pool(
    dataset_root: str | Path,
    *,
    max_samples: int = 1200,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract unlabeled 3..6 mouse 3.0-12.0s kinematic trajectories across ALL Train clips for SSL."""
    root = Path(dataset_root)
    rng = np.random.default_rng(seed)
    all_clips: list[tuple[str, Path]] = []
    for folder in sorted([p.name for p in root.iterdir() if p.is_dir()]):
        fdir = root / folder
        for sdir in sorted([p for p in fdir.iterdir() if p.is_dir()]):
            all_clips.append((folder, sdir))

    rng.shuffle(all_clips)
    ssl_samples: list[dict[str, Any]] = []
    sessions: set[str] = set()
    folders_cnt: Counter[str] = Counter()

    for folder, sdir in all_clips:
        if len(ssl_samples) >= max_samples:
            break
        try:
            clip = load_group_clip(sdir, require_annotations=False)
        except Exception:
            continue
        if clip.frame_count < 85:
            continue
        clip10 = resample_tracks_10hz(clip)
        t_len = len(clip10.timestamps_10hz)
        if t_len < 30:
            continue

        st = 0 if t_len <= 120 else int(rng.integers(0, t_len - 80 + 1))
        en = min(t_len, st + (120 if t_len > 120 else t_len))
        if en - st < 30:
            continue

        props = propose_stage1_subgroups_in_window(clip10, st, en)
        chosen: list[int] | None = None
        for g in props:
            if 3 <= len(g) <= 6 and _has_valid_endpoint_pairs(clip10, g, st, en):
                chosen = g
                break
        if chosen is None:
            active = [
                i for i in range(len(clip10.ids))
                if int(clip10.valid_mask[i, st:en].sum()) >= max(8, int(0.40 * (en - st)))
            ]
            if len(active) >= 3:
                k = int(min(len(active), rng.choice([3, 4, 5])))
                pick = sorted(rng.choice(active, size=k, replace=False).tolist())
                if _has_valid_endpoint_pairs(clip10, pick, st, en):
                    chosen = pick
        if chosen is None:
            continue

        item = slice_or_resample_subgroup(clip10, chosen, st, en)
        item["label_id"] = -1
        item["label_name"] = "unlabeled"
        item["source_folder"] = folder
        item["is_positive"] = False
        item["distractors"] = None
        ssl_samples.append(item)
        sessions.add(clip10.session_id)
        folders_cnt[folder] += 1

    ssl_audit = {
        "total_ssl_samples": len(ssl_samples),
        "sessions": sorted(sessions),
        "folders": dict(folders_cnt),
    }
    return ssl_samples, ssl_audit


def synth_physics_sample(
    sample: dict[str, Any],
    behavior_name: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Synthesize a physically faithful augmented sample strictly from Train clips."""
    canon_name = LEGACY_TO_DATASET_NAME.get(behavior_name, behavior_name)
    out: dict[str, Any] = {
        k: (v.copy() if isinstance(v, np.ndarray) else v)
        for k, v in sample.items()
    }
    c = out["center_xy"].astype(np.float32)       # [K, T, 2]
    kps = out["kps_xy"].astype(np.float32)        # [K, T, 7, 2]
    h = out["heading_xy"].astype(np.float32)      # [K, T, 2]
    valid = out["valid_mask"].astype(bool)        # [K, T]
    kpm = out["kps_mask"].astype(bool)            # [K, T, 7]
    k_cnt, t_len = c.shape[:2]
    t_norm = np.linspace(0.0, 1.0, t_len, dtype=np.float32)
    k_obs = np.maximum(valid.sum(axis=0).astype(np.float32), 1.0)
    p_c = (c * valid[..., None]).sum(axis=0) / k_obs[:, None]
    vt = np.flatnonzero(valid.any(axis=0))
    q = max(2, len(vt) // 4) if len(vt) >= 2 else 1

    dur = float(out["duration_s"])
    if canon_name == "Social clustering":
        new_dur = float(rng.uniform(3.1, 6.5))
        alpha = float(rng.uniform(0.0, 1.15))
        p_anchor = np.mean(p_c[vt[-q:]], axis=0) if len(vt) else np.zeros(2, dtype=np.float32)
        scale_t = 1.0 + alpha * (1.0 - t_norm)
        delta_c = (c - p_anchor[None, None, :]) * (scale_t[None, :, None] - 1.0)
        c = c + delta_c * valid[..., None]
        kps = kps + delta_c[:, :, None, :] * valid[:, :, None, None]
    elif canon_name == "Dispersal":
        new_dur = float(rng.uniform(5.1, 15.5))
        alpha = float(rng.uniform(0.0, 0.95))
        p_anchor = np.mean(p_c[vt[:q]], axis=0) if len(vt) else np.zeros(2, dtype=np.float32)
        scale_t = 1.0 + alpha * t_norm
        delta_c = (c - p_anchor[None, None, :]) * (scale_t[None, :, None] - 1.0)
        c = c + delta_c * valid[..., None]
        kps = kps + delta_c[:, :, None, :] * valid[:, :, None, None]
        # Simulate buried-at-start occlusion for 1 mouse with p=0.30 when K>=4
        if k_cnt >= 4 and t_len >= 20 and rng.random() < 0.30:
            pick = int(rng.integers(0, k_cnt))
            cut = int(np.clip(round(float(rng.uniform(0.15, 0.45)) * t_len), 2, max(3, t_len - 6)))
            if int(valid[pick, cut:].sum()) >= 5:
                valid[pick, :cut] = False
                kpm[pick, :cut, :] = False
    elif canon_name == "Group locomotion":
        new_dur = float(rng.uniform(3.1, 8.0))
        keep_rad = float(rng.uniform(0.0, 1.0))
        sp_scale = float(rng.uniform(0.80, 1.60))
        rel0 = (c[:, vt[0]:vt[0] + 1, :] - p_c[vt[0]:vt[0] + 1][None, :, :]) if len(vt) else np.zeros_like(c[:, :1, :])
        rel_t = c - p_c[None, :, :]
        new_rel = keep_rad * rel_t + (1.0 - keep_rad) * (rel0 * float(rng.uniform(0.80, 1.45)))
        p_c0 = p_c[vt[0]] if len(vt) else np.zeros(2, dtype=np.float32)
        new_pc = p_c0[None, :] + (p_c - p_c0[None, :]) * sp_scale
        new_c = new_pc[None, :, :] + new_rel
        delta_c = new_c - c
        c = c + delta_c * valid[..., None]
        kps = kps + delta_c[:, :, None, :] * valid[:, :, None, None]
    elif canon_name == "Huddling":
        new_dur = float(rng.uniform(5.1, 16.0))
        sc = float(rng.uniform(0.85, 1.30))
        p_anchor = np.mean(p_c[vt], axis=0) if len(vt) else np.zeros(2, dtype=np.float32)
        delta_c = (c - p_anchor[None, None, :]) * (sc - 1.0)
        c = c + delta_c * valid[..., None]
        kps = kps + delta_c[:, :, None, :] * valid[:, :, None, None]
        # Simulate huddle burial burst occlusion with p=0.30 when K>=4
        if k_cnt >= 4 and t_len >= 20 and rng.random() < 0.30:
            pick = int(rng.integers(0, k_cnt))
            drop_len = int(np.clip(round(float(rng.uniform(0.20, 0.45)) * t_len), 2, max(3, t_len // 2)))
            drop_st = int(rng.integers(0, max(1, t_len - drop_len)))
            if int(valid[pick].sum()) - drop_len >= 4:
                valid[pick, drop_st:drop_st + drop_len] = False
                kpm[pick, drop_st:drop_st + drop_len, :] = False
    else:
        new_dur = dur

    # Keypoint dropout & mild box-center jitter
    if rng.random() < 0.65:
        drop_p = float(rng.uniform(0.10, 0.55))
        kpm = kpm & (rng.random(kpm.shape) > drop_p)
    jit = rng.normal(0.0, 0.04, size=c.shape).astype(np.float32) * valid[..., None]
    c = c + jit
    kps = kps + jit[:, :, None, :]
    c = np.where(valid[..., None], c, 0.0)
    kps = np.where(kpm[..., None], kps, 0.0)

    new_ts = np.linspace(0.0, new_dur, t_len, dtype=np.float32)
    dt = max(float(new_dur / max(t_len - 1, 1)), 1e-3)
    v = np.zeros_like(c)
    if t_len >= 2:
        for t in range(t_len):
            has_prev = t > 0
            has_next = t + 1 < t_len
            both_v = (valid[:, t - 1] & valid[:, t + 1]) if (has_prev and has_next) else np.zeros(k_cnt, dtype=bool)
            fwd_v = (valid[:, t] & valid[:, t + 1]) if has_next else np.zeros(k_cnt, dtype=bool)
            bwd_v = (valid[:, t] & valid[:, t - 1]) if has_prev else np.zeros(k_cnt, dtype=bool)
            if has_prev and has_next:
                v_c = (c[:, t + 1] - c[:, t - 1]) / (2.0 * dt)
                v_f = (c[:, t + 1] - c[:, t]) / dt
                v_b = (c[:, t] - c[:, t - 1]) / dt
                v[:, t] = np.where(both_v[:, None], v_c, np.where(fwd_v[:, None], v_f, np.where(bwd_v[:, None], v_b, 0.0)))
            elif has_next:
                v[:, t] = np.where(fwd_v[:, None], (c[:, t + 1] - c[:, t]) / dt, 0.0)
            elif has_prev:
                v[:, t] = np.where(bwd_v[:, None], (c[:, t] - c[:, t - 1]) / dt, 0.0)
    v = np.where(valid[..., None], v, 0.0).astype(np.float32)

    spd = np.linalg.norm(v, axis=-1, keepdims=True)
    h_new = np.where(spd > 0.25, v / np.maximum(spd, 1e-6), h)
    h_new = np.where(valid[..., None], h_new, 0.0).astype(np.float32)

    out["center_xy"] = c.astype(np.float32)
    out["velocity_xy"] = v
    out["heading_xy"] = h_new
    out["kps_xy"] = kps.astype(np.float32)
    out["kps_mask"] = kpm
    out["valid_mask"] = valid
    out["timestamps"] = new_ts
    out["duration_s"] = float(new_dur)
    return out
