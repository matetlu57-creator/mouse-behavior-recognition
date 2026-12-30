"""Read the supplied four-file schema without rewriting original observations.

Important: annotation.frame_range.end is INCLUSIVE in the supplied exporter.
All internal ranges are half-open. Unknown labels never become negatives.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math
from typing import Any

import numpy as np
import torch


from .features_v2 import (FEATURE_DIM_V2, compute_clip_scale_and_social,
                          compute_wall_context, extract_features_v2,
                          extract_visual_motion_features)
from .features_v3 import (FEATURE_DIM_V3, compute_clip_scale_and_social_v3,
                          compute_wall_context_v3, extract_features_v3)


KEYPOINT_NAMES = (
    "nose", "left_ear", "right_ear", "base_of_neck", "left_hip",
    "right_hip", "base_of_tail",
)
INDIVIDUAL_CLASSES = ("grooming", "rear_climb")
GROUP_CLASSES = ("aggregation", "huddle", "dispersion", "synchrony")
FEATURE_DIM = 53


def feature_dim_for_version(version: str = "v1") -> int:
    if version == "v1":
        return FEATURE_DIM
    if version == "v2":
        return FEATURE_DIM_V2
    if version == "v3":
        return FEATURE_DIM_V3
    raise ValueError(f"Unsupported feature_version {version!r}; expected 'v1', 'v2', or 'v3'")
_ALIASES = {
    "grooming": "grooming", "理毛": "grooming",
    "rear_climb": "rear_climb", "rearing": "rear_climb", "climbing": "rear_climb",
    "rearing/climbing": "rear_climb", "站立": "rear_climb", "攀爬": "rear_climb",
    "站立/攀爬": "rear_climb", "站立／攀爬": "rear_climb",
    "aggregation": "aggregation", "social aggregation": "aggregation", "social clustering": "aggregation", "社会聚集": "aggregation",
    "huddle": "huddle", "huddling": "huddle", "扎堆": "huddle",
    "dispersion": "dispersion", "dispersal": "dispersion", "散开": "dispersion", "解散鼠群": "dispersion",
    "synchrony": "synchrony", "social synchrony": "synchrony", "group locomotion": "synchrony", "社会同步": "synchrony",
    "static": "static", "静止": "static",
}


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def canonical_behavior(value: str) -> str | None:
    return _ALIASES.get(str(value).strip().lower())


def _point_name(value: str) -> str:
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def _int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    return int(value)


def _events(annotation: Any) -> list[dict]:
    if isinstance(annotation, list):
        result = annotation
    elif isinstance(annotation, dict) and "events" in annotation:
        result = annotation["events"]
    elif isinstance(annotation, dict) and "behavior" in annotation:
        result = [annotation]
    else:
        raise ValueError("annotation.json must be a behavior object, an event list, or {events:[...]}")
    if not isinstance(result, list) or not all(isinstance(x, dict) for x in result):
        raise ValueError("Annotation events must be a list of objects")
    return result


def event_span(event: dict, frame_count: int, end_mode: str = "inclusive") -> tuple[int, int]:
    if "frame_range" not in event:
        raise ValueError("Each event requires frame_range; time-only labels need explicit conversion")
    fr = event["frame_range"]
    start = _int(fr["start"], "frame_range.start")
    end = _int(fr["end"], "frame_range.end")
    if end_mode == "inclusive":
        end += 1
    elif end_mode != "exclusive":
        raise ValueError("annotation_end must be inclusive or exclusive")
    if not 0 <= start < end <= frame_count:
        raise ValueError(f"Invalid annotation interval [{start}, {end}) for {frame_count} frames")
    return start, end


@dataclass
class ClipData:
    directory: Path
    metadata: dict
    annotations: list[dict]
    ids: list[int]
    frames: np.ndarray
    timestamps: np.ndarray
    xy: np.ndarray
    raw_xy: np.ndarray
    confidence: np.ndarray
    point_mask: np.ndarray
    observation_mask: np.ndarray
    features: np.ndarray
    boxes: np.ndarray
    detection_confidence: np.ndarray
    point_permutation: list[int]
    warnings: list[str]
    box_detected: np.ndarray | None = None

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    def tensors(self) -> dict[str, torch.Tensor]:
        return {
            "xy": torch.from_numpy(self.xy),
            "confidence": torch.from_numpy(self.confidence),
            "point_mask": torch.from_numpy(self.point_mask),
            "observation_mask": torch.from_numpy(self.observation_mask),
            "features": torch.from_numpy(self.features),
            "time": torch.from_numpy(self.timestamps.astype(np.float32)),
            "animal_mask": torch.ones(len(self.ids), dtype=torch.bool),
        }


def load_clip(directory: str | Path, *, confidence_threshold: float = 0.2,
              arena_box: list[float] | None = None, feature_scale: float = 0.05,
              max_mice: int = 20, annotation_end: str = "inclusive",
              feature_version: str = "v1") -> ClipData:
    expected_feature_dim = feature_dim_for_version(feature_version)
    directory = Path(directory).expanduser().resolve()
    required = ("tracks.json", "metadata.json", "annotation.json", "clip.mp4")
    missing = [str(directory / n) for n in required if not (directory / n).is_file()]
    if missing:
        raise FileNotFoundError("Missing input files:\n" + "\n".join(missing))
    metadata = read_json(directory / "metadata.json")
    tracks = read_json(directory / "tracks.json")
    annotations = _events(read_json(directory / "annotation.json"))
    if not isinstance(tracks, list) or not tracks:
        raise ValueError("tracks.json must be a non-empty per-frame list")
    if metadata.get("tracks", {}).get("coordinate_system") != "clip_pixels":
        raise ValueError("This adapter expects coordinate_system=clip_pixels; convert explicitly otherwise")
    clip = metadata["clip"]
    t_count = _int(clip["frame_count"], "clip.frame_count")
    width, height, fps = float(clip["width"]), float(clip["height"]), float(clip["fps"])
    if t_count <= 0 or min(width, height, fps, feature_scale) <= 0 or not all(map(math.isfinite, (width, height, fps, feature_scale))):
        raise ValueError("Invalid clip dimensions, frame count, FPS or feature scale")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be in [0,1]")
    raw_names = metadata["pose"]["keypoint_names"]
    names = [_point_name(n) for n in raw_names]
    if len(names) != 7 or len(set(names)) != 7 or set(names) != set(KEYPOINT_NAMES):
        raise ValueError(f"Expected the seven named mouse keypoints; got {raw_names!r}")
    permutation = [names.index(n) for n in KEYPOINT_NAMES]
    ax, ay, aw, ah = (0., 0., width, height) if arena_box is None else map(float, arena_box)
    if not all(map(math.isfinite, (ax, ay, aw, ah))) or aw <= 0 or ah <= 0:
        raise ValueError("arena_box must be finite [x,y,width,height]")
    if ax < 0 or ay < 0 or ax + aw > width + 1e-6 or ay + ah > height + 1e-6:
        raise ValueError("arena_box must be within clip pixel coordinates")
    coordinate_scale = max(aw, ah)  # isotropic; do not squash x/y independently
    warnings: list[str] = []
    frame_origin = _int(metadata.get("tracks", {}).get("frame_origin", 0), "tracks.frame_origin")
    time_origin = float(metadata.get("tracks", {}).get("time_origin", 0.0))
    row_map: dict[int, dict] = {}
    kept: dict[int, list[dict]] = {}
    id_set: set[int] = set()
    for row in tracks:
        frame = _int(row["frame"], "tracks.frame") - frame_origin
        if frame in row_map or not 0 <= frame < t_count:
            raise ValueError(f"Duplicate or out-of-range frame: {frame}")
        row_map[frame] = row
        seen: set[int] = set()
        kept[frame] = []
        for detection in row.get("detections", []):
            tid = _int(detection["track_id"], "track_id")
            if tid in seen:
                raise ValueError(f"Duplicate track_id {tid} at frame {frame}")
            seen.add(tid)
            box = np.asarray(detection["box"], dtype=np.float64)
            if box.shape != (4,) or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f"Invalid xyxy box for track {tid}, frame {frame}")
            cx, cy = (box[:2] + box[2:]) / 2
            if arena_box is not None and not (ax <= cx < ax + aw and ay <= cy < ay + ah):
                continue
            kept[frame].append(detection)
            id_set.add(tid)
    ids = sorted(id_set)
    if not ids:
        raise ValueError("No observed tracks remain in this clip / selected arena")
    if len(ids) > max_mice:
        raise ValueError(f"{len(ids)} local track IDs exceed max_mice={max_mice}; review ID fragmentation")
    id_index = {tid: i for i, tid in enumerate(ids)}
    shape = (len(ids), t_count, 7)
    raw_xy = np.zeros(shape + (2,), np.float32)
    confidence = np.zeros(shape, np.float32)
    point_mask = np.zeros(shape, bool)
    detected = np.zeros(shape[:2], bool)
    boxes = np.zeros(shape[:2] + (4,), np.float32)
    detection_confidence = np.zeros(shape[:2], np.float32)
    timestamps = np.arange(t_count, dtype=np.float64) / fps
    if len(row_map) != t_count:
        warnings.append(f"{t_count-len(row_map)} missing frame records retained as missing; timestamps for these frames use metadata FPS")
    for frame, row in row_map.items():
        time = float(row["time"]) - time_origin
        if not math.isfinite(time):
            raise ValueError(f"Non-finite timestamp at frame {frame}")
        timestamps[frame] = time
        for detection in kept[frame]:
            i = id_index[detection["track_id"]]
            raw_kp = detection["keypoints"]
            if raw_kp is None or (isinstance(raw_kp, list) and len(raw_kp) == 0):
                raw_kp = [[np.nan, np.nan, 0.0]] * 7
            elif isinstance(raw_kp, list) and len(raw_kp) == 7:
                raw_kp = [[np.nan, np.nan, 0.0] if pt is None else pt for pt in raw_kp]
            kp = np.asarray(raw_kp, np.float32)
            if kp.shape != (7, 3):
                raise ValueError("Each keypoint entry must contain exactly [x,y,confidence], shape 7x3")
            kp = kp[permutation]
            valid = np.isfinite(kp).all(axis=-1)
            if ((kp[:, 2][valid] < 0) | (kp[:, 2][valid] > 1)).any():
                raise ValueError("Keypoint confidence outside [0,1]")
            valid &= kp[:, 2] >= confidence_threshold
            valid &= (kp[:, 0] >= 0) & (kp[:, 0] <= width) & (kp[:, 1] >= 0) & (kp[:, 1] <= height)
            raw_xy[i, frame] = np.nan_to_num(kp[:, :2], nan=0., posinf=0., neginf=0.)
            confidence[i, frame] = np.nan_to_num(kp[:, 2], nan=0., posinf=0., neginf=0.)
            point_mask[i, frame] = valid
            boxes[i, frame] = detection["box"]
            raw_dc = detection.get("detection_confidence", 0.)
            dc = 0.0 if raw_dc is None else float(raw_dc)
            if not math.isfinite(dc) or not 0 <= dc <= 1:
                raise ValueError("detection_confidence must be finite and in [0,1]")
            detection_confidence[i, frame] = dc
            detected[i, frame] = True
    if not (np.diff(timestamps) > 0).all():
        raise ValueError("Time axis must increase strictly; do not remove or reorder missing frames")
    if timestamps[0] < -1e-6:
        raise ValueError("Clip-relative time must be nonnegative")
    xy = (raw_xy - np.array([ax, ay], np.float32)) / coordinate_scale
    xy = np.where(point_mask[..., None], xy, 0.).astype(np.float32)
    observation_mask = detected & point_mask.any(axis=-1)
    boxes_norm = ((boxes - np.array([ax, ay, ax, ay], np.float32)) / coordinate_scale).astype(np.float32)
    if feature_version == "v2":
        clip_scale, social_context = compute_clip_scale_and_social(
            xy, point_mask, observation_mask, boxes_norm, timestamps
        )
        wall_context = compute_wall_context(
            xy,
            point_mask,
            observation_mask,
            boxes_norm,
            clip_scale,
            frame_bounds_norm=(aw / coordinate_scale, ah / coordinate_scale),
        )
        visual_raw = extract_visual_motion_features(
            directory / "clip.mp4",
            raw_xy,
            point_mask,
            observation_mask,
            boxes,
            t_count,
        )
        features = extract_features_v2(
            xy,
            confidence,
            point_mask,
            observation_mask,
            boxes_norm,
            timestamps,
            clip_scale=clip_scale,
            social_context=social_context,
            wall_context=wall_context,
            visual_raw=visual_raw,
        )
    elif feature_version == "v3":
        clip_scale, social_context, directed_raw = compute_clip_scale_and_social_v3(
            xy, point_mask, observation_mask, boxes_norm, timestamps
        )
        wall_context = compute_wall_context_v3(
            xy,
            point_mask,
            observation_mask,
            boxes_norm,
            clip_scale,
            frame_bounds_norm=(aw / coordinate_scale, ah / coordinate_scale),
        )
        visual_raw = extract_visual_motion_features(
            directory / "clip.mp4",
            raw_xy,
            point_mask,
            observation_mask,
            boxes,
            t_count,
        )
        features = extract_features_v3(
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
            frame_bounds_norm=(aw / coordinate_scale, ah / coordinate_scale),
        )
    else:
        # Pose coordinates are centered, but NEVER divided by instantaneous body length.
        box_center = (boxes[..., :2] + boxes[..., 2:]) / 2
        box_center = (box_center - np.array([ax, ay], np.float32)) / coordinate_scale
        body_anchor_valid = point_mask[..., 3] & point_mask[..., 6]
        center = np.where(body_anchor_valid[..., None], (xy[..., 3, :] + xy[..., 6, :]) / 2, box_center)
        local = (xy - center[..., None, :]) / feature_scale
        local = np.where(point_mask[..., None], local, 0.).astype(np.float32)
        derivative = np.zeros_like(local)
        derivative_mask = np.zeros_like(point_mask)
        center_speed = np.zeros(shape[:2], np.float32)
        speed_mask = np.zeros(shape[:2], bool)
        if t_count > 1:
            dt = np.diff(timestamps).astype(np.float32)
            same_anchor_source = body_anchor_valid[:, 1:] == body_anchor_valid[:, :-1]
            derivative_mask[:, 1:] = point_mask[:, 1:] & point_mask[:, :-1] & same_anchor_source[..., None]
            derivative[:, 1:] = np.diff(local, axis=1) / dt[None, :, None, None]
            derivative = np.where(derivative_mask[..., None], derivative, 0.)
            # Use consistent body anchors for physical center motion; no bbox-to-body jumps.
            speed_mask[:, 1:] = body_anchor_valid[:, 1:] & body_anchor_valid[:, :-1]
            center_speed[:, 1:] = np.linalg.norm(np.diff(center, axis=1), axis=-1) / dt[None] / feature_scale
            center_speed = np.where(speed_mask, center_speed, 0.)
        torso = np.linalg.norm(xy[..., 3, :] - xy[..., 6, :], axis=-1) / feature_scale
        torso = np.where(body_anchor_valid, torso, 0.)
        features = np.concatenate([
            local.reshape(len(ids), t_count, 14),
            np.where(point_mask, confidence, 0.), point_mask.astype(np.float32),
            derivative.reshape(len(ids), t_count, 14), derivative_mask.astype(np.float32),
            torso[..., None], body_anchor_valid[..., None].astype(np.float32),
            center_speed[..., None], speed_mask[..., None].astype(np.float32),
        ], axis=-1).astype(np.float32)
    if features.shape[-1] != expected_feature_dim or not np.isfinite(features).all():
        raise ValueError("Invalid generated features")
    features[~observation_mask] = 0.
    for event in annotations:
        event_span(event, t_count, annotation_end)
        if event.get("requires_review", False):
            warnings.append("An annotation still requires review; supervision will be ignored")
    if "pixels_per_cm" not in metadata:
        warnings.append("No physical scale: features use fixed normalized scene units, never cm/s")
    return ClipData(directory, metadata, annotations, ids, np.arange(t_count), timestamps,
                    xy, raw_xy, confidence, point_mask, observation_mask, features,
                    boxes, detection_confidence, permutation, warnings, box_detected=detected)


def build_supervision(clip: ClipData, entry: dict) -> dict[str, Any]:
    """Manifest declares granularity/coverage; unmentioned behaviors remain unknown."""
    granularity = entry.get("label_granularity", "clip_presence")
    if granularity not in {"clip_presence", "event_span"}:
        raise ValueError("label_granularity must be clip_presence or event_span")
    n, t = len(clip.ids), clip.n_frames
    frame_targets = np.zeros((n, t, 2), np.float32)
    frame_known = np.zeros_like(frame_targets, bool)
    clip_targets = np.zeros((n, 2), np.float32)
    clip_known = np.zeros_like(clip_targets, bool)
    index = {tid: i for i, tid in enumerate(clip.ids)}
    ignored: list[str] = []
    anchor = int(entry.get("anchor_frame", (t - 1) // 2))
    if not 0 <= anchor < t:
        raise ValueError("anchor_frame must be inside clip")
    complete = entry.get("complete_group_annotation", False)
    if not isinstance(complete, bool):
        raise ValueError("complete_group_annotation must be true or false")
    groups: dict[tuple[int, ...], dict] = {}
    # Explicit reviewed coverage establishes negatives; no coverage is inferred from Attack.
    for coverage in entry.get("individual_coverage", []):
        start = _int(coverage.get("start_frame", 0), "coverage.start_frame")
        end = _int(coverage.get("end_frame_exclusive", t), "coverage.end_frame_exclusive")
        if not 0 <= start < end <= t:
            raise ValueError("Invalid individual_coverage interval")
        for raw_behavior in coverage["behaviors"]:
            behavior = canonical_behavior(raw_behavior)
            if behavior not in INDIVIDUAL_CLASSES:
                raise ValueError(f"Unsupported individual coverage behavior: {raw_behavior}")
            k = INDIVIDUAL_CLASSES.index(behavior)
            for tid in coverage["mouse_ids"]:
                if tid not in index:
                    raise ValueError(f"Coverage references absent track_id {tid}")
                i = index[tid]
                frame_known[i, start:end, k] = True
                if start == 0 and end == t:
                    clip_known[i, k] = True
    for event in clip.annotations:
        behavior = canonical_behavior(event.get("behavior", ""))
        if behavior is None:
            ignored.append(str(event.get("behavior", "")))
            continue
        if event.get("requires_review", False) or event.get("screening_status") not in {"human_confirmed", "approved"}:
            if not entry.get("allow_unreviewed_annotations", False):
                if behavior in GROUP_CLASSES and complete:
                    raise ValueError("An unreviewed group event contradicts complete_group_annotation; finish review first")
                if behavior in INDIVIDUAL_CLASSES:
                    es, ee = event_span(event, t, entry.get("annotation_end", "inclusive"))
                    ek = INDIVIDUAL_CLASSES.index(behavior)
                    if any(tid in index and frame_known[index[tid], es:ee, ek].any()
                           for tid in event.get("mouse_ids", [])):
                        raise ValueError("An unreviewed individual event overlaps reviewed coverage; finish review instead of treating it as negative")
                ignored.append(f"unreviewed:{behavior}")
                continue
        start, end = event_span(event, t, entry.get("annotation_end", "inclusive"))
        participants = event.get("mouse_ids", [])
        if not isinstance(participants, list) or not participants or len(set(participants)) != len(participants):
            raise ValueError("Recognized behavior requires a nonempty list of unique mouse_ids")
        if any(tid not in index for tid in participants):
            raise ValueError(f"Annotated {behavior} member not observed in selected arena/clip; review ID mapping")
        if behavior in INDIVIDUAL_CLASSES:
            k = INDIVIDUAL_CLASSES.index(behavior)
            for tid in participants:
                i = index[tid]
                if granularity == "event_span":
                    frame_targets[i, start:end, k] = 1.
                    frame_known[i, start:end, k] = True
                clip_targets[i, k] = 1.
                clip_known[i, k] = True
        else:
            if len(participants) < 3:
                raise ValueError("Group targets require at least 3 annotated members, not just 3 mice in the scene")
            if granularity == "event_span" and not start <= anchor < end:
                continue
            if any(not clip.observation_mask[index[tid]].any() for tid in participants):
                raise ValueError("An annotated group member has no reliable pose anywhere in this window; review observations before group supervision")
            key = tuple(sorted(index[tid] for tid in participants))
            if key not in groups:
                members = np.zeros(n, np.float32)
                members[list(key)] = 1.
                groups[key] = {
                    "members": members,
                    "member_mask": clip.observation_mask.any(axis=1).copy(),
                    "behaviors": np.zeros(4, np.float32),
                    "behavior_mask": np.full(4, complete, bool),
                }
            k = GROUP_CLASSES.index(behavior)
            groups[key]["behaviors"][k] = 1.
            groups[key]["behavior_mask"][k] = True
    if granularity == "clip_presence":
        # A presence label does not establish framewise positive or negative locations.
        frame_known[:] = False
    frame_known &= clip.observation_mask[..., None]
    clip_known &= clip.observation_mask.any(axis=1)[:, None]
    group_items = list(groups.values())
    group_target: dict[str, Any] = {
        "members": torch.from_numpy(np.stack([g["members"] for g in group_items]) if group_items else np.empty((0, n), np.float32)),
        "member_mask": torch.from_numpy(np.stack([g["member_mask"] for g in group_items]) if group_items else np.empty((0, n), bool)),
        "behaviors": torch.from_numpy(np.stack([g["behaviors"] for g in group_items]) if group_items else np.empty((0, 4), np.float32)),
        "behavior_mask": torch.from_numpy(np.stack([g["behavior_mask"] for g in group_items]) if group_items else np.empty((0, 4), bool)),
        "complete": complete,
        "sample_valid": bool(clip.observation_mask.any()),
    }
    return {
        "frame_targets": torch.from_numpy(frame_targets), "frame_known": torch.from_numpy(frame_known),
        "clip_targets": torch.from_numpy(clip_targets), "clip_known": torch.from_numpy(clip_known),
        "group_target": group_target, "granularity": granularity, "ignored_behaviors": sorted(set(ignored)),
        "anchor_frame": anchor,
    }


def read_manifest(path: str | Path) -> tuple[Path, list[dict]]:
    path = Path(path).expanduser().resolve()
    data = read_json(path)
    entries = data.get("samples") if isinstance(data, dict) else data
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest must contain a nonempty samples list")
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("sample_id") or not entry.get("directory"):
            raise ValueError("Each sample needs sample_id and directory")
        if entry["sample_id"] in seen:
            raise ValueError(f"Duplicate sample_id {entry['sample_id']}")
        seen.add(entry["sample_id"])
        if entry.get("split") not in {"train", "val", "test", "audit_only", "unassigned"}:
            raise ValueError("Each sample needs split=train/val/test/audit_only/unassigned")
    return path.parent, entries


def check_split_isolation(base: Path, entries: list[dict]) -> None:
    sessions: dict[str, str] = {}
    sources: dict[str, str] = {}
    for entry in entries:
        split = entry.get("split")
        if split not in {"train", "val", "test"}:
            continue
        session = entry.get("session_id")
        if not isinstance(session, str) or not session.strip():
            raise ValueError("Training/evaluation samples require a real recording session_id")
        meta = read_json((base / entry["directory"]).resolve() / "metadata.json")
        source = meta.get("source", {}).get("video_filename")
        if not source:
            raise ValueError("metadata.source.video_filename required for leakage checks")
        for mapping, key, label in ((sessions, session, "recording session"), (sources, str(source), "source video")):
            if key in mapping and mapping[key] != split:
                raise ValueError(f"Data leakage: {label} {key!r} occurs in {mapping[key]} and {split}")
            mapping[key] = split


class ClipDataset(torch.utils.data.Dataset):
    def __init__(self, manifest: str | Path, split: str, data_config: dict | None = None):
        self.base, entries = read_manifest(manifest)
        check_split_isolation(self.base, entries)
        self.entries = [e for e in entries if e["split"] == split]
        self.config = dict(data_config or {})
        self.cache_in_memory = bool(self.config.pop("cache_in_memory", False))
        self._cache: dict[int, dict] = {}
        if not self.entries:
            raise ValueError(f"Manifest has no {split} samples")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict:
        entry = self.entries[index]
        cache_key = index + len(self.entries) if index < 0 else index
        if self.cache_in_memory and cache_key in self._cache:
            return self._cache[cache_key]
        cfg = dict(self.config)
        cfg.pop("augment", None)
        cfg.pop("train_crop_frames", None)
        cfg["annotation_end"] = entry.get("annotation_end", "inclusive")
        if entry.get("arena_box") is not None:
            cfg["arena_box"] = entry["arena_box"]
        clip = load_clip(self.base / entry["directory"], **cfg)
        out = clip.tensors()
        out.update(build_supervision(clip, entry))
        out["sample_id"], out["ids"] = entry["sample_id"], clip.ids
        out["source_video"] = clip.metadata.get("source", {}).get("video_filename")
        if self.cache_in_memory:
            self._cache[cache_key] = out
        return out


def collate_clips(samples: list[dict]) -> dict:
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    b = len(samples)
    n = max(s["features"].shape[0] for s in samples)
    t = max(s["features"].shape[1] for s in samples)
    feat_dim = int(samples[0]["features"].shape[-1])
    if any(int(s["features"].shape[-1]) != feat_dim for s in samples):
        raise ValueError("All samples in a batch must share the same feature dimension")
    specs = {
        "xy": ((b, n, t, 7, 2), torch.float32), "confidence": ((b, n, t, 7), torch.float32),
        "point_mask": ((b, n, t, 7), torch.bool), "observation_mask": ((b, n, t), torch.bool),
        "features": ((b, n, t, feat_dim), torch.float32), "time": ((b, t), torch.float32),
        "animal_mask": ((b, n), torch.bool), "time_mask": ((b, t), torch.bool),
        "frame_targets": ((b, n, t, 2), torch.float32), "frame_known": ((b, n, t, 2), torch.bool),
        "clip_targets": ((b, n, 2), torch.float32), "clip_known": ((b, n, 2), torch.bool),
    }
    batch = {key: torch.zeros(shape, dtype=dtype) for key, (shape, dtype) in specs.items()}
    batch["group_targets"] = []
    for i, sample in enumerate(samples):
        ni, ti = sample["features"].shape[:2]
        for key in ("xy", "confidence", "point_mask", "observation_mask", "features", "frame_targets", "frame_known"):
            if key in sample:
                batch[key][i, :ni, :ti] = sample[key]
        for key in ("clip_targets", "clip_known", "animal_mask"):
            batch[key][i, :ni] = sample[key]
        batch["time"][i, :ti] = sample["time"]
        batch["time_mask"][i, :ti] = True
        if ti < t:
            dt = float(sample["time"][-1] - sample["time"][-2]) if ti > 1 else 1 / 30
            batch["time"][i, ti:] = sample["time"][-1] + dt * torch.arange(1, t-ti+1)
        target = dict(sample["group_target"])
        count = target["members"].shape[0]
        for key in ("members", "member_mask"):
            temp = torch.zeros((count, n), dtype=target[key].dtype)
            temp[:, :ni] = target[key]
            target[key] = temp
        batch["group_targets"].append(target)
    for key in ("granularity", "sample_id", "ids", "ignored_behaviors", "anchor_frame"):
        batch[key] = [s[key] for s in samples]
    if any("frame_weight" in s for s in samples):
        fw_batch = torch.ones((b, n, t, 2), dtype=torch.float32)
        for i, s in enumerate(samples):
            ni, ti = s["features"].shape[:2]
            if "frame_weight" in s:
                fw_batch[i, :ni, :ti] = s["frame_weight"]
        batch["frame_weight"] = fw_batch
    if any("vis_features" in s for s in samples):
        vdim = next(int(s["vis_features"].shape[-1]) for s in samples if "vis_features" in s)
        vf_batch = torch.zeros((b, n, t, vdim), dtype=torch.float32)
        for i, s in enumerate(samples):
            ni, ti = s["features"].shape[:2]
            if "vis_features" in s:
                vf_batch[i, :ni, :ti] = s["vis_features"]
        batch["vis_features"] = vf_batch
    if any("source_behavior_idx" in s or "source_behavior_frame_ids" in s for s in samples):
        aux10 = torch.full((b, n, t), -1, dtype=torch.long)
        for i, s in enumerate(samples):
            ni, ti = s["features"].shape[:2]
            if "source_behavior_frame_ids" in s:
                aux10[i, :ni, :ti] = s["source_behavior_frame_ids"]
            elif "source_behavior_idx" in s:
                sb_i = int(s["source_behavior_idx"])
                if sb_i >= 0:
                    aux10[i, :ni, :ti] = torch.where(s["observation_mask"], sb_i, -1)
        batch["aux10_targets"] = aux10
    if any("source_behavior" in s for s in samples):
        batch["source_behavior"] = [s.get("source_behavior") for s in samples]
    return batch
