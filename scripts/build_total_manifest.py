"""Build an 80/20 session-isolated manifest and split audit for F:\\总数据集 (2,745 clips)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOTAL_ROOT = Path(r"F:\总数据集")
DEFAULT_LOCAL_MANIFEST = PROJECT_ROOT / "manifests" / "individual_total_2745_local.json"
DEFAULT_COLAB_MANIFEST = PROJECT_ROOT / "manifests" / "individual_total_2745_colab.json"
DEFAULT_AUDIT_OUT = PROJECT_ROOT / "reports" / "dataset_total_2745_split_audit.json"
DEFAULT_PREFLIGHT_CONFIG = PROJECT_ROOT / "configs" / "experiments_total_2745" / "tcn.json"

SPLIT_SESSIONS: dict[str, set[str]] = {
    "train": {
        "session_20261110_145103_218",
        "WIN_20260919_19_28_18_Pro",
        "WIN_20260919_18_26_07_Pro",
        "WIN_20260918_10_05_46_Pro",
        "WIN_20260920_09_26_52_Pro",
        "WIN_20260919_09_37_00_Pro",
        "WIN_20260822_14_13_59_Pro",
        "WIN_20260821_14_24_14_Pro",
        "WIN_20260822_19_11_27_Pro",
        "WIN_20260821_14_20_49_Pro",
        "WIN_20260822_18_03_51_Pro",
    },
    "val": {
        "WIN_20260920_10_31_19_Pro",
        "large_arena_2",
        "WIN_20260822_18_53_17_Pro",
        "session_20261110_155543_239",
    },
}

SESSION_TO_SPLIT: dict[str, str] = {
    session: split for split, sessions in SPLIT_SESSIONS.items() for session in sessions
}

FULL_MOUSE_ID_BEHAVIORS = {
    "Grooming",
    "Rearing",
    "Static",
    "Moving",
    "Locomotion",
    "Attack",
    "Chasing",
    "Group locomotion",
}
APPROACH_BEHAVIORS = {"Approach"}
SNOUT_CONTACT_BEHAVIORS = {"Snout-head_contact", "Snout-rear_contact"}
AUDIT_ONLY_BEHAVIORS = {
    "Isolation",
    "Huddling",
    "Social clustering",
    "Together",
    "Dispersal",
}
KNOWN_BEHAVIORS = (
    FULL_MOUSE_ID_BEHAVIORS | APPROACH_BEHAVIORS | SNOUT_CONTACT_BEHAVIORS | AUDIT_ONLY_BEHAVIORS
)
TARGET_BEHAVIORS = ["grooming", "rear_climb"]
POSITIVE_FOLDER_MAP = {
    "Grooming": "grooming",
    "Rearing": "rear_climb",
}


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def canonical_session_id(video_filename: str) -> str:
    stem = Path(video_filename).stem
    return re.sub(r"_part\d+.*$", "", stem)


def _dedupe_ints(values: list[Any]) -> list[int]:
    seen: set[int] = set()
    ordered: list[int] = []
    for v in values:
        iv = int(v)
        if iv not in seen:
            seen.add(iv)
            ordered.append(iv)
    return ordered


def extract_covered_track_ids(behavior: str, annotation: dict[str, Any]) -> tuple[list[int], str | None]:
    """Apply strict negative coverage rules without supervising bystander mice."""
    if behavior not in KNOWN_BEHAVIORS:
        raise ValueError(f"Unknown behavior folder {behavior!r}")
    if behavior in AUDIT_ONLY_BEHAVIORS:
        return [], f"excluded_behavior:{behavior}"
    if behavior in FULL_MOUSE_ID_BEHAVIORS:
        tids = _dedupe_ints(annotation.get("mouse_ids", []))
        if not tids:
            return [], f"missing_mouse_ids:{behavior}"
        return tids, None
    participants = annotation.get("participants", [])
    if behavior in APPROACH_BEHAVIORS:
        tids = _dedupe_ints([
            tid
            for p in participants
            if p.get("role_name") == "Approaching"
            for tid in p.get("track_ids", [])
        ])
        if not tids:
            return [], "missing_approaching_track_ids"
        return tids, None
    role_names = {p.get("role_name") for p in participants if isinstance(p, dict)}
    if "ContactPairParticipant_DirectionUnresolved" in role_names:
        return [], "direction_unresolved"
    tids = _dedupe_ints([
        tid
        for p in participants
        if isinstance(p, dict) and p.get("role_name") == "Snout_contacting"
        for tid in p.get("track_ids", [])
    ])
    if not tids:
        return [], "missing_snout_contacting_track_ids"
    return tids, None


def inspect_track_observations(
    tracks: list[dict[str, Any]],
    start_frame: int,
    end_frame_exclusive: int,
    width: float,
    height: float,
    frame_origin: int,
    covered_tids: list[int],
    confidence_threshold: float = 0.2,
) -> tuple[list[int], dict[int, set[int]], dict[int, str]]:
    """Verify each covered track_id has >=1 valid keypoint inside [start_frame, end_frame_exclusive)."""
    present_in_tracks: set[int] = set()
    valid_frames_by_tid: dict[int, set[int]] = {tid: set() for tid in covered_tids}
    covered_set = set(covered_tids)

    for row in tracks:
        frame = int(row["frame"]) - frame_origin
        if not (start_frame <= frame < end_frame_exclusive):
            continue
        for det in row.get("detections", []):
            tid = int(det["track_id"])
            if tid not in covered_set:
                continue
            present_in_tracks.add(tid)
            kps = det.get("keypoints", [])
            has_valid_kp = False
            for kp in kps:
                if not isinstance(kp, (list, tuple)) or len(kp) != 3:
                    continue
                if any(v is None for v in kp):
                    continue
                x, y, conf = float(kp[0]), float(kp[1]), float(kp[2])
                if (
                    math.isfinite(x)
                    and math.isfinite(y)
                    and math.isfinite(conf)
                    and conf >= confidence_threshold
                    and 0.0 <= x <= width
                    and 0.0 <= y <= height
                ):
                    has_valid_kp = True
                    break
            if has_valid_kp:
                valid_frames_by_tid[tid].add(frame)

    missing_reasons: dict[int, str] = {}
    for tid in covered_tids:
        if tid not in present_in_tracks:
            missing_reasons[tid] = "missing_from_tracks_json_span"
        elif not valid_frames_by_tid[tid]:
            missing_reasons[tid] = "zero_valid_keypoints_in_span"
    valid_tids = [tid for tid in covered_tids if tid not in missing_reasons]
    return valid_tids, valid_frames_by_tid, missing_reasons


def _count_by_key(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for item in items:
        counts[str(item[key])] += 1
    return dict(sorted(counts.items()))


def build_manifests_and_audit(
    total_root: Path,
    confidence_threshold: float = 0.2,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ds_manifest = read_json(total_root / "dataset_manifest.json")
    clip_records = ds_manifest["clips"]

    local_samples: list[dict[str, Any]] = []
    colab_samples: list[dict[str, Any]] = []
    seen_sample_ids: set[str] = set()
    excluded_or_unresolved: list[dict[str, Any]] = []
    dropped_due_to_tracks: list[dict[str, Any]] = []
    eligible_for_supervision = 0
    source_dataset_counts: dict[str, int] = defaultdict(int)
    resolution_per_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def empty_stats() -> dict[str, int]:
        return {
            "clips": 0,
            "frames": 0,
            "grooming_pos": 0,
            "grooming_neg": 0,
            "rear_climb_pos": 0,
            "rear_climb_neg": 0,
        }

    per_split_totals: dict[str, dict[str, int]] = defaultdict(empty_stats)
    per_split_by_behavior: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(empty_stats))
    per_split_by_session: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(empty_stats))
    per_split_by_source: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for rec in clip_records:
        src_ds = str(rec["source_dataset"])
        behavior = str(rec["behavior"])
        rel_path = str(rec["rel_path"]).replace("\\", "/")
        clip_id = str(rec["clip_id"])
        clip_dir = total_root / rel_path
        sample_id = f"{src_ds}__{behavior}__{clip_id}"
        if sample_id in seen_sample_ids:
            raise ValueError(f"Duplicate sample_id {sample_id!r}")
        seen_sample_ids.add(sample_id)
        source_dataset_counts[src_ds] += 1

        meta = read_json(clip_dir / "metadata.json")
        ann = read_json(clip_dir / "annotation.json")
        tracks = read_json(clip_dir / "tracks.json")

        if not isinstance(ann, dict):
            raise ValueError(f"Expected dict annotation.json in {clip_dir}")
        if ann.get("behavior") != behavior:
            raise ValueError(f"Annotation behavior {ann.get('behavior')!r} != {behavior!r} in {clip_dir}")

        allow_unreviewed = not (
            ann.get("screening_status") in {"human_confirmed", "approved"}
            and not ann.get("requires_review", False)
        )

        source_video = meta.get("source", {}).get("video_filename")
        if not source_video:
            raise ValueError(f"Missing source.video_filename in {clip_dir}")
        session_id = canonical_session_id(str(source_video))
        if session_id not in SESSION_TO_SPLIT:
            raise ValueError(f"Unknown canonical session_id {session_id!r} in {clip_dir}")
        session_split = SESSION_TO_SPLIT[session_id]

        clip_info = meta["clip"]
        frame_count = int(clip_info["frame_count"])
        width = float(clip_info["width"])
        height = float(clip_info["height"])
        frame_origin = int(meta.get("tracks", {}).get("frame_origin", 0))

        fr = ann["frame_range"]
        ev_start = int(fr["start"])
        ev_end_excl = int(fr["end"]) + 1
        if not (0 <= ev_start < ev_end_excl <= frame_count):
            raise ValueError(f"Invalid frame_range [{ev_start}, {ev_end_excl}) for {frame_count} in {clip_dir}")

        covered_tids, exclusion_reason = extract_covered_track_ids(behavior, ann)
        if exclusion_reason is None:
            eligible_for_supervision += 1
            _, valid_frames_by_tid, missing_reasons = inspect_track_observations(
                tracks,
                ev_start,
                ev_end_excl,
                width,
                height,
                frame_origin,
                covered_tids,
                confidence_threshold=confidence_threshold,
            )
            if missing_reasons:
                exclusion_reason = "missing_or_unobserved_covered_tracks"
                dropped_due_to_tracks.append(
                    {
                        "sample_id": sample_id,
                        "source_dataset": src_ds,
                        "behavior": behavior,
                        "session_id": session_id,
                        "original_split": session_split,
                        "missing_reasons": missing_reasons,
                    }
                )
                covered_tids = []
        else:
            valid_frames_by_tid = {}

        if exclusion_reason is not None:
            effective_split = "audit_only"
            individual_coverage: list[dict[str, Any]] = []
            excluded_or_unresolved.append(
                {
                    "sample_id": sample_id,
                    "source_dataset": src_ds,
                    "source_behavior": behavior,
                    "session_id": session_id,
                    "original_split": session_split,
                    "reason": exclusion_reason,
                }
            )
        else:
            effective_split = session_split
            individual_coverage = [
                {
                    "start_frame": ev_start,
                    "end_frame_exclusive": ev_end_excl,
                    "mouse_ids": covered_tids,
                    "behaviors": list(TARGET_BEHAVIORS),
                }
            ]

        base_entry = {
            "sample_id": sample_id,
            "split": effective_split,
            "session_id": session_id,
            "arena_id": "full_clip",
            "annotation_end": "inclusive",
            "label_granularity": "event_span",
            "allow_unreviewed_annotations": allow_unreviewed,
            "complete_group_annotation": False,
            "individual_coverage": individual_coverage,
            "source_dataset": src_ds,
            "source_behavior": behavior,
            "source_video": str(source_video),
            "resolution": f"{int(width)}x{int(height)}",
        }
        local_samples.append({**base_entry, "directory": str(clip_dir.resolve())})
        colab_samples.append({**base_entry, "directory": rel_path})

        g_pos = g_neg = r_pos = r_neg = 0
        if effective_split != "audit_only":
            pos_target = POSITIVE_FOLDER_MAP.get(behavior)
            pos_mouse_set = set(ann.get("mouse_ids", [])) if pos_target else set()
            for tid in covered_tids:
                obs_cnt = len(valid_frames_by_tid[tid])
                if pos_target == "grooming" and tid in pos_mouse_set:
                    g_pos += obs_cnt
                else:
                    g_neg += obs_cnt
                if pos_target == "rear_climb" and tid in pos_mouse_set:
                    r_pos += obs_cnt
                else:
                    r_neg += obs_cnt

        resolution_per_split[effective_split][f"{int(width)}x{int(height)}"] += 1
        per_split_by_source[effective_split][src_ds] += 1
        for bucket in (
            per_split_totals[effective_split],
            per_split_by_behavior[effective_split][behavior],
            per_split_by_session[effective_split][session_id],
        ):
            bucket["clips"] += 1
            bucket["frames"] += frame_count
            bucket["grooming_pos"] += g_pos
            bucket["grooming_neg"] += g_neg
            bucket["rear_climb_pos"] += r_pos
            bucket["rear_climb_neg"] += r_neg

    drop_rate = len(dropped_due_to_tracks) / max(1, eligible_for_supervision)
    if drop_rate >= 0.05:
        raise RuntimeError(
            f"Dropped {len(dropped_due_to_tracks)}/{eligible_for_supervision} ({drop_rate:.2%}) >= 5%"
        )

    split_sessions_observed: dict[str, set[str]] = defaultdict(set)
    split_videos_observed: dict[str, set[str]] = defaultdict(set)
    for e in local_samples:
        if e["split"] in {"train", "val"}:
            split_sessions_observed[e["split"]].add(e["session_id"])
            split_videos_observed[e["split"]].add(e["source_video"])

    sess_ov = sorted(split_sessions_observed["train"] & split_sessions_observed["val"])
    vid_ov = sorted(split_videos_observed["train"] & split_videos_observed["val"])
    if sess_ov or vid_ov:
        raise AssertionError(f"Leakage between train and val: sessions={sess_ov}, videos={vid_ov}")

    local_manifest = {"schema_version": "mouse_behavior_manifest_v1", "samples": local_samples}
    colab_manifest = {"schema_version": "mouse_behavior_manifest_v1", "samples": colab_samples}
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(total_root),
        "total_clips": len(local_samples),
        "source_dataset_counts": dict(sorted(source_dataset_counts.items())),
        "configured_split_sessions": {k: sorted(v) for k, v in SPLIT_SESSIONS.items()},
        "track_validation": {
            "confidence_threshold": confidence_threshold,
            "eligible_clips_checked": eligible_for_supervision,
            "dropped_count": len(dropped_due_to_tracks),
            "drop_rate": drop_rate,
            "dropped_clips": dropped_due_to_tracks,
        },
        "leakage_check": {
            "zero_leakage_verified": True,
            "train_vs_val_session_overlap": sess_ov,
            "train_vs_val_source_video_overlap": vid_ov,
            "sessions_per_split": {k: sorted(v) for k, v in split_sessions_observed.items()},
        },
        "resolution_per_split": {k: dict(sorted(v.items())) for k, v in resolution_per_split.items()},
        "source_per_split": {k: dict(sorted(v.items())) for k, v in per_split_by_source.items()},
        "per_split": {
            sp: {
                "totals": dict(per_split_totals[sp]),
                "by_behavior": {k: dict(v) for k, v in sorted(per_split_by_behavior[sp].items())},
                "by_session": {k: dict(v) for k, v in sorted(per_split_by_session[sp].items())},
            }
            for sp in ("train", "val", "audit_only")
            if sp in per_split_totals
        },
        "excluded_and_unresolved_clips": {
            "total": len(excluded_or_unresolved),
            "by_reason": _count_by_key(excluded_or_unresolved, "reason"),
            "clips": excluded_or_unresolved,
        },
    }
    return local_manifest, colab_manifest, audit


def run_preflight_checks(manifest_path: Path, config_path: Path) -> dict[str, Any]:
    from mouse_behavior.data import ClipDataset
    from mouse_behavior.engine import dataset_provenance, preflight

    config = read_json(config_path)
    data_cfg = config.get("data")
    results: dict[str, Any] = {}
    provenance: dict[str, dict[str, list[str]]] = {}

    for split in ("train", "val"):
        dataset = ClipDataset(manifest_path, split, data_cfg)
        pf = preflight(dataset, config, training=(split == "train"))
        prov = dataset_provenance(dataset)
        if any(c <= 0 for c in pf["positive_counts"]) or any(c <= 0 for c in pf["negative_counts"]):
            raise AssertionError(f"Split {split} missing positive or negative counts: {pf}")
        results[split] = pf
        provenance[split] = prov

    sess_ov = sorted(set(provenance["train"]["sessions"]) & set(provenance["val"]["sessions"]))
    vid_ov = sorted(set(provenance["train"]["source_videos"]) & set(provenance["val"]["source_videos"]))
    if sess_ov or vid_ov:
        raise AssertionError(f"Provenance leakage between train and val: sessions={sess_ov}, videos={vid_ov}")

    return {
        "config": str(config_path),
        "splits": results,
        "provenance_session_counts": {sp: len(provenance[sp]["sessions"]) for sp in ("train", "val")},
        "provenance_source_video_counts": {sp: len(provenance[sp]["source_videos"]) for sp in ("train", "val")},
        "zero_leakage_verified": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build 80/20 manifest for F:\\总数据集.")
    parser.add_argument("--total-root", type=Path, default=DEFAULT_TOTAL_ROOT)
    parser.add_argument("--local-manifest", type=Path, default=DEFAULT_LOCAL_MANIFEST)
    parser.add_argument("--colab-manifest", type=Path, default=DEFAULT_COLAB_MANIFEST)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT_OUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_PREFLIGHT_CONFIG)
    parser.add_argument("--run-preflight", action="store_true")
    args = parser.parse_args(argv)

    local_m, colab_m, audit = build_manifests_and_audit(args.total_root)
    write_json(args.local_manifest, local_m)
    write_json(args.colab_manifest, colab_m)
    if args.run_preflight:
        audit["preflight"] = run_preflight_checks(args.local_manifest, args.config)
    write_json(args.audit, audit)

    summary = {
        "local_manifest": str(args.local_manifest),
        "colab_manifest": str(args.colab_manifest),
        "audit": str(args.audit),
        "total_clips": audit["total_clips"],
        "split_clip_counts": {sp: info["totals"]["clips"] for sp, info in audit["per_split"].items()},
        "resolution_per_split": audit["resolution_per_split"],
        "source_per_split": audit["source_per_split"],
        "dropped_count": audit["track_validation"]["dropped_count"],
        "preflight_ran": args.run_preflight,
    }
    if args.run_preflight:
        summary["preflight"] = audit["preflight"]["splits"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
