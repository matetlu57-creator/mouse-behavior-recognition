"""Import human-confirmed Social clustering clips from FN21 review into F:\\人工数据集."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATASET_ROOT = Path(r"F:\人工数据集")
REVIEWS_DIR = Path(r"F:\behavior harness\outputs\archive_reviews\group_v3_fn21")
ARCHIVE_DIR = Path(r"F:\behavior harness\outputs\archive_review_group_v3_fn21\archive")
BACKUP_MANIFEST = Path(r"f:\deeplearn mouse\reports\dataset_manifest_backup_before_fn21.json")
RECEIPT_PATH = Path(r"f:\deeplearn mouse\reports\fn21_dataset_update_receipt.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_latest_reviews() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    reviews_path = REVIEWS_DIR / "reviews.json"
    history: list[dict[str, Any]] = _read_json(reviews_path)
    latest: dict[str, dict[str, Any]] = {}
    for rec in history:
        latest[rec["sample_id"]] = rec
    return latest, history


def _ensure_safe_target_dir(dest_dir: Path, expected_marker: tuple[str, str]) -> None:
    """Allow fresh creation or idempotent overwrite only when owned by FN21_REVIEW."""
    if not dest_dir.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        return
    ann_file = dest_dir / "annotation.json"
    if not ann_file.is_file():
        raise FileExistsError(f"Destination exists without annotation.json: {dest_dir}")
    ann = _read_json(ann_file)
    mp = ann.get("merge_provenance") or {}
    ap = ann.get("audit_provenance") or {}
    marker_key, marker_val = expected_marker
    if mp.get("source_dataset") != "FN21_REVIEW" or (
        mp.get(marker_key) != marker_val and ap.get(marker_key) != marker_val
    ):
        raise FileExistsError(
            f"Refusing to overwrite existing non-matching clip directory: {dest_dir}"
        )


def _import_cropped_clip(
    crop_entry: dict[str, Any],
    *,
    target_folder: str,
    original_behavior: str,
    original_clip_id: str,
    archive_sha256: str,
) -> dict[str, Any]:
    src_dir = Path(crop_entry["output_dir"])
    for fname in ("clip.mp4", "tracks.json", "metadata.json", "annotation.json"):
        if not (src_dir / fname).is_file():
            raise FileNotFoundError(f"Missing {fname} in cropped output {src_dir}")

    dest_dir = DATASET_ROOT / "Social clustering" / target_folder
    crop_id = crop_entry["crop_id"]
    _ensure_safe_target_dir(dest_dir, ("crop_id", crop_id))

    for fname in ("clip.mp4", "tracks.json", "metadata.json"):
        shutil.copy2(src_dir / fname, dest_dir / fname)

    src_ann = _read_json(src_dir / "annotation.json")
    src_meta = _read_json(src_dir / "metadata.json")
    crop_prov = src_meta.get("crop_provenance") or {}

    new_ann = {
        "behavior": "Social clustering",
        "mouse_ids": [int(m) for m in src_ann["mouse_ids"]],
        "participants": list(src_ann.get("participants") or []),
        "confidence": "human_confirmed",
        "frame_range": dict(src_ann["frame_range"]),
        "time_range": dict(src_ann["time_range"]),
        "screening_status": "human_confirmed",
        "requires_review": False,
        "note": src_ann.get("note", ""),
        "merge_provenance": {
            "source_dataset": "FN21_REVIEW",
            "source_type": "cropped_subclip",
            "original_behavior": original_behavior,
            "original_clip_id": original_clip_id,
            "crop_id": crop_id,
        },
        "audit_provenance": {
            "archive_manifest_sha256": archive_sha256,
            "parent_sample_id": crop_entry["sample_id"],
            "local_frame_range": crop_prov.get("local_frame_range")
            or {"start": crop_entry["start_frame"], "end": crop_entry["end_frame"]},
            "created_at": crop_entry["created_at"],
        },
    }
    _atomic_write_json(dest_dir / "annotation.json", new_ann)

    return {
        "source_dataset": "FN21_REVIEW",
        "source_type": "cropped_subclip",
        "behavior": "Social clustering",
        "original_behavior": original_behavior,
        "original_clip_id": original_clip_id,
        "clip_id": target_folder,
        "rel_path": f"Social clustering/{target_folder}",
        "dest_dir": str(dest_dir),
        "mouse_ids": new_ann["mouse_ids"],
        "frame_count": int(src_meta["clip"]["frame_count"]),
        "duration_s": float(crop_entry["duration_s"]),
        "mp4_sha256": _sha256_file(dest_dir / "clip.mp4"),
        "crop_id": crop_id,
        "sample_id": crop_entry["sample_id"],
    }


def _import_accepted_full_clip(
    review_rec: dict[str, Any],
    *,
    source_dir: Path,
    target_folder: str,
    original_behavior: str,
    original_clip_id: str,
    archive_sha256: str,
) -> dict[str, Any]:
    sample_id = review_rec["sample_id"]
    for fname in ("clip.mp4", "tracks.json", "metadata.json", "annotation.json"):
        if not (source_dir / fname).is_file():
            raise FileNotFoundError(f"Missing {fname} in source clip {source_dir}")

    archive_ann_path = ARCHIVE_DIR / "clips" / sample_id / "annotation.json"
    if not archive_ann_path.is_file():
        raise FileNotFoundError(f"Missing archive annotation.json: {archive_ann_path}")

    dest_dir = DATASET_ROOT / "Social clustering" / target_folder
    _ensure_safe_target_dir(dest_dir, ("sample_id", sample_id))

    for fname in ("clip.mp4", "tracks.json", "metadata.json"):
        shutil.copy2(source_dir / fname, dest_dir / fname)

    src_ann = _read_json(source_dir / "annotation.json")
    src_meta = _read_json(source_dir / "metadata.json")
    arch_ann = _read_json(archive_ann_path)

    sel_ids = review_rec.get("selected_mouse_ids")
    mouse_ids = [int(m) for m in (sel_ids if sel_ids is not None else arch_ann["mouse_ids"])]

    new_ann = {
        "behavior": "Social clustering",
        "mouse_ids": mouse_ids,
        "participants": list(src_ann.get("participants") or []),
        "confidence": "human_confirmed",
        "frame_range": dict(src_ann["frame_range"]),
        "time_range": dict(src_ann["time_range"]),
        "screening_status": "human_confirmed",
        "requires_review": False,
        "note": review_rec.get("note", ""),
        "merge_provenance": {
            "source_dataset": "FN21_REVIEW",
            "source_type": "accepted_full_clip",
            "original_behavior": original_behavior,
            "original_clip_id": original_clip_id,
        },
        "audit_provenance": {
            "review_revision": int(review_rec["revision"]),
            "saved_at": review_rec["saved_at"],
            "archive_manifest_sha256": archive_sha256,
            "sample_id": sample_id,
        },
    }
    _atomic_write_json(dest_dir / "annotation.json", new_ann)

    frame_count = int(src_meta["clip"]["frame_count"])
    fps = float(src_meta["clip"]["fps"])
    return {
        "source_dataset": "FN21_REVIEW",
        "source_type": "accepted_full_clip",
        "behavior": "Social clustering",
        "original_behavior": original_behavior,
        "original_clip_id": original_clip_id,
        "clip_id": target_folder,
        "rel_path": f"Social clustering/{target_folder}",
        "dest_dir": str(dest_dir),
        "mouse_ids": mouse_ids,
        "frame_count": frame_count,
        "duration_s": round(frame_count / max(fps, 1e-6), 3),
        "mp4_sha256": _sha256_file(dest_dir / "clip.mp4"),
        "sample_id": sample_id,
    }


def _compute_dataset_bytes() -> int:
    total = 0
    for p in DATASET_ROOT.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def main() -> None:
    manifest_bytes = (ARCHIVE_DIR / "manifest.json").read_bytes()
    archive_manifest = json.loads(manifest_bytes)
    archive_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    latest_reviews, _ = _load_latest_reviews()
    crops_index: list[dict[str, Any]] = _read_json(REVIEWS_DIR / "cropped_clips" / "crops_index.json")
    crops_by_id = {c["crop_id"]: c for c in crops_index}

    ds_manifest_path = DATASET_ROOT / "dataset_manifest.json"
    if not BACKUP_MANIFEST.exists():
        BACKUP_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ds_manifest_path, BACKUP_MANIFEST)

    ds_manifest = _read_json(ds_manifest_path)
    before_final_clips = int(ds_manifest["totals"]["final_clips"])
    before_sc_total = int(ds_manifest["per_behavior"]["Social clustering"]["merged_total"])

    cropped_specs = [
        (
            "Social_clustering_fn19_Dispersal_f17c2baafd2a28f310dad584_f0171-0312_d4762b",
            "Social clustering_large_arena_2_part001_001675-001816",
            "Dispersal",
            "f17c2baafd2a28f310dad584",
        ),
        (
            "Social_clustering_fn11_Grooming_Grooming_WIN_20260919_19_28_18_Pro_part003_011674-011948_f0000-0182_559349",
            "Social clustering_WIN_20260919_19_28_18_Pro_part003_011674-011856",
            "Grooming",
            "Grooming_WIN_20260919_19_28_18_Pro_part003_011674-011948",
        ),
    ]
    accepted_specs = [
        (
            "fn03_Together_Together_WIN_20260920_09_26_52_Pro_part002_022001-022101",
            DATASET_ROOT / "Together" / "Together_WIN_20260920_09_26_52_Pro_part002_022001-022101",
            "Social clustering_WIN_20260920_09_26_52_Pro_part002_022001-022101",
            "Together",
            "Together_WIN_20260920_09_26_52_Pro_part002_022001-022101",
        ),
        (
            "fn05_Together_Together_WIN_20260919_19_28_18_Pro_part002_024420-024561",
            DATASET_ROOT / "Together" / "Together_WIN_20260919_19_28_18_Pro_part002_024420-024561",
            "Social clustering_WIN_20260919_19_28_18_Pro_part002_024420-024561",
            "Together",
            "Together_WIN_20260919_19_28_18_Pro_part002_024420-024561",
        ),
    ]

    imported: list[dict[str, Any]] = []
    for crop_id, target_folder, orig_beh, orig_id in cropped_specs:
        if crop_id not in crops_by_id:
            raise KeyError(f"Expected crop_id not found in crops_index.json: {crop_id}")
        imported.append(
            _import_cropped_clip(
                crops_by_id[crop_id],
                target_folder=target_folder,
                original_behavior=orig_beh,
                original_clip_id=orig_id,
                archive_sha256=archive_sha256,
            )
        )

    for sample_id, src_dir, target_folder, orig_beh, orig_id in accepted_specs:
        rec = latest_reviews.get(sample_id)
        if not rec or rec.get("decision") != "accepted":
            raise ValueError(f"Expected accepted review for {sample_id}, got {rec}")
        imported.append(
            _import_accepted_full_clip(
                rec,
                source_dir=src_dir,
                target_folder=target_folder,
                original_behavior=orig_beh,
                original_clip_id=orig_id,
                archive_sha256=archive_sha256,
            )
        )

    existing_rel_paths = {c["rel_path"] for c in ds_manifest["clips"]}
    for item in imported:
        if item["rel_path"] not in existing_rel_paths:
            ds_manifest["clips"].append(
                {
                    "source_dataset": "FN21_REVIEW",
                    "behavior": "Social clustering",
                    "original_behavior": item["original_behavior"],
                    "clip_id": item["clip_id"],
                    "rel_path": item["rel_path"],
                    "source_type": item["source_type"],
                }
            )
            existing_rel_paths.add(item["rel_path"])

    fn21_sc_count = sum(
        1
        for c in ds_manifest["clips"]
        if c.get("behavior") == "Social clustering" and c.get("source_dataset") == "FN21_REVIEW"
    )
    all_sc_count = sum(1 for c in ds_manifest["clips"] if c.get("behavior") == "Social clustering")
    fn21_total_count = sum(1 for c in ds_manifest["clips"] if c.get("source_dataset") == "FN21_REVIEW")

    ds_manifest.setdefault("sources", {})["FN21_REVIEW"] = {
        "reviews_dir": str(REVIEWS_DIR),
        "archive_manifest_sha256": archive_sha256,
        "audited_candidates": len(archive_manifest["samples"]),
        "rejected_confirmed_negatives": sum(
            1 for r in latest_reviews.values() if r.get("decision") == "rejected"
        ),
        "accepted_full_clips": len(accepted_specs),
        "cropped_subclips": len(cropped_specs),
        "added_clips": fn21_total_count,
    }
    ds_manifest["per_behavior"]["Social clustering"]["from_FN21_REVIEW"] = fn21_sc_count
    ds_manifest["per_behavior"]["Social clustering"]["merged_total"] = all_sc_count
    ds_manifest["totals"]["from_FN21_REVIEW"] = fn21_total_count
    ds_manifest["totals"]["final_clips"] = len(ds_manifest["clips"])
    now_iso = datetime.now(timezone.utc).isoformat()
    ds_manifest["updated_at"] = now_iso

    # Persist manifest first so final total_bytes includes the updated manifest file size accurately.
    _atomic_write_json(ds_manifest_path, ds_manifest)
    total_bytes = _compute_dataset_bytes()
    ds_manifest["totals"]["total_bytes"] = total_bytes
    ds_manifest["totals"]["total_gb"] = round(total_bytes / 1e9, 3)
    _atomic_write_json(ds_manifest_path, ds_manifest)

    crop_sample_ids = {c["sample_id"] for c in crops_index}
    audited_summary = []
    for sample in archive_manifest["samples"]:
        sid = sample["output_id"]
        rec = latest_reviews.get(sid)
        audited_summary.append(
            {
                "sample_id": sid,
                "review_decision": rec.get("decision") if rec else None,
                "cropped": sid in crop_sample_ids,
                "disposition": (
                    "imported_cropped_subclip"
                    if sid in crop_sample_ids
                    else "imported_accepted_full_clip"
                    if (rec and rec.get("decision") == "accepted")
                    else "confirmed_negative_kept_as_is"
                ),
            }
        )

    receipt = {
        "schema": "fn21_dataset_update_receipt_v1",
        "updated_at": now_iso,
        "dataset_root": str(DATASET_ROOT),
        "backup_manifest": str(BACKUP_MANIFEST),
        "archive_manifest_sha256": archive_sha256,
        "counts": {
            "before_final_clips": before_final_clips,
            "after_final_clips": ds_manifest["totals"]["final_clips"],
            "before_social_clustering": before_sc_total,
            "after_social_clustering": ds_manifest["per_behavior"]["Social clustering"]["merged_total"],
            "audited_candidates": len(audited_summary),
            "imported_cropped_subclips": len(cropped_specs),
            "imported_accepted_full_clips": len(accepted_specs),
            "confirmed_negatives": sum(
                1 for x in audited_summary if x["disposition"] == "confirmed_negative_kept_as_is"
            ),
        },
        "imported_clips": imported,
        "audited_21_summary": audited_summary,
    }
    _atomic_write_json(RECEIPT_PATH, receipt)

    print(
        f"OK: updated F:\\人工数据集 | Social clustering: {before_sc_total} -> {ds_manifest['per_behavior']['Social clustering']['merged_total']} | "
        f"Total clips: {before_final_clips} -> {ds_manifest['totals']['final_clips']}"
    )
    for item in imported:
        print(
            f"  + [{item['source_type']}] {item['rel_path']} | ids={item['mouse_ids']} | frames={item['frame_count']} ({item['duration_s']}s)"
        )


if __name__ == "__main__":
    main()
