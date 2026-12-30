"""Sync the 4 FN21-review Social clustering clips from F:\\人工数据集 into F:\\总数据集."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANUAL_ROOT = Path(r"F:\人工数据集")
HEURISTIC_ROOT = Path(r"F:\启发式数据集")
TOTAL_ROOT = Path(r"F:\总数据集")
FN21_RECEIPT = Path(r"f:\deeplearn mouse\reports\fn21_dataset_update_receipt.json")
BACKUP_MANIFEST = TOTAL_ROOT / "dataset_manifest_before_fn21_review_sync.json.bak"
SYNC_RECEIPT = TOTAL_ROOT / "merge_receipt_fn21_review_sync.json"

REQUIRED_FILES = ("annotation.json", "clip.mp4", "metadata.json", "tracks.json")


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


def _counts_by_behavior(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for bdir in sorted(p for p in root.iterdir() if p.is_dir()):
        counts[bdir.name] = sum(1 for c in bdir.iterdir() if c.is_dir())
    return counts


def _ensure_safe_target_dir(dest_dir: Path) -> None:
    if not dest_dir.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        return
    ann_path = dest_dir / "annotation.json"
    if not ann_path.is_file():
        raise FileExistsError(f"Destination exists without annotation.json: {dest_dir}")
    ann = _read_json(ann_path)
    mp = ann.get("merge_provenance") or {}
    if mp.get("source_dataset") != "FN21_REVIEW":
        raise FileExistsError(
            f"Refusing to overwrite non-FN21_REVIEW directory in F:\\总数据集: {dest_dir}"
        )


def main() -> None:
    receipt_in = _read_json(FN21_RECEIPT)
    imported_clips: list[dict[str, Any]] = receipt_in["imported_clips"]
    if len(imported_clips) != 4:
        raise ValueError(f"Expected 4 imported_clips in {FN21_RECEIPT}, got {len(imported_clips)}")

    total_manifest_path = TOTAL_ROOT / "dataset_manifest.json"
    if not BACKUP_MANIFEST.exists():
        shutil.copy2(total_manifest_path, BACKUP_MANIFEST)

    total_manifest = _read_json(total_manifest_path)
    before_counts = _counts_by_behavior(TOTAL_ROOT)
    before_total_clips = int(total_manifest["totals"]["final_clips"])

    added_bytes = 0
    verified_files = 0
    added_clips_summary: list[dict[str, Any]] = []

    for item in imported_clips:
        clip_id = item["clip_id"]
        src_dir = MANUAL_ROOT / "Social clustering" / clip_id
        dest_dir = TOTAL_ROOT / "Social clustering" / clip_id
        for fname in REQUIRED_FILES:
            if not (src_dir / fname).is_file():
                raise FileNotFoundError(f"Missing {fname} in {src_dir}")

        _ensure_safe_target_dir(dest_dir)
        file_hashes: dict[str, str] = {}
        for fname in REQUIRED_FILES:
            src_f = src_dir / fname
            dst_f = dest_dir / fname
            shutil.copy2(src_f, dst_f)
            src_h = _sha256_file(src_f)
            dst_h = _sha256_file(dst_f)
            if src_h != dst_h:
                raise IOError(f"SHA-256 mismatch copying {src_f} -> {dst_f}: {src_h} != {dst_h}")
            file_hashes[fname] = dst_h
            added_bytes += dst_f.stat().st_size
            verified_files += 1

        added_clips_summary.append(
            {
                "clip_id": clip_id,
                "rel_path": f"Social clustering/{clip_id}",
                "source_type": item["source_type"],
                "original_behavior": item["original_behavior"],
                "original_clip_id": item["original_clip_id"],
                "mouse_ids": item["mouse_ids"],
                "frame_count": item["frame_count"],
                "sha256": file_hashes,
            }
        )

    existing_rels = {c["rel_path"] for c in total_manifest["clips"]}
    for item in imported_clips:
        rel_path = item["rel_path"]
        if rel_path not in existing_rels:
            total_manifest["clips"].append(
                {
                    "source_dataset": "FN21_REVIEW",
                    "behavior": "Social clustering",
                    "original_behavior": item["original_behavior"],
                    "clip_id": item["clip_id"],
                    "rel_path": rel_path,
                    "source_type": item["source_type"],
                }
            )
            existing_rels.add(rel_path)

    now_iso = datetime.now(timezone.utc).isoformat()
    fn21_sc_count = sum(
        1
        for c in total_manifest["clips"]
        if c.get("behavior") == "Social clustering" and c.get("source_dataset") == "FN21_REVIEW"
    )
    all_sc_count = sum(1 for c in total_manifest["clips"] if c.get("behavior") == "Social clustering")
    fn21_total_count = sum(1 for c in total_manifest["clips"] if c.get("source_dataset") == "FN21_REVIEW")

    total_manifest.setdefault("sources", {})["FN21_REVIEW_sync"] = {
        "source_dataset_dir": str(MANUAL_ROOT),
        "source_update_receipt": str(FN21_RECEIPT),
        "merge_label": "fn21_review_sync",
        "added_clips": fn21_total_count,
        "synced_at": now_iso,
    }
    total_manifest["per_behavior"]["Social clustering"]["from_FN21_REVIEW"] = fn21_sc_count
    total_manifest["per_behavior"]["Social clustering"]["merged_total"] = all_sc_count
    total_manifest["totals"]["from_FN21_REVIEW"] = fn21_total_count
    total_manifest["totals"]["final_clips"] = len(total_manifest["clips"])

    behavior_dirs = [p for p in TOTAL_ROOT.iterdir() if p.is_dir()]
    clip_tree_bytes = sum(
        p.stat().st_size for b in behavior_dirs for p in b.rglob("*") if p.is_file()
    )
    total_manifest["totals"]["total_bytes"] = clip_tree_bytes
    total_manifest["totals"]["total_gb"] = round(clip_tree_bytes / 1e9, 3)
    total_manifest["updated_at"] = now_iso

    _atomic_write_json(total_manifest_path, total_manifest)

    after_counts = _counts_by_behavior(TOTAL_ROOT)
    sync_receipt = {
        "schema_version": "dataset_merge_receipt_v1",
        "merge_label": "fn21_review_sync_to_total",
        "synced_at": now_iso,
        "source_dataset_dir": str(MANUAL_ROOT),
        "source_update_receipt": str(FN21_RECEIPT),
        "target_dataset_dir": str(TOTAL_ROOT),
        "backup_manifest_path": str(BACKUP_MANIFEST),
        "before_total_clips": before_total_clips,
        "added_clip_count": len(imported_clips),
        "after_total_clips": total_manifest["totals"]["final_clips"],
        "added_bytes": added_bytes,
        "sha256_verified_files": verified_files,
        "before_counts_by_behavior": before_counts,
        "added_by_behavior": {"Social clustering": len(imported_clips)},
        "after_counts_by_behavior": after_counts,
        "added_clips": added_clips_summary,
    }
    _atomic_write_json(SYNC_RECEIPT, sync_receipt)

    print(
        f"OK: synced F:\\总数据集 | Social clustering: {before_counts.get('Social clustering')} -> {after_counts.get('Social clustering')} | "
        f"Total clips: {before_total_clips} -> {total_manifest['totals']['final_clips']} | "
        f"sha256_verified_files={verified_files} | added_bytes={added_bytes}"
    )


if __name__ == "__main__":
    main()
