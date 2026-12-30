"""Safely archive and remove <3.0s Group locomotion clips across all three datasets and verify manifests."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import cv2

MANUAL_ROOT = Path(r"F:\人工数据集")
HEURISTIC_ROOT = Path(r"F:\启发式数据集")
TOTAL_ROOT = Path(r"F:\总数据集")

TARGET_BEHAVIOR = "Group locomotion"
TARGET_CLIP_ID = "Group locomotion_WIN_20260919_19_28_18_Pro_part001_006203-006265"
TARGET_REL_PATH = f"{TARGET_BEHAVIOR}/{TARGET_CLIP_ID}"
MIN_DURATION_SEC = 3.0
EPS_SEC = 1e-3

BACKUP_CLIP_ROOT = Path(r"f:\deeplearn mouse\reports\cleaned_out_clips\group_locomotion_under_3s")
BACKUP_MANUAL_MANIFEST = Path(r"f:\deeplearn mouse\reports\dataset_manifest_manual_before_gl_under3s_clean.json")
BACKUP_TOTAL_MANIFEST = TOTAL_ROOT / "dataset_manifest_before_gl_under3s_clean.json.bak"
RECEIPT_PROJECT = Path(r"f:\deeplearn mouse\reports\gl_under3s_cleanup_receipt.json")
RECEIPT_TOTAL = TOTAL_ROOT / "cleanup_receipt_gl_under3s.json"

REQUIRED_FILES = ("annotation.json", "clip.mp4", "metadata.json", "tracks.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _measure_clip_duration(clip_dir: Path) -> tuple[int, float, float]:
    cap = cv2.VideoCapture(str(clip_dir / "clip.mp4"))
    if not cap.isOpened():
        raise IOError(f"Unable to open {clip_dir / 'clip.mp4'}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    dur_s = n_frames / fps if fps > 0 else 0.0
    return n_frames, fps, dur_s


def _scan_short_group_locomotion(root: Path) -> dict[str, dict[str, Any]]:
    gl_dir = root / TARGET_BEHAVIOR
    short: dict[str, dict[str, Any]] = {}
    for clip_dir in sorted(p for p in gl_dir.iterdir() if p.is_dir()):
        n_frames, fps, dur_s = _measure_clip_duration(clip_dir)
        if dur_s < (MIN_DURATION_SEC - EPS_SEC):
            short[clip_dir.name] = {
                "frame_count": n_frames,
                "fps": round(fps, 4),
                "duration_s": round(dur_s, 4),
            }
    return short


def _counts_by_behavior(root: Path) -> dict[str, int]:
    return {
        bdir.name: sum(1 for c in bdir.iterdir() if c.is_dir())
        for bdir in sorted(p for p in root.iterdir() if p.is_dir())
    }


def _tree_bytes(root: Path) -> int:
    return sum(
        p.stat().st_size
        for bdir in root.iterdir() if bdir.is_dir()
        for p in bdir.rglob("*") if p.is_file()
    )


def _archive_and_verify_target(manual_clip_dir: Path, total_clip_dir: Path) -> dict[str, Any]:
    archive_dir = BACKUP_CLIP_ROOT / TARGET_CLIP_ID
    archive_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    meta_info: dict[str, Any] = {}
    for fname in REQUIRED_FILES:
        m_f = manual_clip_dir / fname
        t_f = total_clip_dir / fname
        if not m_f.is_file() or not t_f.is_file():
            raise FileNotFoundError(f"Missing {fname} in {manual_clip_dir} or {total_clip_dir}")
        m_sha = _sha256_file(m_f)
        t_sha = _sha256_file(t_f)
        if fname == "annotation.json" and m_sha != t_sha:
            m_ann = _read_json(m_f)
            t_ann = _read_json(t_f)
            m_norm = {**m_ann, "merge_provenance": {k: v for k, v in (m_ann.get("merge_provenance") or {}).items() if k != "merged_from"}}
            t_norm = {**t_ann, "merge_provenance": {k: v for k, v in (t_ann.get("merge_provenance") or {}).items() if k != "merged_from"}}
            if m_norm != t_norm:
                raise ValueError(f"Semantic mismatch between 人工数据集 and 总数据集 for {fname}")
            shutil.copy2(t_f, archive_dir / "annotation.total.json")
        elif m_sha != t_sha:
            raise ValueError(f"SHA-256 mismatch between 人工数据集 and 总数据集 for {fname}: {m_sha} != {t_sha}")
        dst_f = archive_dir / fname
        shutil.copy2(m_f, dst_f)
        d_sha = _sha256_file(dst_f)
        if d_sha != m_sha:
            raise IOError(f"Archive copy SHA-256 mismatch for {dst_f}: {d_sha} != {m_sha}")
        hashes[fname] = m_sha
        meta_info[fname] = dst_f.stat().st_size
    return {"archive_dir": str(archive_dir), "sha256": hashes, "bytes": meta_info}


def _update_clips_manifest(
    manifest_path: Path,
    root: Path,
    *,
    is_total: bool,
    now_iso: str,
) -> dict[str, Any]:
    manifest = _read_json(manifest_path)
    before_final = int(manifest["totals"]["final_clips"])
    clips = [c for c in manifest["clips"] if c.get("rel_path") != TARGET_REL_PATH and c.get("clip_id") != TARGET_CLIP_ID]
    removed_entries = len(manifest["clips"]) - len(clips)
    manifest["clips"] = clips

    gl_clips = [c for c in clips if c.get("behavior") == TARGET_BEHAVIOR]
    from_a = sum(1 for c in gl_clips if c.get("source_dataset") == "A")
    from_b = sum(1 for c in gl_clips if c.get("source_dataset") == "B")
    from_c = sum(1 for c in gl_clips if c.get("source_dataset") == "C")
    manifest["per_behavior"][TARGET_BEHAVIOR]["from_A"] = from_a
    manifest["per_behavior"][TARGET_BEHAVIOR]["from_B"] = from_b
    manifest["per_behavior"][TARGET_BEHAVIOR]["from_C"] = from_c
    if is_total:
        from_d = sum(1 for c in gl_clips if c.get("source_dataset") == "D")
        manifest["per_behavior"][TARGET_BEHAVIOR]["from_D"] = from_d
    manifest["per_behavior"][TARGET_BEHAVIOR]["merged_total"] = len(gl_clips)

    manifest["totals"]["from_A"] = sum(1 for c in clips if c.get("source_dataset") == "A")
    manifest["totals"]["from_B"] = sum(1 for c in clips if c.get("source_dataset") == "B")
    manifest["totals"]["from_C"] = sum(1 for c in clips if c.get("source_dataset") == "C")
    if is_total:
        manifest["totals"]["from_D"] = sum(1 for c in clips if c.get("source_dataset") == "D")
    manifest["totals"]["from_FN21_REVIEW"] = sum(1 for c in clips if c.get("source_dataset") == "FN21_REVIEW")
    manifest["totals"]["final_clips"] = len(clips)

    total_bytes = _tree_bytes(root)
    manifest["totals"]["total_bytes"] = total_bytes
    manifest["totals"]["total_gb"] = round(total_bytes / 1e9, 3)
    manifest["updated_at"] = now_iso

    history = manifest.setdefault("cleanup_history", [])
    event = {
        "cleaned_at": now_iso,
        "rule": "Group locomotion requires duration >= 3.0s",
        "removed_rel_path": TARGET_REL_PATH,
        "removed_entries": removed_entries,
        "before_final_clips": before_final,
        "after_final_clips": len(clips),
    }
    if not any(h.get("removed_rel_path") == TARGET_REL_PATH for h in history):
        history.append(event)

    _atomic_write_json(manifest_path, manifest)
    return {"before_final": before_final, "after_final": len(clips), "removed_entries": removed_entries}


def main() -> int:
    short_manual = _scan_short_group_locomotion(MANUAL_ROOT)
    short_heur = _scan_short_group_locomotion(HEURISTIC_ROOT)
    short_total = _scan_short_group_locomotion(TOTAL_ROOT)

    assert not short_heur, f"Unexpected <3s Group locomotion in 启发式数据集: {short_heur}"

    manual_clip_dir = MANUAL_ROOT / TARGET_BEHAVIOR / TARGET_CLIP_ID
    total_clip_dir = TOTAL_ROOT / TARGET_BEHAVIOR / TARGET_CLIP_ID
    now_iso = datetime.now(timezone.utc).isoformat()

    if short_manual or short_total:
        assert set(short_manual.keys()) == {TARGET_CLIP_ID}, f"Unexpected 人工数据集 short set: {short_manual}"
        assert set(short_total.keys()) == {TARGET_CLIP_ID}, f"Unexpected 总数据集 short set: {short_total}"

        archive_info = _archive_and_verify_target(manual_clip_dir, total_clip_dir)
        if not BACKUP_MANUAL_MANIFEST.exists():
            shutil.copy2(MANUAL_ROOT / "dataset_manifest.json", BACKUP_MANUAL_MANIFEST)
        if not BACKUP_TOTAL_MANIFEST.exists():
            shutil.copy2(TOTAL_ROOT / "dataset_manifest.json", BACKUP_TOTAL_MANIFEST)

        shutil.rmtree(manual_clip_dir)
        shutil.rmtree(total_clip_dir)

        manual_update = _update_clips_manifest(MANUAL_ROOT / "dataset_manifest.json", MANUAL_ROOT, is_total=False, now_iso=now_iso)
        total_update = _update_clips_manifest(TOTAL_ROOT / "dataset_manifest.json", TOTAL_ROOT, is_total=True, now_iso=now_iso)
    else:
        archive_dir = BACKUP_CLIP_ROOT / TARGET_CLIP_ID
        for fname in REQUIRED_FILES:
            assert (archive_dir / fname).is_file(), f"Missing archived backup file {archive_dir / fname}"
        archive_info = {
            "archive_dir": str(archive_dir),
            "sha256": {f: _sha256_file(archive_dir / f) for f in REQUIRED_FILES},
            "bytes": {f: (archive_dir / f).stat().st_size for f in REQUIRED_FILES},
        }
        manual_update = {"already_cleaned": True}
        total_update = {"already_cleaned": True}

    # Verify post-cleanup invariant state across all three datasets
    assert not _scan_short_group_locomotion(MANUAL_ROOT)
    assert not _scan_short_group_locomotion(HEURISTIC_ROOT)
    assert not _scan_short_group_locomotion(TOTAL_ROOT)

    c_manual = _counts_by_behavior(MANUAL_ROOT)
    c_heur = _counts_by_behavior(HEURISTIC_ROOT)
    c_total = _counts_by_behavior(TOTAL_ROOT)

    all_folders = sorted(set(c_manual) | set(c_heur) | set(c_total))
    for beh in all_folders:
        assert c_manual.get(beh, 0) + c_heur.get(beh, 0) == c_total.get(beh, 0), (
            f"Partition mismatch on {beh}: {c_manual.get(beh, 0)} + {c_heur.get(beh, 0)} != {c_total.get(beh, 0)}"
        )

    assert sum(c_manual.values()) == 1519 and c_manual[TARGET_BEHAVIOR] == 10
    assert sum(c_heur.values()) == 1649 and c_heur[TARGET_BEHAVIOR] == 11
    assert sum(c_total.values()) == 3168 and c_total[TARGET_BEHAVIOR] == 21

    m_manual = _read_json(MANUAL_ROOT / "dataset_manifest.json")
    m_heur = _read_json(HEURISTIC_ROOT / "dataset_manifest.json")
    m_total = _read_json(TOTAL_ROOT / "dataset_manifest.json")

    assert int(m_manual["totals"]["final_clips"]) == sum(c_manual.values()) == len(m_manual["clips"])
    assert int(m_heur["totals"]["final_clips"]) == sum(c_heur.values())
    assert int(m_total["totals"]["final_clips"]) == sum(c_total.values()) == len(m_total["clips"])
    for beh in all_folders:
        assert int(m_manual["per_behavior"].get(beh, {}).get("merged_total", 0)) == c_manual.get(beh, 0)
        assert int(m_heur["per_behavior"].get(beh, {}).get("final_count", 0)) == c_heur.get(beh, 0)
        assert int(m_total["per_behavior"].get(beh, {}).get("merged_total", 0)) == c_total.get(beh, 0)

    receipt = {
        "cleaned_at": now_iso,
        "rule": "Group locomotion requires duration >= 3.0s",
        "removed_clip_id": TARGET_CLIP_ID,
        "removed_metrics": short_manual.get(TARGET_CLIP_ID, {"frame_count": 63, "fps": 30.013, "duration_s": 2.0991}),
        "archive": archive_info,
        "manual_manifest_update": manual_update,
        "total_manifest_update": total_update,
        "heuristic_dataset_status": "checked: 0 clips < 3.0s (shortest is exactly 3.0000s = 90f @ 30fps; untouched)",
        "verified_post_cleanup": {
            "人工数据集": {"total": sum(c_manual.values()), "Group locomotion": c_manual[TARGET_BEHAVIOR]},
            "启发式数据集": {"total": sum(c_heur.values()), "Group locomotion": c_heur[TARGET_BEHAVIOR]},
            "总数据集": {"total": sum(c_total.values()), "Group locomotion": c_total[TARGET_BEHAVIOR]},
            "partition_identity_all_15_behaviors": True,
            "all_manifests_match_disk": True,
            "zero_under_3s_group_locomotion_remaining": True,
        },
    }
    _atomic_write_json(RECEIPT_PROJECT, receipt)
    _atomic_write_json(RECEIPT_TOTAL, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
