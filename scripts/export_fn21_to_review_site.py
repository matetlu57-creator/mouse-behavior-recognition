"""Export the 21 flagged Train negative samples (potential unannotated Social clustering / missing-endpoint)
into an immutable local review archive for F:\\behavior harness's archive_review web UI.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle
import re
import shutil
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CACHE = PROJECT_ROOT / "runs" / "group_v2" / "cache" / "train_samples.pkl"
TRAIN_RAW_ROOT = Path(r"F:\人工数据集")

HARNESS_ROOT = Path(r"F:\behavior harness")
ARCHIVE_BASE = HARNESS_ROOT / "outputs" / "archive_review_group_v3_fn21"
ARCHIVE_DIR = ARCHIVE_BASE / "archive"
REVIEWS_DIR = HARNESS_ROOT / "outputs" / "archive_reviews" / "group_v3_fn21"
PORT = 8773


def _sanitize_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def _normalize_tracks(raw_tracks: Any, frame_count: int, fps: float) -> list[dict[str, Any]]:
    frames_list = raw_tracks if isinstance(raw_tracks, list) else raw_tracks.get("frames", [])
    by_idx: dict[int, list[dict[str, Any]]] = {}
    raw_nums: list[int] = []
    for item in frames_list:
        if isinstance(item, dict) and "frame" in item:
            raw_nums.append(int(item["frame"]))

    offset = 0
    if raw_nums and min(raw_nums) > 0 and max(raw_nums) >= frame_count:
        offset = min(raw_nums)

    for pos, item in enumerate(frames_list):
        if not isinstance(item, dict):
            continue
        raw_f = int(item.get("frame", pos)) - offset
        if 0 <= raw_f < frame_count:
            dets = []
            for d in item.get("detections", []) or []:
                if isinstance(d, dict) and "track_id" in d and "box" in d:
                    det_out: dict[str, Any] = {
                        "track_id": int(d["track_id"]),
                        "box": [float(v) for v in d["box"]],
                    }
                    if "keypoints" in d and d["keypoints"] is not None:
                        det_out["keypoints"] = d["keypoints"]
                    if "detection_confidence" in d and d["detection_confidence"] is not None:
                        det_out["detection_confidence"] = float(d["detection_confidence"])
                    if "class_id" in d and d["class_id"] is not None:
                        det_out["class_id"] = int(d["class_id"])
                    dets.append(det_out)
            by_idx[raw_f] = dets

    normalized: list[dict[str, Any]] = []
    for i in range(frame_count):
        normalized.append(
            {
                "frame": i,
                "time": round(float(i / max(fps, 1.0)), 6),
                "detections": by_idx.get(i, []),
            }
        )
    return normalized


def find_flagged_21(train_samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for idx, s in enumerate(train_samples):
        if int(s.get("label_id", -1)) != 0:
            continue
        c = s["center_xy"].astype(np.float32)
        m = s["valid_mask"].astype(bool)
        k_cnt, t_len = c.shape[:2]
        diff = c[:, None, :, :] - c[None, :, :, :]
        d_ij = np.linalg.norm(diff, axis=-1) * 4.75
        tri = np.triu(np.ones((k_cnt, k_cnt), dtype=bool), k=1)[..., None]
        pm = (m[:, None, :] & m[None, :, :]) & tri
        q = max(2, t_len // 4)
        st_mask = pm[:, :, :q]
        en_mask = pm[:, :, -q:]
        ds = float(d_ij[:, :, :q][st_mask].mean()) if st_mask.any() else 0.0
        end_missing = not bool(en_mask.any())
        de = float(d_ij[:, :, -q:][en_mask].mean()) if not end_missing else 0.0
        dur = float(s["duration_s"])
        dd = de - ds
        if dur >= 3.0 and ds >= 12.0 and de <= 12.0 and dd <= -5.0:
            hits.append(
                {
                    "cache_index": idx,
                    "clip_id": str(s["clip_id"]),
                    "source_folder": str(s.get("source_folder", "")),
                    "hard_neg_type": str(s.get("hard_neg_type", "")),
                    "mouse_ids": [int(x) for x in s.get("mouse_ids", [])],
                    "duration_s": dur,
                    "ds_cm": ds,
                    "de_cm": de,
                    "delta_cm": dd,
                    "end_missing": end_missing,
                }
            )
    return hits


def main() -> int:
    if not TRAIN_CACHE.is_file():
        raise FileNotFoundError(f"Missing cache file: {TRAIN_CACHE}")
    with TRAIN_CACHE.open("rb") as f:
        train_samples = pickle.load(f)

    flagged = find_flagged_21(train_samples)
    if len(flagged) != 21:
        raise RuntimeError(f"Expected 21 flagged samples, found {len(flagged)}")

    # Rebuild a fresh archive cleanly
    if ARCHIVE_DIR.exists():
        shutil.rmtree(ARCHIVE_DIR)
    (ARCHIVE_DIR / "clips").mkdir(parents=True, exist_ok=True)
    REVIEWS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_samples: list[dict[str, Any]] = []
    export_rows: list[dict[str, Any]] = []

    for i, rec in enumerate(flagged, start=1):
        clip_rel = Path(rec["clip_id"])
        src_dir = TRAIN_RAW_ROOT / clip_rel
        for req in ("clip.mp4", "tracks.json", "metadata.json"):
            if not (src_dir / req).is_file():
                raise FileNotFoundError(f"Missing {req} in source clip dir: {src_dir}")

        out_id = _sanitize_id(f"fn{i:02d}_{rec['source_folder']}_{clip_rel.name}")
        dst_dir = ARCHIVE_DIR / "clips" / out_id
        dst_dir.mkdir(parents=True, exist_ok=True)

        # Copy clip.mp4 unchanged
        shutil.copy2(src_dir / "clip.mp4", dst_dir / "clip.mp4")

        # Load source metadata.json & tracks.json
        src_meta = json.loads((src_dir / "metadata.json").read_text(encoding="utf-8-sig"))
        src_tracks = json.loads((src_dir / "tracks.json").read_text(encoding="utf-8-sig"))

        clip_info = dict(src_meta.get("clip", {}))
        fps = float(clip_info.get("fps") or 30.0)
        width = int(clip_info.get("width") or 1920)
        height = int(clip_info.get("height") or 1080)
        frame_count = int(clip_info.get("frame_count") or len(src_tracks))
        clip_info.update({"fps": fps, "width": width, "height": height, "frame_count": frame_count})

        raw_source = dict(src_meta.get("source", {}))
        raw_src_clip = raw_source.get("clip", raw_source) if isinstance(raw_source, dict) else {}
        start_frame = int(raw_src_clip.get("start_frame", 0))
        end_frame = int(raw_src_clip.get("end_frame", max(0, frame_count - 1)))
        start_time = float(raw_src_clip.get("start_time", 0.0))
        end_time = float(raw_src_clip.get("end_time", frame_count / max(fps, 1.0)))
        video_filename = str(raw_source.get("video_filename", f"{clip_rel.name}.mp4"))

        source_payload = {
            **raw_source,
            "video_filename": video_filename,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_time": start_time,
            "end_time": end_time,
        }

        note_tag = (
            "[注: 末段轨迹缺失导致 de=0.0，非真实收敛]"
            if rec["end_missing"]
            else "[注: 物理上存在明显远->近收敛，疑似未标注 Social clustering]"
        )
        evidence = (
            f"原文件夹: {rec['source_folder']} | 负样本类型: {rec['hard_neg_type']} | "
            f"候选鼠 ID: {rec['mouse_ids']} | 窗口时长: {rec['duration_s']:.1f}s | "
            f"间距变化: {rec['ds_cm']:.1f}cm -> {rec['de_cm']:.1f}cm ({rec['delta_cm']:+.1f}cm) {note_tag}"
        )
        refine_notes = (
            f"来源 clip_id={rec['clip_id']}；原训练缓存中被标为 none，"
            f"请重点查看画面中目标 ID {rec['mouse_ids']} 是否发生社会聚集 (Social clustering)。"
        )

        out_meta = {
            **src_meta,
            "clip": clip_info,
            "source": source_payload,
            "provenance": {
                "analysis_provenance": {
                    "model": "group_v3_fn_audit",
                    "input_event_frame_range": {"start": 0, "end": frame_count},
                    "candidate": {
                        "confidence": "low" if rec["end_missing"] else "medium",
                        "visible_evidence_summary": evidence,
                        "refine_notes": refine_notes,
                        "participants_complete": not rec["end_missing"],
                    },
                }
            },
        }
        out_ann = {
            "behavior": "Social clustering",
            "mouse_ids": rec["mouse_ids"],
        }
        norm_tracks = _normalize_tracks(src_tracks, frame_count=frame_count, fps=fps)

        (dst_dir / "annotation.json").write_text(json.dumps(out_ann, ensure_ascii=False, indent=2), encoding="utf-8")
        (dst_dir / "metadata.json").write_text(json.dumps(out_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        (dst_dir / "tracks.json").write_text(json.dumps(norm_tracks, ensure_ascii=False), encoding="utf-8")

        manifest_samples.append(
            {
                "output_id": out_id,
                "files": [
                    {"path": f"clips/{out_id}/annotation.json"},
                    {"path": f"clips/{out_id}/metadata.json"},
                    {"path": f"clips/{out_id}/tracks.json"},
                    {"path": f"clips/{out_id}/clip.mp4"},
                ],
            }
        )
        export_rows.append({"idx": i, "output_id": out_id, **rec})

    manifest = {
        "run_id": "group_v3_social_clustering_fn_audit_21",
        "samples": manifest_samples,
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    (ARCHIVE_DIR / "manifest.json").write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    # Write convenience one-click launcher scripts matching archive_review_argon_20261101
    open_py = ARCHIVE_BASE / "open_review.py"
    open_py.write_text(
        f'''"""One-click local launcher for the 21 Social clustering FN audit clips."""

import json
import subprocess
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = "http://127.0.0.1:{PORT}/"
SHA = "{manifest_sha}"


def ready():
    try:
        with urllib.request.urlopen(URL + "api/review", timeout=1) as response:
            return json.load(response).get("archive_manifest_sha256") == SHA
    except (OSError, ValueError, urllib.error.URLError):
        return False


if not ready():
    archive = Path(__file__).resolve().with_name("archive")
    reviews = ROOT / "outputs" / "archive_reviews" / "group_v3_fn21"
    with Path(__file__).with_name("launcher.log").open("a", encoding="utf-8") as log:
        subprocess.Popen(
            [
                str(ROOT / ".venv/Scripts/python.exe"),
                str(ROOT / "scripts/serve_archive_review.py"),
                "--archive", str(archive),
                "--reviews-dir", str(reviews),
                "--port", "{PORT}",
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    for _ in range(30):
        if ready():
            break
        time.sleep(0.3)
if ready():
    webbrowser.open(URL)
else:
    input("Review server could not start. Check port {PORT}. Press Enter to close.")
''',
        encoding="utf-8",
    )
    open_cmd = ARCHIVE_BASE / "open_review.cmd"
    open_cmd.write_text('@echo off\r\n"%~dp0..\\..\\.venv\\Scripts\\python.exe" "%~dp0open_review.py"\r\n', encoding="utf-8")

    (ARCHIVE_BASE / "export_summary.json").write_text(
        json.dumps(
            {
                "count": len(export_rows),
                "manifest_sha256": manifest_sha,
                "archive_dir": str(ARCHIVE_DIR),
                "reviews_dir": str(REVIEWS_DIR),
                "port": PORT,
                "samples": export_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Exported {len(export_rows)} clips to {ARCHIVE_DIR}")
    print(f"Manifest SHA256: {manifest_sha}")
    print(f"Reviews dir: {REVIEWS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
