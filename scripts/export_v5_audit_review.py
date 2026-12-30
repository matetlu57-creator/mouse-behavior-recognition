"""Export the 206 high-confidence V5 OOF discrepancies (fusion_ens2 conf >= 0.80 & pred != label)
into a zero-copy, read-only local review queue for human label auditing.

Never modifies F:\\总数据集, F:\\二次启发式数据集, or historical V1-V5 runs.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
import zipfile
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TOTAL_ROOT = Path(r"F:\总数据集")
HEUR2_ROOT = Path(r"F:\二次启发式数据集")
V5_RUN_ROOT = PROJECT_ROOT / "runs" / "v5_unified"
DEFAULT_OUT_DIR = PROJECT_ROOT / "reviews" / "v5_audit_206"
DEFAULT_PORT = 8785

CLASS_NAMES = ("grooming", "rear_climb", "static", "other")
SOCIAL_BEHAVIORS = frozenset(
    {
        "Approach",
        "Dispersal",
        "Snout-head_contact",
        "Snout-rear_contact",
        "Attack",
        "Chasing",
        "Group locomotion",
    }
)
CLASS_LABELS_ZH = {
    0: "理毛 (Grooming)",
    1: "站立/爬墙 (Rearing)",
    2: "静止 (Static)",
    3: "其他 (Other)",
}
MAX_FRAMES_CAP = 360


def _index_disk_clips() -> tuple[dict[str, Path], dict[str, Path]]:
    total_map: dict[str, Path] = {}
    manifest_total = json.loads((TOTAL_ROOT / "dataset_manifest.json").read_text(encoding="utf-8"))
    for c in manifest_total["clips"]:
        total_map[f"TOTAL::{c['behavior']}::{c['clip_id']}"] = TOTAL_ROOT / c["rel_path"]

    heur2_map: dict[str, Path] = {}
    with (HEUR2_ROOT / "manifest.csv").open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            heur2_map[f"HEUR2::{r['behavior']}::{r['clip_id']}"] = HEUR2_ROOT / r["rel_path"]
    return total_map, heur2_map


def _normalize_tracks_for_overlay(
    raw_tracks: Any,
    *,
    frame_count: int,
    target_ids_priority: list[int],
) -> dict[str, Any]:
    """Extract compact per-frame target box, keypoints, and secondary participant boxes."""
    frames_list = raw_tracks if isinstance(raw_tracks, list) else raw_tracks.get("frames", [])
    raw_nums = [int(item["frame"]) for item in frames_list if isinstance(item, dict) and "frame" in item]
    offset = 0
    if raw_nums and min(raw_nums) > 0 and max(raw_nums) >= frame_count:
        offset = min(raw_nums)

    all_tids: set[int] = set()
    by_idx: dict[int, list[dict[str, Any]]] = {}
    for pos, item in enumerate(frames_list):
        if not isinstance(item, dict):
            continue
        fi = int(item.get("frame", pos)) - offset
        if 0 <= fi < frame_count:
            dets = item.get("detections") or []
            by_idx[fi] = dets
            for d in dets:
                if isinstance(d, dict) and "track_id" in d:
                    all_tids.add(int(d["track_id"]))

    # Match build_v4_corpus.py exact target_mouse_id selection
    tid = next((cand for cand in target_ids_priority if cand in all_tids), None)
    if tid is None and target_ids_priority:
        tid = int(target_ids_priority[0])
    other_part_ids = [int(x) for x in target_ids_priority if int(x) != tid]

    target_boxes: list[list[float] | None] = [None] * frame_count
    target_kps: list[list[list[float]] | None] = [None] * frame_count
    other_boxes: list[list[list[float]]] = [[] for _ in range(frame_count)]
    neighbor_boxes: list[list[list[float]]] = [[] for _ in range(frame_count)]

    det_indices: list[int] = []
    for fi in range(frame_count):
        dets = by_idx.get(fi, [])
        for d in dets:
            if not isinstance(d, dict) or "track_id" not in d or "box" not in d:
                continue
            dtid = int(d["track_id"])
            box = [round(float(v), 1) for v in d["box"][:4]]
            if tid is not None and dtid == tid:
                target_boxes[fi] = box
                det_indices.append(fi)
                kps = d.get("keypoints")
                if isinstance(kps, list) and len(kps) == 7:
                    target_kps[fi] = [[round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 2)] for p in kps]
            elif dtid in other_part_ids:
                other_boxes[fi].append([dtid, *box])
            else:
                neighbor_boxes[fi].append([dtid, *box])

    if frame_count > MAX_FRAMES_CAP and det_indices:
        mid_f = det_indices[len(det_indices) // 2]
        st_w = max(0, min(frame_count - MAX_FRAMES_CAP, mid_f - MAX_FRAMES_CAP // 2))
        en_w = st_w + MAX_FRAMES_CAP
    else:
        st_w, en_w = 0, frame_count

    return {
        "target_mouse_id": tid,
        "other_participant_ids": other_part_ids,
        "target_detected_frames": len(det_indices),
        "eval_window": [st_w, en_w],
        "target_boxes": target_boxes,
        "target_kps": target_kps,
        "other_boxes": other_boxes,
        "neighbor_boxes": neighbor_boxes,
    }


def _load_oof_predictions(run_root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    z1_path = run_root / "v5_route1_multimodal_deploy.zip"
    z2_path = run_root / "v5_route2_vision_deploy.zip"
    if not z1_path.is_file() or not z2_path.is_file():
        raise FileNotFoundError(f"Missing V5 deploy zips in {run_root}")
    with zipfile.ZipFile(z1_path, "r") as z1:
        n1 = next(n for n in z1.namelist() if "oof_ens2" in n)
        r1_oof = torch.load(io.BytesIO(z1.read(n1)), map_location="cpu", weights_only=False)
    with zipfile.ZipFile(z2_path, "r") as z2:
        n2 = next(n for n in z2.namelist() if "oof_convnext" in n)
        r2_oof = torch.load(io.BytesIO(z2.read(n2)), map_location="cpu", weights_only=False)
    r2_map = {r["sample_uid"]: r for r in r2_oof}
    return r1_oof, r2_map


def export_audit_queue(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    run_root: Path = V5_RUN_ROOT,
    conf_threshold: float = 0.80,
    fusion_alpha: float = 0.60,
    exclude_social: bool = True,
    port: int = DEFAULT_PORT,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_cache_dir = out_dir / "tracks_overlay"
    tracks_cache_dir.mkdir(parents=True, exist_ok=True)
    for stale in tracks_cache_dir.glob("*.json"):
        stale.unlink(missing_ok=True)

    total_map, heur2_map = _index_disk_clips()
    r1_oof, r2_map = _load_oof_predictions(run_root)

    raw_flagged: list[dict[str, Any]] = []
    excluded_social_by_beh: Counter = Counter()
    for r1 in r1_oof:
        uid = str(r1["sample_uid"])
        r2 = r2_map[uid]
        pf1 = np.asarray(r1["probs_frame"], dtype=np.float64)
        pf2 = np.asarray(r2["probs_frame"], dtype=np.float64)
        # Align lengths if needed (frame counts match in V5, safeguard anyway)
        if pf1.shape[0] != pf2.shape[0]:
            idx_map = np.linspace(0, pf2.shape[0] - 1, pf1.shape[0]).round().astype(int)
            pf2_aligned = pf2[idx_map]
        else:
            pf2_aligned = pf2
        pf_fus = fusion_alpha * pf1 + (1.0 - fusion_alpha) * pf2_aligned

        p1 = pf1.mean(axis=0)
        p2 = pf2.mean(axis=0)
        pf = fusion_alpha * p1 + (1.0 - fusion_alpha) * p2

        y = int(r1["label_4way"])
        pred = int(np.argmax(pf))
        conf = float(pf[pred])
        if y == pred or conf < conf_threshold:
            continue

        raw_beh = str(r1["behavior"])
        if exclude_social and raw_beh in SOCIAL_BEHAVIORS:
            excluded_social_by_beh[raw_beh] += 1
            continue

        clip_dir = total_map.get(uid) or heur2_map.get(uid)
        if clip_dir is None or not (clip_dir / "clip.mp4").is_file():
            raise FileNotFoundError(f"Missing clip.mp4 on disk for {uid}: {clip_dir}")

        is_pure_grs = (y in (0, 1, 2)) and (pred in (0, 1, 2))
        audit_group = "pure_grs" if is_pure_grs else "grs_to_other"
        priority_rank = 0 if is_pure_grs else 1

        raw_flagged.append(
            {
                "r1": r1,
                "clip_dir": clip_dir,
                "p1": p1,
                "p2": p2,
                "pf": pf,
                "pf_fus": pf_fus,
                "y": y,
                "pred": pred,
                "conf": conf,
                "audit_group": audit_group,
                "priority_rank": priority_rank,
            }
        )

    # Prioritize core pure-individual G/R/S conflicts (#1..#98) before G/R/S->Other (#99..#185)
    raw_flagged.sort(
        key=lambda x: (x["priority_rank"], -x["conf"], x["r1"]["session_id"], x["r1"]["sample_uid"])
    )

    items: list[dict[str, Any]] = []
    pair_counts: Counter = Counter()
    sess_counts: Counter = Counter()
    ds_counts: Counter = Counter()
    group_counts: Counter = Counter()

    for idx, entry in enumerate(raw_flagged, start=1):
        r1 = entry["r1"]
        clip_dir: Path = entry["clip_dir"]
        ann = json.loads((clip_dir / "annotation.json").read_text(encoding="utf-8-sig"))
        meta = json.loads((clip_dir / "metadata.json").read_text(encoding="utf-8-sig"))
        tr_raw = json.loads((clip_dir / "tracks.json").read_text(encoding="utf-8-sig"))

        clip_meta = meta.get("clip", {})
        fps = float(clip_meta.get("fps") or 30.0)
        width = int(clip_meta.get("width") or 1920)
        height = int(clip_meta.get("height") or 1080)
        tr_len = len(tr_raw) if isinstance(tr_raw, list) else len(tr_raw.get("frames", []))
        frame_count = int(clip_meta.get("frame_count") or tr_len or entry["pf_fus"].shape[0])

        raw_mids = ann.get("mouse_ids") or []
        mids = [int(m) for m in raw_mids]
        overlay = _normalize_tracks_for_overlay(
            tr_raw,
            frame_count=frame_count,
            target_ids_priority=mids,
        )

        # Compact timeline probabilities (at most 90 bins for snappy browser rendering)
        pf_fus = entry["pf_fus"]
        if pf_fus.shape[0] > 90:
            sel = np.linspace(0, pf_fus.shape[0] - 1, 90).round().astype(int)
            timeline = np.round(pf_fus[sel], 3).tolist()
        else:
            timeline = np.round(pf_fus, 3).tolist()

        overlay_payload = {
            "idx": idx,
            "sample_uid": str(r1["sample_uid"]),
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "target_mouse_id": overlay["target_mouse_id"],
            "other_participant_ids": overlay["other_participant_ids"],
            "eval_window": overlay["eval_window"],
            "target_boxes": overlay["target_boxes"],
            "target_kps": overlay["target_kps"],
            "other_boxes": overlay["other_boxes"],
            "timeline_probs": timeline,
        }
        (tracks_cache_dir / f"{idx:03d}.json").write_text(
            json.dumps(overlay_payload, separators=(",", ":")),
            encoding="utf-8",
        )

        p1 = entry["p1"]
        p2 = entry["p2"]
        pf = entry["pf"]
        y = entry["y"]
        pred = entry["pred"]
        pair_key = f"{CLASS_NAMES[y]}->{CLASS_NAMES[pred]}"
        pair_counts[pair_key] += 1
        sess_counts[str(r1["session_id"])] += 1
        ds_counts[str(r1["dataset"])] += 1
        group_counts[entry["audit_group"]] += 1

        tags_raw = r1.get("tags") or {}
        active_tags = [k for k, v in tags_raw.items() if bool(v)]

        items.append(
            {
                "idx": idx,
                "audit_group": entry["audit_group"],
                "sample_uid": str(r1["sample_uid"]),
                "roi_key": str(r1["roi_key"]),
                "dataset": str(r1["dataset"]),
                "session_id": str(r1["session_id"]),
                "source_video": str(r1.get("source_video", "")),
                "clip_id": str(r1["clip_id"]),
                "clip_dir": str(clip_dir),
                "lighting": str(r1.get("lighting", "unknown")),
                "v5_fold": int(r1["v5_fold"]),
                "in_v4_val_ood_clean": bool(r1.get("in_v4_val_ood_clean", False)),
                "in_v4_val_total_ood": bool(r1.get("in_v4_val_total_ood", False)),
                "orig_behavior": str(r1["behavior"]),
                "orig_4way": y,
                "orig_4way_name": CLASS_NAMES[y],
                "pred_4way": pred,
                "pred_4way_name": CLASS_NAMES[pred],
                "pair_key": pair_key,
                "fusion_conf": round(entry["conf"], 4),
                "fusion_probs": [round(float(v), 4) for v in pf],
                "r1_probs": [round(float(v), 4) for v in p1],
                "r2_probs": [round(float(v), 4) for v in p2],
                "r1_pred": int(np.argmax(p1)),
                "r2_pred": int(np.argmax(p2)),
                "r1_r2_agree": bool(int(np.argmax(p1)) == int(np.argmax(p2))),
                "target_mouse_id": overlay["target_mouse_id"],
                "other_participant_ids": overlay["other_participant_ids"],
                "frame_count": frame_count,
                "fps": round(fps, 3),
                "duration_s": round(frame_count / max(fps, 1.0), 2),
                "width": width,
                "height": height,
                "eval_window": overlay["eval_window"],
                "tags": active_tags,
            }
        )

    queue_payload = {
        "schema_version": "v5_audit_queue_v2_pure_individual",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_model": "fusion_ens2_convnext_v5",
        "fusion_alpha": fusion_alpha,
        "conf_threshold": conf_threshold,
        "exclude_social": exclude_social,
        "excluded_social_total": int(sum(excluded_social_by_beh.values())),
        "excluded_social_by_behavior": dict(excluded_social_by_beh.most_common()),
        "total_items": len(items),
        "by_group": dict(group_counts),
        "by_dataset": dict(ds_counts),
        "by_pair": dict(pair_counts.most_common()),
        "by_session": dict(sess_counts.most_common()),
        "items": items,
    }
    queue_path = out_dir / "audit_queue.json"
    queue_path.write_text(json.dumps(queue_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write convenient one-click launcher scripts (Python + Windows .cmd)
    open_py = out_dir / "open_review.py"
    open_py.write_text(
        f'''"""One-click launcher for the V5 206-clip label audit web UI."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(r"{PROJECT_ROOT}")
REVIEW_DIR = Path(__file__).resolve().parent
URL = "http://127.0.0.1:{port}/"


def is_ready() -> bool:
    try:
        with urllib.request.urlopen(URL + "api/health", timeout=1.0) as resp:
            data = json.load(resp)
            return bool(data.get("ok")) and int(data.get("total_items", 0)) == {len(items)}
    except (OSError, ValueError, urllib.error.URLError):
        return False


if not is_ready():
    with (REVIEW_DIR / "server.log").open("a", encoding="utf-8") as log:
        subprocess.Popen(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "serve_v5_audit_review.py"),
                "--review-dir",
                str(REVIEW_DIR),
                "--port",
                "{port}",
            ],
            cwd=str(PROJECT_ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    for _ in range(30):
        if is_ready():
            break
        time.sleep(0.25)

if is_ready():
    webbrowser.open(URL)
else:
    print("Review server failed to start on", URL)
''',
        encoding="utf-8",
    )

    open_cmd = out_dir / "open_review.cmd"
    open_cmd.write_text(
        f'@echo off\r\nset PYTHONUTF8=1\r\n"D:\\Anaconda3\\envs\\pytorch\\python.exe" "%~dp0open_review.py"\r\n',
        encoding="utf-8",
    )

    return {
        "ok": True,
        "out_dir": str(out_dir),
        "queue_path": str(queue_path),
        "total_items": len(items),
        "excluded_social_total": int(sum(excluded_social_by_beh.values())),
        "excluded_social_by_behavior": dict(excluded_social_by_beh.most_common()),
        "by_group": dict(group_counts),
        "by_dataset": dict(ds_counts),
        "by_pair": dict(pair_counts.most_common()),
        "top_sessions": sess_counts.most_common(6),
        "port": port,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--run-root", type=Path, default=V5_RUN_ROOT)
    parser.add_argument("--conf-threshold", type=float, default=0.80)
    parser.add_argument("--fusion-alpha", type=float, default=0.60)
    parser.add_argument("--include-social", action="store_true")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    res = export_audit_queue(
        out_dir=args.out_dir,
        run_root=args.run_root,
        conf_threshold=args.conf_threshold,
        fusion_alpha=args.fusion_alpha,
        exclude_social=not args.include_social,
        port=args.port,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
