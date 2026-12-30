"""Build unified zero-leakage V4 dual-route corpus locally (CPU only, datasets strictly read-only).

Optimizations:
  - Streams 160x160 wall-preserving (4.6x body scale) grayscale ROI patches directly to VideoWriter
    (never buffers full 1080p frames in RAM -> peak worker RAM < 10 MB!).
  - Stores ROIs at native 15 FPS (ROI_STRIDE=2), matching both Route 1 anchor sampling and Route 2
    tube sampling (2.13s = 32 frames at 15 FPS), while keeping 132-dim features_v4 at full 30 FPS.
  - Keeps the 11 clean 4-class behaviors (Grooming, Rearing, Static + 8 active negatives), skipping
    ambiguous resting group states (Huddling/Social clustering/Together/Isolation).
  - Resumable sharded writes under staging_v4/shards/, merged into staging_v4/{corpus_v4_meta.pt.gz,
    roi_v4_gray160.tar, v4_code_bundle.zip, corpus_v4_summary.json}.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import gzip
import io
import json
from pathlib import Path
import re
import tarfile
import time
from typing import Any
import zipfile

import cv2
import numpy as np
import torch

from mouse_behavior.data import load_clip
from mouse_behavior.eval_v4 import tag_hard_case_subsets
from mouse_behavior.features_v3 import (
    compute_clip_scale_and_social_v3,
    compute_wall_context_v3,
    smooth_heading_circular,
)
from mouse_behavior.features_v4 import (
    BEHAVIOR_TO_4WAY_V4,
    extract_features_v4,
)

TOTAL_ROOT = Path(r"F:\总数据集")
HEUR2_ROOT = Path(r"F:\二次启发式数据集")
OUT_DIR = Path(r"f:\deeplearn mouse\staging_v4")
REPO_ROOT = Path(r"f:\deeplearn mouse")

OVERLAP_SOURCE_VIDEOS = frozenset(
    {
        "session_20261110_145103_218.mp4",
        "session_20261110_155543_239.mp4",
    }
)
ROI_SIZE = 160
ROI_FOV_MULT = 4.6
ROI_STRIDE = 2  # 30 FPS -> 15 FPS stored ROI (exact match for Route 1 anchors & Route 2 tube stride=2)
MAX_NEIGHBORS = 8
MAX_FRAMES_CAP = 360  # 12s centered window for extreme outliers


def _normalize_session(source_video: str) -> str:
    s = re.sub(r"_part\d+\.mp4$", "", source_video.strip())
    return re.sub(r"\.mp4$", "", s)


def _infer_lighting(source_video: str) -> str:
    low = source_video.lower()
    if "_dark" in low:
        return "dark"
    if "_bright" in low:
        return "bright"
    return "unknown"


def _crop_gray_patch(gray: np.ndarray, cx: float, cy: float, side_px: int, out_size: int) -> np.ndarray:
    h, w = gray.shape[:2]
    half = side_px // 2
    x1 = int(round(cx)) - half
    y1 = int(round(cy)) - half
    x2, y2 = x1 + side_px, y1 + side_px
    pl, pt = max(0, -x1), max(0, -y1)
    pr, pb = max(0, x2 - w), max(0, y2 - h)
    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(w, x2), min(h, y2)
    if sx2 <= sx1 or sy2 <= sy1:
        return np.zeros((out_size, out_size), dtype=np.uint8)
    patch = gray[sy1:sy2, sx1:sx2]
    if pl or pt or pr or pb:
        patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)
    interp = cv2.INTER_AREA if patch.shape[0] > out_size else cv2.INTER_LINEAR
    return cv2.resize(patch, (out_size, out_size), interpolation=interp)


def _assign_balanced_session_folds(records: list[dict[str, Any]], n_folds: int = 3) -> dict[str, int]:
    sess_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for rec in records:
        sess_counts[rec["session_id"]][rec["label_4way"]] += 1
    ordered = sorted(
        sess_counts.items(),
        key=lambda kv: (-(kv[1][0] + kv[1][1] + kv[1][2]), -sum(kv[1]), kv[0]),
    )
    fold_loads = [[0, 0, 0, 0] for _ in range(n_folds)]
    sess_to_fold: dict[str, int] = {}
    for sess_id, cnts in ordered:
        best_f = 0
        best_cost = float("inf")
        for fi in range(n_folds):
            cand = [fold_loads[fi][c] + cnts[c] for c in range(3)]
            cost = sum(x * x for x in cand) + sum(fold_loads[fi]) * 0.05
            if cost < best_cost:
                best_cost = cost
                best_f = fi
        sess_to_fold[sess_id] = best_f
        for c in range(4):
            fold_loads[best_f][c] += cnts[c]
    for rec in records:
        sess_to_fold.setdefault(rec["session_id"], 0)
    return sess_to_fold


def _process_one_clip(task: dict[str, Any]) -> dict[str, Any]:
    cv2.setNumThreads(0)
    clip_dir = Path(task["clip_dir"])
    roi_tmp_dir = Path(task["roi_tmp_dir"])
    roi_key = task["roi_key"]
    beh = task["behavior"]
    write_roi = bool(task["write_roi"])

    clip = load_clip(
        clip_dir,
        confidence_threshold=0.2,
        feature_scale=0.05,
        max_mice=64,
        annotation_end="inclusive",
        feature_version="v1",
    )
    box_det = clip.box_detected if clip.box_detected is not None else clip.observation_mask
    ann0 = clip.annotations[0]
    mids = ann0.get("mouse_ids", [])
    if not mids:
        return {"skip": "empty_mouse_ids", "clip_dir": str(clip_dir)}
    tid = next((cand for cand in mids if cand in clip.ids), None)
    if tid is None:
        return {"skip": "target_tid_absent", "clip_dir": str(clip_dir)}
    mi = clip.ids.index(tid)
    if not box_det[mi].any():
        return {"skip": "target_never_detected", "clip_dir": str(clip_dir)}

    c_meta = clip.metadata["clip"]
    s_meta = clip.metadata.get("source", {})
    width, height = float(c_meta["width"]), float(c_meta["height"])
    fps = float(c_meta.get("fps", 30.0))
    coord_scale = max(width, height)
    source_video = str(task.get("source_video") or s_meta.get("video_filename") or "")

    t_orig = clip.n_frames
    if t_orig > MAX_FRAMES_CAP:
        det_idx = np.flatnonzero(box_det[mi])
        mid_f = int(det_idx[len(det_idx) // 2])
        st_w = max(0, min(t_orig - MAX_FRAMES_CAP, mid_f - MAX_FRAMES_CAP // 2))
        en_w = st_w + MAX_FRAMES_CAP
    else:
        st_w, en_w = 0, t_orig

    boxes_norm_full = (clip.boxes / coord_scale).astype(np.float32)
    xy_w = clip.xy[:, st_w:en_w]
    raw_xy_w = clip.raw_xy[:, st_w:en_w]
    conf_w = clip.confidence[:, st_w:en_w]
    pm_w = clip.point_mask[:, st_w:en_w]
    obs_w = clip.observation_mask[:, st_w:en_w]
    bdet_w = box_det[:, st_w:en_w]
    boxes_norm_w = boxes_norm_full[:, st_w:en_w]
    boxes_px_w = clip.boxes[:, st_w:en_w]
    ts_w = clip.timestamps[st_w:en_w] - clip.timestamps[st_w]
    t_len = en_w - st_w

    clip_scale, social_w, directed_w = compute_clip_scale_and_social_v3(
        xy_w, pm_w, obs_w, boxes_norm_w, ts_w
    )
    wall_w = compute_wall_context_v3(
        xy_w, pm_w, obs_w, boxes_norm_w, clip_scale,
        frame_bounds_norm=(width / coord_scale, height / coord_scale),
    )

    # Precompute crop centers BEFORE decoding video so we stream directly to VideoWriter (peak RAM < 10 MB!)
    clip_scale_px = max(float(clip_scale) * coord_scale, 24.0)
    crop_side_px = max(48, int(round(ROI_FOV_MULT * clip_scale_px)) // 2 * 2)
    half_px = 0.5 * float(crop_side_px)
    b_mi = boxes_px_w[mi]
    bc = 0.5 * (b_mi[:, :2] + b_mi[:, 2:])
    body_ok = pm_w[mi, :, 3] & pm_w[mi, :, 6] & obs_w[mi]
    ac = 0.5 * (raw_xy_w[mi, :, 3, :] + raw_xy_w[mi, :, 6, :])
    raw_c = np.where(body_ok[:, None], ac, bc).astype(np.float32)

    det_idx = np.flatnonzero(bdet_w[mi])
    centers = np.zeros((t_len, 2), dtype=np.float32)
    for ch in range(2):
        centers[:, ch] = np.interp(np.arange(t_len), det_idx, raw_c[det_idx, ch])
    ema = centers.copy()
    for t in range(1, t_len):
        ema[t] = 0.65 * ema[t - 1] + 0.35 * centers[t]
    centers = ema

    # Single-pass streaming decode: keep ONLY prev_gray in RAM, write 15 FPS ROI directly!
    roi_relpath = f"{roi_key}.mp4"
    roi_bytes = None
    roi_written = 0
    tp = roi_tmp_dir / f"{roi_key}.{id(task)}.tmp.mp4"
    vw = None
    if write_roi:
        vw = cv2.VideoWriter(str(tp), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps / ROI_STRIDE), (ROI_SIZE, ROI_SIZE), True)
        if not vw.isOpened():
            raise RuntimeError(f"VideoWriter failed for {tp}")

    cap = cv2.VideoCapture(str(clip_dir / "clip.mp4"))
    if st_w > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, st_w)
    vis_raw_mi = np.zeros((t_len, 8), dtype=np.float32)
    prev_gray: np.ndarray | None = None
    try:
        for f_idx in range(t_len):
            ok, fr = cap.read()
            if not ok or fr is None:
                g_cur = prev_gray if prev_gray is not None else np.zeros((int(height), int(width)), dtype=np.uint8)
            else:
                g_cur = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr

            if vw is not None and (f_idx % ROI_STRIDE == 0):
                if bdet_w[mi, f_idx]:
                    patch = _crop_gray_patch(g_cur, float(centers[f_idx, 0]), float(centers[f_idx, 1]), crop_side_px, ROI_SIZE)
                else:
                    patch = np.zeros((ROI_SIZE, ROI_SIZE), dtype=np.uint8)
                vw.write(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR))
                roi_written += 1

            if prev_gray is not None and f_idx > 0 and obs_w[mi, f_idx] and obs_w[mi, f_idx - 1]:
                gh, gw = g_cur.shape[:2]
                bx1, by1, bx2, by2 = boxes_px_w[mi, f_idx]
                x1, y1 = max(0, int(bx1)), max(0, int(by1))
                x2, y2 = min(gw, int(bx2) + 1), min(gh, int(by2) + 1)
                if x2 - x1 >= 6 and y2 - y1 >= 6:
                    c_cur = g_cur[y1:y2, x1:x2]
                    c_prv = prev_gray[y1:y2, x1:x2]
                    d_u8 = cv2.absdiff(c_cur, c_prv).astype(np.float32)
                    denom = float(c_cur.std()) + 15.0
                    b_mean = min(float(d_u8.mean()) / denom, 5.0)
                    b_std = min(float(d_u8.std()) / denom, 5.0)
                    rad = max(6, int(round(0.35 * max(x2 - x1, y2 - y1))))
                    if pm_w[mi, f_idx, 0]:
                        hx, hy = float(raw_xy_w[mi, f_idx, 0, 0]), float(raw_xy_w[mi, f_idx, 0, 1])
                    elif pm_w[mi, f_idx, 3]:
                        hx, hy = float(raw_xy_w[mi, f_idx, 3, 0]), float(raw_xy_w[mi, f_idx, 3, 1])
                    else:
                        hx, hy = 0.5 * (x1 + x2), float(y1) + 0.35 * (y2 - y1)
                    hx1, hy1 = max(0, int(hx) - rad), max(0, int(hy) - rad)
                    hx2, hy2 = min(gw, int(hx) + rad), min(gh, int(hy) + rad)
                    if hx2 - hx1 >= 4 and hy2 - hy1 >= 4:
                        hc = g_cur[hy1:hy2, hx1:hx2].astype(np.float32)
                        hd = cv2.absdiff(g_cur[hy1:hy2, hx1:hx2], prev_gray[hy1:hy2, hx1:hx2]).astype(np.float32)
                        h_diff = min(float(hd.mean()) / denom, 5.0)
                        gx = np.abs(hc[:, 1:] - hc[:, :-1])
                        gy = np.abs(hc[1:, :] - hc[:-1, :])
                        g_e = min(0.5 * (float(gx.mean()) + float(gy.mean())) / denom, 5.0)
                    else:
                        h_diff, g_e = b_mean, 0.0
                    if pm_w[mi, f_idx, 3] and pm_w[mi, f_idx, 6]:
                        bcx = 0.5 * float(raw_xy_w[mi, f_idx, 3, 0] + raw_xy_w[mi, f_idx, 6, 0])
                        bcy = 0.5 * float(raw_xy_w[mi, f_idx, 3, 1] + raw_xy_w[mi, f_idx, 6, 1])
                    else:
                        bcx, bcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    cx1, cy1 = max(0, int(bcx) - rad), max(0, int(bcy) - rad)
                    cx2, cy2 = min(gw, int(bcx) + rad), min(gh, int(bcy) + rad)
                    if cx2 - cx1 >= 4 and cy2 - cy1 >= 4:
                        bd = cv2.absdiff(g_cur[cy1:cy2, cx1:cx2], prev_gray[cy1:cy2, cx1:cx2]).astype(np.float32)
                        b_diff = min(float(bd.mean()) / denom, 5.0)
                    else:
                        b_diff = b_mean
                    vis_raw_mi[f_idx, 0] = b_mean
                    vis_raw_mi[f_idx, 1] = b_std
                    vis_raw_mi[f_idx, 2] = h_diff
                    vis_raw_mi[f_idx, 3] = b_diff
                    vis_raw_mi[f_idx, 4] = min(h_diff / (b_diff + 0.05), 5.0)
                    vis_raw_mi[f_idx, 5] = g_e
                    vis_raw_mi[f_idx, 6] = min(float(c_cur.mean()) / 255.0, 1.0)
                    vis_raw_mi[f_idx, 7] = 1.0
            prev_gray = g_cur
    finally:
        cap.release()
        if vw is not None:
            vw.release()

    if write_roi:
        roi_bytes = tp.read_bytes()
        tp.unlink(missing_ok=True)
    else:
        roi_written = (t_len + ROI_STRIDE - 1) // ROI_STRIDE

    vis_raw_w = np.zeros((len(clip.ids), t_len, 8), dtype=np.float32)
    vis_raw_w[mi] = vis_raw_mi

    f4_all = extract_features_v4(
        xy_w, conf_w, pm_w, obs_w, boxes_norm_w, ts_w,
        box_detected=bdet_w, clip_scale=clip_scale, social_context=social_w,
        directed_raw=directed_w, wall_context=wall_w, visual_raw=vis_raw_w,
        frame_bounds_norm=(width / coord_scale, height / coord_scale),
    )
    f4_mi = f4_all[mi].astype(np.float16)

    kp_crop = np.clip((raw_xy_w[mi] - centers[:, None, :]) / max(half_px, 1e-4), -1.5, 1.5)
    kp_mask = (pm_w[mi] & obs_w[mi, :, None]).astype(bool)
    kp_crop = np.where(kp_mask[..., None], kp_crop, 0.0).astype(np.float16)

    tbox_crop = np.concatenate(
        [
            (b_mi[:, :2] - centers) / max(half_px, 1e-4),
            (b_mi[:, 2:] - centers) / max(half_px, 1e-4),
        ],
        axis=-1,
    ).astype(np.float16)
    tbox_crop[~bdet_w[mi]] = -2.0

    nbox_crop = np.full((t_len, MAX_NEIGHBORS, 4), -2.0, dtype=np.float16)
    if len(clip.ids) > 1:
        for ti in range(t_len):
            if not bdet_w[mi, ti]:
                continue
            cand = []
            for oj in range(len(clip.ids)):
                if oj == mi or not bdet_w[oj, ti]:
                    continue
                ob = boxes_px_w[oj, ti]
                oc = 0.5 * (ob[:2] + ob[2:])
                d2 = float(((oc - centers[ti]) ** 2).sum())
                if d2 <= (crop_side_px * 1.1) ** 2:
                    cand.append((d2, ob))
            cand.sort(key=lambda x: x[0])
            for slot, (_, ob) in enumerate(cand[:MAX_NEIGHBORS]):
                nbox_crop[ti, slot, :2] = (ob[:2] - centers[ti]) / max(half_px, 1e-4)
                nbox_crop[ti, slot, 2:] = (ob[2:] - centers[ti]) / max(half_px, 1e-4)

    vec_body = raw_xy_w[mi, :, 3, :] - raw_xy_w[mi, :, 6, :]
    norm_body = np.linalg.norm(vec_body, axis=-1)
    bh_ok = body_ok & (norm_body > 1e-3)
    theta = np.where(bh_ok, np.arctan2(vec_body[:, 1], vec_body[:, 0]), 0.0).astype(np.float32)
    theta = smooth_heading_circular(theta, bh_ok, window=5).astype(np.float16)

    edge_frac = np.minimum(
        np.minimum(bc[:, 0] / max(width, 1.0), 1.0 - bc[:, 0] / max(width, 1.0)),
        np.minimum(bc[:, 1] / max(height, 1.0), 1.0 - bc[:, 1] / max(height, 1.0)),
    )
    label_4way = BEHAVIOR_TO_4WAY_V4[beh]
    tags = tag_hard_case_subsets(
        label_4way=label_4way,
        radial_dist_norm=f4_all[mi, :, 117],
        nearest_wall_norm_frac=edge_frac,
        head_turn_angle_deg=f4_all[mi, :, 125] * 180.0,
        head_turn_bending_idx=f4_all[mi, :, 126],
        valid_box=bdet_w[mi],
        valid_kp=(obs_w[mi] & (f4_all[mi, :, 67] > 0.5)),
    )

    return {
        "skip": None,
        "roi_key": roi_key,
        "roi_relpath": roi_relpath,
        "roi_bytes": roi_bytes,
        "record": {
            "sample_uid": task["sample_uid"],
            "dataset": task["dataset"],
            "behavior": beh,
            "clip_id": task["clip_id"],
            "source_video": source_video,
            "session_id": _normalize_session(source_video),
            "lighting": _infer_lighting(source_video),
            "resolution": f"{int(width)}x{int(height)}",
            "label_4way": int(label_4way),
            "static_known": True,
            "is_group_state_neg": False,
            "n_frames": int(t_len),
            "roi_stride": int(ROI_STRIDE),
            "roi_n_frames": int(roi_written),
            "roi_key": roi_key,
            "roi_relpath": roi_relpath,
            "features_v4": f4_mi,
            "kp_in_crop": kp_crop,
            "kp_mask": kp_mask,
            "target_box_crop": tbox_crop,
            "neighbor_boxes_crop": nbox_crop,
            "theta_rad": theta,
            "box_detected": bdet_w[mi].astype(bool),
            "observation_mask": obs_w[mi].astype(bool),
            "tags": tags,
        },
    }


def _build_code_bundle(out_zip: Path) -> None:
    include_dirs = [REPO_ROOT / "mouse_behavior"]
    include_files = [
        REPO_ROOT / "scripts" / "predict_v4_a100.py",
        REPO_ROOT / "scripts" / "predict_v3_h100.py",
    ]
    for p in sorted((REPO_ROOT / "scripts").glob("colab_*v4*.py")):
        include_files.append(p)
    for p in sorted((REPO_ROOT / "scripts").glob("colab_eval_v3*.py")):
        include_files.append(p)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        added: set[str] = set()
        for d in include_dirs:
            for p in sorted(d.rglob("*.py")):
                arc = p.relative_to(REPO_ROOT).as_posix()
                if arc not in added:
                    zf.write(p, arcname=arc)
                    added.add(arc)
        for p in include_files:
            if p.is_file():
                arc = p.relative_to(REPO_ROOT).as_posix()
                if arc not in added:
                    zf.write(p, arcname=arc)
                    added.add(arc)
        sample_ex = REPO_ROOT / "examples" / "input_sample"
        if sample_ex.is_dir():
            for p in sorted(sample_ex.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=p.relative_to(REPO_ROOT).as_posix())
        empty_kp_sample = HEUR2_ROOT / "Approach" / "Approach_clip-30027_000000-000049"
        if empty_kp_sample.is_dir():
            for p in sorted(empty_kp_sample.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=f"examples/heur2_empty_kp_sample/{p.relative_to(empty_kp_sample).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--shard-size", type=int, default=750)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shards_dir = OUT_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    roi_tmp = OUT_DIR / "_tmp_roi"
    roi_tmp.mkdir(parents=True, exist_ok=True)

    mt = [
        c for c in json.loads((TOTAL_ROOT / "dataset_manifest.json").read_text("utf-8"))["clips"]
        if c["behavior"] in BEHAVIOR_TO_4WAY_V4
    ]
    with (HEUR2_ROOT / "manifest.csv").open("r", encoding="utf-8-sig") as f:
        mh = [r for r in csv.DictReader(f) if r["behavior"] in BEHAVIOR_TO_4WAY_V4]

    if args.limit > 0:
        mt = mt[: args.limit]
        mh = mh[: args.limit]

    tasks: list[dict[str, Any]] = []
    seen_roi: set[str] = set()
    for c in mt:
        sdir = TOTAL_ROOT / c["rel_path"]
        meta = json.loads((sdir / "metadata.json").read_text("utf-8"))
        sv = str((meta.get("source") or {}).get("video_filename") or "")
        safe_sv = re.sub(r"[^A-Za-z0-9_.-]+", "_", _normalize_session(sv))
        roi_key = f"{safe_sv}__{c['behavior']}__{c['clip_id']}"
        write_roi = roi_key not in seen_roi
        seen_roi.add(roi_key)
        tasks.append(
            {
                "sample_uid": f"TOTAL::{c['behavior']}::{c['clip_id']}",
                "dataset": "TOTAL",
                "behavior": c["behavior"],
                "clip_id": c["clip_id"],
                "clip_dir": str(sdir),
                "source_video": sv,
                "roi_key": roi_key,
                "write_roi": write_roi,
                "roi_tmp_dir": str(roi_tmp),
            }
        )

    for r in mh:
        sdir = HEUR2_ROOT / r["rel_path"]
        sv = str(r.get("source_video") or "")
        safe_sv = re.sub(r"[^A-Za-z0-9_.-]+", "_", _normalize_session(sv))
        roi_key = f"{safe_sv}__{r['behavior']}__{r['clip_id']}"
        write_roi = roi_key not in seen_roi
        seen_roi.add(roi_key)
        tasks.append(
            {
                "sample_uid": f"HEUR2::{r['behavior']}::{r['clip_id']}",
                "dataset": "HEUR2",
                "behavior": r["behavior"],
                "clip_id": r["clip_id"],
                "clip_dir": str(sdir),
                "source_video": sv,
                "roi_key": roi_key,
                "write_roi": write_roi,
                "roi_tmp_dir": str(roi_tmp),
            }
        )

    n_shards = (len(tasks) + args.shard_size - 1) // args.shard_size
    print(f"Prepared {len(tasks)} clean 4-class tasks ({len(seen_roi)} unique ROIs) in {n_shards} resumable shards, workers={args.max_workers}, roi_stride={ROI_STRIDE}", flush=True)

    tensor_keys = (
        "features_v4", "kp_in_crop", "kp_mask", "target_box_crop",
        "neighbor_boxes_crop", "theta_rad", "box_detected", "observation_mask",
    )
    all_records: list[dict[str, Any]] = []
    skips_total: Counter = Counter()
    max_pending = max(4, args.max_workers * 2)
    progress_path = OUT_DIR / "corpus_build_progress.json"

    for s_idx in range(n_shards):
        s_meta_p = shards_dir / f"meta_shard_{s_idx:02d}.pt"
        s_roi_p = shards_dir / f"roi_shard_{s_idx:02d}.tar"
        if s_meta_p.exists() and s_roi_p.exists():
            payload = torch.load(s_meta_p, map_location="cpu", weights_only=False)
            all_records.extend(payload["records"])
            skips_total.update(payload["skips"])
            print(f"  [shard {s_idx+1}/{n_shards}] cached ({len(payload['records'])} recs)", flush=True)
            continue

        sub_tasks = tasks[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
        s_recs: list[dict[str, Any]] = []
        s_skips: Counter = Counter()
        s_tmp_tar = shards_dir / f"roi_shard_{s_idx:02d}.tmp.tar"
        task_iter = iter(sub_tasks)
        done_s = 0
        t_s = time.perf_counter()

        with tarfile.open(s_tmp_tar, "w") as tf:
            with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
                pending = set()
                for _ in range(min(max_pending, len(sub_tasks))):
                    pending.add(ex.submit(_process_one_clip, next(task_iter)))
                while pending:
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        done_s += 1
                        res = fut.result()
                        if res["skip"] is not None:
                            s_skips[res["skip"]] += 1
                        else:
                            rec = res["record"]
                            for tk in tensor_keys:
                                rec[tk] = torch.from_numpy(rec[tk])
                            s_recs.append(rec)
                            if res["roi_bytes"] is not None:
                                info = tarfile.TarInfo(name=res["roi_relpath"])
                                info.size = len(res["roi_bytes"])
                                tf.addfile(info, io.BytesIO(res["roi_bytes"]))
                        try:
                            pending.add(ex.submit(_process_one_clip, next(task_iter)))
                        except StopIteration:
                            pass

        s_tmp_tar.replace(s_roi_p)
        torch.save({"records": s_recs, "skips": dict(s_skips)}, s_meta_p)
        all_records.extend(s_recs)
        skips_total.update(s_skips)
        msg = {
            "shard": s_idx + 1,
            "n_shards": n_shards,
            "total_ok": len(all_records),
            "shard_s": round(time.perf_counter() - t_s, 1),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        progress_path.write_text(json.dumps(msg), encoding="utf-8")
        print(f"  [shard {s_idx+1}/{n_shards}] ok={len(s_recs)} skips={dict(s_skips)} shard_s={msg['shard_s']}s total_s={msg['elapsed_s']}s", flush=True)

    # Clean tmp ROI dir
    for p in roi_tmp.glob("*"):
        p.unlink(missing_ok=True)
    if roi_tmp.exists():
        roi_tmp.rmdir()

    # Merge ROI shards -> single tar (streamed file-by-file, near-zero RAM)
    roi_tar_path = OUT_DIR / "roi_v4_gray160.tar"
    written_rois = 0
    with tarfile.open(roi_tar_path, "w") as out_tf:
        for s_idx in range(n_shards):
            s_roi_p = shards_dir / f"roi_shard_{s_idx:02d}.tar"
            with tarfile.open(s_roi_p, "r") as in_tf:
                for member in in_tf.getmembers():
                    fobj = in_tf.extractfile(member)
                    if fobj is not None:
                        out_tf.addfile(member, fobj)
                        written_rois += 1

    # Assign strict zero-leakage splits & 3 balanced session-disjoint folds per route
    total_recs = [r for r in all_records if r["dataset"] == "TOTAL"]
    heur2_recs = [r for r in all_records if r["dataset"] == "HEUR2"]
    r1_fold_map = _assign_balanced_session_folds(total_recs, n_folds=3)
    r2_fold_map = _assign_balanced_session_folds(heur2_recs, n_folds=3)

    r1_val_ood_sv, r2_val_ood_sv, r1_train_sv, r2_train_sv = set(), set(), set(), set()
    r1_val_ids, r1_train_ids, r2_val_ids, r2_train_ids = set(), set(), set(), set()

    for r in all_records:
        if r["dataset"] == "TOTAL":
            r["r1_fold"] = r1_fold_map[r["session_id"]]
            r["r2_fold"] = -1
            r["in_r1_train"] = True
            r["in_r1_val_ood"] = False
            r["in_r2_train"] = False
            r["in_r2_val_ood"] = r["source_video"] not in OVERLAP_SOURCE_VIDEOS
            r1_train_sv.add(r["source_video"])
            r1_train_ids.add((r["behavior"], r["clip_id"]))
            if r["in_r2_val_ood"]:
                r2_val_ood_sv.add(r["source_video"])
                r2_val_ids.add((r["behavior"], r["clip_id"]))
        else:
            r["r1_fold"] = -1
            r["r2_fold"] = r2_fold_map[r["session_id"]]
            r["in_r1_train"] = False
            r["in_r1_val_ood"] = "20261203" in r["source_video"]
            r["in_r2_train"] = True
            r["in_r2_val_ood"] = False
            r2_train_sv.add(r["source_video"])
            r2_train_ids.add((r["behavior"], r["clip_id"]))
            if r["in_r1_val_ood"]:
                r1_val_ood_sv.add(r["source_video"])
                r1_val_ids.add((r["behavior"], r["clip_id"]))

    assert len(r1_train_sv & r1_val_ood_sv) == 0, f"R1 video leak: {r1_train_sv & r1_val_ood_sv}"
    assert len(r1_train_ids & r1_val_ids) == 0, f"R1 clip leak: {len(r1_train_ids & r1_val_ids)}"
    assert len(r2_train_sv & r2_val_ood_sv) == 0, f"R2 video leak: {r2_train_sv & r2_val_ood_sv}"
    assert len(r2_train_ids & r2_val_ids) == 0, f"R2 clip leak: {len(r2_train_ids & r2_val_ids)}"

    meta_path = OUT_DIR / "corpus_v4_meta.pt.gz"
    with gzip.open(meta_path, "wb", compresslevel=4) as gf:
        torch.save(all_records, gf)

    code_zip = OUT_DIR / "v4_code_bundle.zip"
    _build_code_bundle(code_zip)

    def _split_stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "total": len(sub),
            "by_4way": dict(Counter(r["label_4way"] for r in sub)),
            "cage_edge_rearing": sum(1 for r in sub if r["tags"]["is_cage_edge_rearing"]),
            "wall_hug_non_rearing": sum(1 for r in sub if r["tags"]["is_wall_hug_non_rearing"]),
            "static_head_turn": sum(1 for r in sub if r["tags"]["is_static_head_turn"]),
            "bright": sum(1 for r in sub if r["lighting"] == "bright"),
            "dark": sum(1 for r in sub if r["lighting"] == "dark"),
        }

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_records": len(all_records),
        "unique_rois_written": written_rois,
        "roi_stride": ROI_STRIDE,
        "skips": dict(skips_total),
        "zero_leakage_verified": True,
        "meta_mb": round(meta_path.stat().st_size / 1e6, 2),
        "roi_tar_mb": round(roi_tar_path.stat().st_size / 1e6, 2),
        "code_zip_mb": round(code_zip.stat().st_size / 1e6, 2),
        "splits": {
            "r1_train_total": _split_stats([r for r in all_records if r["in_r1_train"]]),
            "r1_val_ood_clean": _split_stats([r for r in all_records if r["in_r1_val_ood"]]),
            "r2_train_heur2": _split_stats([r for r in all_records if r["in_r2_train"]]),
            "r2_val_total_ood": _split_stats([r for r in all_records if r["in_r2_val_ood"]]),
        },
        "r1_folds": {f"fold_{f}": _split_stats([r for r in total_recs if r["r1_fold"] == f]) for f in range(3)},
        "r2_folds": {f"fold_{f}": _split_stats([r for r in heur2_recs if r["r2_fold"] == f]) for f in range(3)},
    }
    (OUT_DIR / "corpus_v4_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
