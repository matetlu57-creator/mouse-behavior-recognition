"""Pure-CPU V3 corpus builder: 117-dim pose features + unsubsampled 160x160 grayscale ROI archive.

ZERO deep-learning inference or training runs locally; outputs staged archives for Colab GPU.
Raw dataset F:\\总数据集 is read-only and never modified.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import io
import json
import lzma
import math
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
import zipfile

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mouse_behavior.data import build_supervision, load_clip, read_json  # noqa: E402
from mouse_behavior.features_v2 import extract_visual_motion_features  # noqa: E402
from mouse_behavior.features_v3 import (  # noqa: E402
    FEATURE_DIM_V3,
    SOURCE_BEHAVIOR_TO_ID,
    compute_clip_scale_and_social_v3,
    compute_wall_context_v3,
    extract_features_v3,
    smooth_heading_circular,
)

MANIFEST_PATH = PROJECT_ROOT / "manifests" / "individual_total_2745_local.json"
STAGING_DIR = PROJECT_ROOT / "staging_v3"
CACHE_GZ_PATH = STAGING_DIR / "dataset_cache_v3_all2410.pt.gz"
ROI_TAR_PATH = STAGING_DIR / "roi_gray_v3.tar"
CODE_ZIP_PATH = STAGING_DIR / "mouse_behavior_code_bundle_v3.zip"
CHUNKS_DIR = STAGING_DIR / "upload_chunks"

ROI_SIZE = 160
ROI_FOV_MULT = 4.6
UPLOAD_CHUNK_SIZE = 3_500_000  # <= 3.5 MB chunks avoid TLS drops on colab_upload


def _crop_gray_patch(gray: np.ndarray, cx: float, cy: float, side_px: int, out_size: int) -> np.ndarray:
    """Zero-padded square crop centered at (cx, cy) resized to (out_size, out_size) without chroma blur."""
    h, w = gray.shape[:2]
    half = side_px // 2
    x1 = int(round(cx)) - half
    y1 = int(round(cy)) - half
    x2 = x1 + side_px
    y2 = y1 + side_px

    pl = max(0, -x1)
    pt = max(0, -y1)
    pr = max(0, x2 - w)
    pb = max(0, y2 - h)

    sx1 = max(0, x1)
    sy1 = max(0, y1)
    sx2 = min(w, x2)
    sy2 = min(h, y2)

    if sx2 <= sx1 or sy2 <= sy1:
        return np.zeros((out_size, out_size), dtype=np.uint8)

    patch = gray[sy1:sy2, sx1:sx2]
    if pl > 0 or pt > 0 or pr > 0 or pb > 0:
        patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, borderType=cv2.BORDER_CONSTANT, value=0)
    interp = cv2.INTER_AREA if patch.shape[0] > out_size else cv2.INTER_LINEAR
    return cv2.resize(patch, (out_size, out_size), interpolation=interp)


def _process_one_entry(args: tuple[dict, str, bool]) -> tuple[dict, list[tuple[str, bytes]], dict]:
    entry, roi_tmp_dir, verify_mae = args
    d = Path(entry["directory"])
    clip = load_clip(
        d,
        confidence_threshold=0.2,
        feature_scale=0.05,
        max_mice=64,
        annotation_end=entry.get("annotation_end", "inclusive"),
        feature_version="v1",
    )
    sup = build_supervision(clip, entry)
    keep_mask = sup["frame_known"].any(dim=(1, 2))
    assert bool(keep_mask.any()), f"Sample {entry['sample_id']} has 0 supervised mice"

    c_meta = clip.metadata["clip"]
    s_meta = clip.metadata.get("source", {})
    width, height = float(c_meta["width"]), float(c_meta["height"])
    fps = float(c_meta.get("fps", 30.0))
    coord_scale = max(width, height)
    boxes_norm = (clip.boxes / coord_scale).astype(np.float32)

    clip_scale, social_all, dir_raw_all = compute_clip_scale_and_social_v3(
        clip.xy, clip.point_mask, clip.observation_mask, boxes_norm, clip.timestamps
    )
    wall_all = compute_wall_context_v3(
        clip.xy,
        clip.point_mask,
        clip.observation_mask,
        boxes_norm,
        clip_scale,
        frame_bounds_norm=(width / coord_scale, height / coord_scale),
    )
    vis_all = extract_visual_motion_features(
        d / "clip.mp4",
        clip.raw_xy,
        clip.point_mask,
        clip.observation_mask,
        clip.boxes,
        clip.n_frames,
    )

    k_np = keep_mask.numpy()
    xy_k = clip.xy[k_np].astype(np.float32)
    raw_xy_k = clip.raw_xy[k_np].astype(np.float32)
    conf_k = clip.confidence[k_np].astype(np.float32)
    pm_k = clip.point_mask[k_np]
    obs_k = clip.observation_mask[k_np]
    boxes_k_norm = boxes_norm[k_np].astype(np.float32)
    boxes_k_px = clip.boxes[k_np].astype(np.float32)
    soc_k = social_all[k_np].astype(np.float32)
    dir_k = {k: v[k_np] for k, v in dir_raw_all.items()}
    wall_k = wall_all[k_np].astype(np.float32)
    vis_k = vis_all[k_np].astype(np.float32)

    feats_k = extract_features_v3(
        xy_k,
        conf_k,
        pm_k,
        obs_k,
        boxes_k_norm,
        clip.timestamps,
        clip_scale=clip_scale,
        social_context=soc_k,
        directed_raw=dir_k,
        wall_context=wall_k,
        visual_raw=vis_k,
        frame_bounds_norm=(width / coord_scale, height / coord_scale),
    )
    assert feats_k.shape[-1] == FEATURE_DIM_V3

    # Compute crop centers, keypoints in [-1, 1] crop space, and smoothed heading theta
    n_k, t_len = obs_k.shape
    clip_scale_px = max(float(clip_scale) * coord_scale, 24.0)
    crop_side_px = max(32, int(round(ROI_FOV_MULT * clip_scale_px)) // 2 * 2)
    half_px = 0.5 * float(crop_side_px)

    body_ok = pm_k[..., 3] & pm_k[..., 6] & obs_k
    box_center_px = 0.5 * (boxes_k_px[..., :2] + boxes_k_px[..., 2:])
    anchor_center_px = 0.5 * (raw_xy_k[..., 3, :] + raw_xy_k[..., 6, :])
    center_px = np.where(body_ok[..., None], anchor_center_px, box_center_px).astype(np.float32)

    # Interpolate center smoothly over minor gaps only for Writer continuity (unobserved frames still masked zero at GPU step)
    crop_kp = np.clip((raw_xy_k - center_px[..., None, :]) / half_px, -1.5, 1.5)
    crop_kp = np.where(pm_k[..., None], crop_kp, 0.0).astype(np.float16)

    vec_body = raw_xy_k[..., 3, :] - raw_xy_k[..., 6, :]
    norm_body = np.linalg.norm(vec_body, axis=-1)
    body_h_ok = body_ok & (norm_body > 1e-3)
    vec_nose = raw_xy_k[..., 0, :] - box_center_px
    norm_nose = np.linalg.norm(vec_nose, axis=-1)
    nose_h_ok = (~body_h_ok) & pm_k[..., 0] & obs_k & (norm_nose > 1e-3)
    h_ok = body_h_ok | nose_h_ok
    raw_h = np.where(body_h_ok[..., None], vec_body, vec_nose)
    theta = np.where(h_ok, np.arctan2(raw_h[..., 1], raw_h[..., 0]), 0.0).astype(np.float32)
    for mi in range(n_k):
        theta[mi] = smooth_heading_circular(theta[mi], h_ok[mi], window=5)

    # Extract 160x160 pure-grayscale mp4v ROI tracks in one sequential pass over clip.mp4
    roi_files: list[tuple[str, bytes]] = []
    roi_relpaths: list[str] = []
    writers = []
    tmp_paths = []
    mae_list = []
    ref_grays = [[] for _ in range(n_k)] if verify_mae else None

    for mi in range(n_k):
        rel = f"{entry['sample_id']}__m{mi}.mp4"
        roi_relpaths.append(rel)
        tp = Path(roi_tmp_dir) / f"{rel}.{id(entry)}.tmp.mp4"
        tmp_paths.append(tp)
        w = cv2.VideoWriter(str(tp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ROI_SIZE, ROI_SIZE), True)
        if not w.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {tp}")
        writers.append(w)

    cap = cv2.VideoCapture(str(d / "clip.mp4"))
    try:
        read_n = 0
        for f_idx in range(t_len):
            ok, frame = cap.read()
            if not ok or frame is None:
                gray = np.zeros((int(height), int(width)), dtype=np.uint8)
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                read_n += 1
            for mi in range(n_k):
                if obs_k[mi, f_idx]:
                    patch = _crop_gray_patch(
                        gray,
                        float(center_px[mi, f_idx, 0]),
                        float(center_px[mi, f_idx, 1]),
                        crop_side_px,
                        ROI_SIZE,
                    )
                else:
                    patch = np.zeros((ROI_SIZE, ROI_SIZE), dtype=np.uint8)
                if ref_grays is not None:
                    ref_grays[mi].append(patch)
                writers[mi].write(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR))
    finally:
        cap.release()
        for w in writers:
            w.release()

    for mi, (rel, tp) in enumerate(zip(roi_relpaths, tmp_paths)):
        mp4_bytes = tp.read_bytes()
        if verify_mae and ref_grays is not None:
            c2 = cv2.VideoCapture(str(tp))
            dec_n = 0
            errs = []
            for ref in ref_grays[mi]:
                r_ok, fr = c2.read()
                if not r_ok:
                    break
                dec_n += 1
                g2 = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
                errs.append(float(np.abs(ref.astype(np.float32) - g2.astype(np.float32)).mean()))
            c2.release()
            assert dec_n == t_len, f"Decoded frame mismatch {dec_n} != {t_len} on {rel}"
            mae_list.append(float(np.mean(errs)) if errs else 0.0)
        tp.unlink(missing_ok=True)
        roi_files.append((rel, mp4_bytes))

    ids_k = [tid for tid, k in zip(clip.ids, keep_mask.tolist()) if k]
    gt = dict(sup["group_target"])
    gt["members"] = gt["members"][:, keep_mask]
    gt["member_mask"] = gt["member_mask"][:, keep_mask]
    sb = entry.get("source_behavior")
    sb_idx = SOURCE_BEHAVIOR_TO_ID.get(str(sb), -1)

    sample_rec = {
        "sample_id": entry["sample_id"],
        "session_id": entry["session_id"],
        "source_dataset": entry.get("source_dataset"),
        "source_behavior": sb,
        "source_behavior_idx": int(sb_idx),
        "source_video": str(s_meta.get("video_filename") or ""),
        "source_start_frame": int(s_meta.get("start_frame", -1)),
        "source_end_frame": int(s_meta.get("end_frame", -1)),
        "resolution": entry.get("resolution"),
        "ids": ids_k,
        "granularity": sup["granularity"],
        "ignored_behaviors": sup["ignored_behaviors"],
        "anchor_frame": sup["anchor_frame"],
        "clip_scale": float(clip_scale),
        "clip_scale_px": float(clip_scale_px),
        "crop_side_px": int(crop_side_px),
        "roi_relpaths": roi_relpaths,
        "crop_kp": torch.from_numpy(crop_kp),
        "crop_pm": torch.from_numpy(pm_k),
        "crop_theta": torch.from_numpy(theta),
        "features": torch.from_numpy(feats_k),
        "observation_mask": torch.from_numpy(obs_k),
        "time": torch.from_numpy(clip.timestamps.astype(np.float32)),
        "animal_mask": torch.ones(len(ids_k), dtype=torch.bool),
        "frame_targets": sup["frame_targets"][keep_mask],
        "frame_known": sup["frame_known"][keep_mask],
        "clip_targets": sup["clip_targets"][keep_mask],
        "clip_known": sup["clip_known"][keep_mask],
        "group_target": gt,
    }
    diag = {"visual_valid_frac": float(vis_k[..., 7].mean()), "mae_mean": float(np.mean(mae_list)) if mae_list else None}
    return sample_rec, roi_files, diag


def _build_code_bundle() -> int:
    CODE_ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    include_dirs = ("mouse_behavior", "configs", "scripts", "manifests")
    include_files = ("pyproject.toml", "README.md")
    with zipfile.ZipFile(CODE_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in include_files:
            fp = PROJECT_ROOT / fn
            if fp.is_file():
                zf.write(fp, arcname=fn)
        for dname in include_dirs:
            dpath = PROJECT_ROOT / dname
            if not dpath.is_dir():
                continue
            for fp in sorted(dpath.rglob("*")):
                if not fp.is_file():
                    continue
                rel = fp.relative_to(PROJECT_ROOT).as_posix()
                if "__pycache__" in rel or ".pyc" in rel:
                    continue
                if dname == "manifests" and fp.name != "individual_total_2745_colab.json":
                    continue
                zf.write(fp, arcname=rel)
    return CODE_ZIP_PATH.stat().st_size


def _write_chunked_blob(data: bytes, prefix: str, out_dir: Path) -> dict:
    parts = []
    for idx, off in enumerate(range(0, len(data), UPLOAD_CHUNK_SIZE)):
        part_name = f"{prefix}_{idx:03d}.bin"
        chunk = data[off : off + UPLOAD_CHUNK_SIZE]
        (out_dir / part_name).write_bytes(chunk)
        parts.append({"name": part_name, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()})
    return {
        "total_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "chunks": parts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build V3-SOTA pose cache and grayscale ROI tar archive")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for fast dry-run check (0 = all 2410)")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    v3_cfg_dir = PROJECT_ROOT / "configs" / "experiments_total_2745_v3"
    v3_cfg_dir.mkdir(parents=True, exist_ok=True)
    v2_folds = PROJECT_ROOT / "configs" / "experiments_total_2745_v2" / "folds_5group.json"
    if v2_folds.is_file() and not (v3_cfg_dir / "folds_5group.json").is_file():
        shutil.copy2(v2_folds, v3_cfg_dir / "folds_5group.json")

    manifest = read_json(MANIFEST_PATH)
    entries = [e for e in manifest["samples"] if e["split"] in {"train", "val"}]
    if args.limit > 0:
        entries = entries[: args.limit]
    print(f"Building V3 corpus for {len(entries)} clips with {args.workers} CPU workers...", flush=True)

    results_by_id: dict[str, dict] = {}
    vis_fracs = []
    mae_checks = []
    if CHUNKS_DIR.exists():
        shutil.rmtree(CHUNKS_DIR)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="v3_roi_tmp_") as tmp_dir, tarfile.open(ROI_TAR_PATH, "w") as tf:
        tasks = [(e, tmp_dir, idx < 12) for idx, e in enumerate(entries)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_process_one_entry, task): task[0]["sample_id"] for task in tasks}
            done = 0
            for fut in as_completed(futs):
                sid = futs[fut]
                rec, roi_files, diag = fut.result()
                results_by_id[sid] = rec
                vis_fracs.append(diag["visual_valid_frac"])
                if diag["mae_mean"] is not None:
                    mae_checks.append(diag["mae_mean"])
                for rel, mp4_bytes in roi_files:
                    ti = tarfile.TarInfo(name=rel)
                    ti.size = len(mp4_bytes)
                    tf.addfile(ti, io.BytesIO(mp4_bytes))
                done += 1
                if done % 250 == 0 or done == len(entries):
                    print(f"  processed {done}/{len(entries)} clips ({time.perf_counter() - t0:.1f}s)", flush=True)

    all_samples = [results_by_id[e["sample_id"]] for e in entries]
    payload = {
        "schema_version": "v3_sota_all2410",
        "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
        "feature_dim": FEATURE_DIM_V3,
        "roi_size": ROI_SIZE,
        "roi_fov_mult": ROI_FOV_MULT,
        "all_samples": all_samples,
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    raw_bytes = buf.getvalue()

    with gzip.open(CACHE_GZ_PATH, "wb", compresslevel=6) as gz:
        gz.write(raw_bytes)

    cache_lzma = lzma.compress(raw_bytes, preset=4)
    tar_bytes = ROI_TAR_PATH.read_bytes()
    code_bytes_len = _build_code_bundle()

    c_manifest = {
        "cache_raw_bytes": len(raw_bytes),
        "cache_raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "cache_lzma": _write_chunked_blob(cache_lzma, "v3cache", CHUNKS_DIR),
        "roi_tar": _write_chunked_blob(tar_bytes, "v3roi", CHUNKS_DIR),
        "code_zip_bytes": code_bytes_len,
        "code_zip_sha256": hashlib.sha256(CODE_ZIP_PATH.read_bytes()).hexdigest(),
    }
    (CHUNKS_DIR / "chunks_manifest.json").write_text(json.dumps(c_manifest, indent=2), encoding="utf-8")

    summary = {
        "clips": len(all_samples),
        "total_frames": int(sum(s["features"].shape[1] for s in all_samples)),
        "mean_visual_valid_frac": round(float(np.mean(vis_fracs)), 4),
        "spot_check_gray_mae_u8": round(float(np.mean(mae_checks)), 3) if mae_checks else None,
        "spot_check_count": len(mae_checks),
        "cache_raw_mb": round(len(raw_bytes) / 1e6, 2),
        "cache_gz_mb": round(CACHE_GZ_PATH.stat().st_size / 1e6, 2),
        "cache_lzma_mb": round(len(cache_lzma) / 1e6, 2),
        "roi_tar_mb": round(len(tar_bytes) / 1e6, 2),
        "code_zip_kb": round(code_bytes_len / 1e3, 1),
        "num_cache_chunks": len(c_manifest["cache_lzma"]["chunks"]),
        "num_roi_chunks": len(c_manifest["roi_tar"]["chunks"]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
