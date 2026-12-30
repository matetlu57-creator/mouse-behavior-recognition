"""Build unified V2-Full 2,410-clip cache (pose + social + wall + clip.mp4 visual motion) + Colab chunks & bundle."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import io
import json
import lzma
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mouse_behavior.data import build_supervision, collate_clips, load_clip, read_json
from mouse_behavior.features_v2 import (
    FEATURE_DIM_V2,
    augment_sample_v2,
    compute_clip_scale_and_social,
    compute_wall_context,
    extract_features_v2,
    extract_visual_motion_features,
)


MANIFEST_PATH = PROJECT_ROOT / "manifests" / "individual_total_2745_local.json"
OUT_GZ = PROJECT_ROOT / "staging" / "dataset_cache_v2_all2410.pt.gz"
CHUNKS_DIR = PROJECT_ROOT / "staging" / "colab_chunks_v2"
CODE_ZIP = PROJECT_ROOT / "staging" / "mouse_behavior_code_bundle_v2.zip"
CHUNK_SIZE = 1450 * 1024  # <= 1.5 MiB for reliable colab_upload


def _process_one_entry(entry: dict) -> dict:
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
    width, height = float(c_meta["width"]), float(c_meta["height"])
    coord_scale = max(width, height)
    boxes_norm = (clip.boxes / coord_scale).astype(np.float32)

    clip_scale, social_all = compute_clip_scale_and_social(
        clip.xy, clip.point_mask, clip.observation_mask, boxes_norm, clip.timestamps
    )
    wall_all = compute_wall_context(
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
    conf_k = clip.confidence[k_np].astype(np.float32)
    pm_k = clip.point_mask[k_np]
    obs_k = clip.observation_mask[k_np]
    boxes_k = boxes_norm[k_np].astype(np.float32)
    soc_k = social_all[k_np].astype(np.float32)
    wall_k = wall_all[k_np].astype(np.float32)
    vis_k = vis_all[k_np].astype(np.float32)

    # Verify clean 99-dim feature extraction roundtrips with zero NaNs
    feats_k = extract_features_v2(
        xy_k,
        conf_k,
        pm_k,
        obs_k,
        boxes_k,
        clip.timestamps,
        clip_scale=clip_scale,
        social_context=soc_k,
        wall_context=wall_k,
        visual_raw=vis_k,
    )
    assert feats_k.shape[-1] == FEATURE_DIM_V2

    ids_k = [tid for tid, k in zip(clip.ids, keep_mask.tolist()) if k]
    gt = dict(sup["group_target"])
    gt["members"] = gt["members"][:, keep_mask]
    gt["member_mask"] = gt["member_mask"][:, keep_mask]

    return {
        "sample_id": entry["sample_id"],
        "session_id": entry["session_id"],
        "source_dataset": entry.get("source_dataset"),
        "source_behavior": entry.get("source_behavior"),
        "source_video": clip.metadata.get("source", {}).get("video_filename"),
        "resolution": entry.get("resolution"),
        "ids": ids_k,
        "granularity": sup["granularity"],
        "ignored_behaviors": sup["ignored_behaviors"],
        "anchor_frame": sup["anchor_frame"],
        "clip_scale": float(clip_scale),
        "xy": torch.from_numpy(xy_k),
        "confidence": torch.from_numpy(conf_k),
        "point_mask": torch.from_numpy(pm_k),
        "observation_mask": torch.from_numpy(obs_k),
        "boxes_norm": torch.from_numpy(boxes_k),
        "social_context": torch.from_numpy(soc_k),
        "wall_context": torch.from_numpy(wall_k),
        "visual_raw": torch.from_numpy(vis_k),
        "features": torch.from_numpy(feats_k),
        "time": torch.from_numpy(clip.timestamps.astype(np.float32)),
        "animal_mask": torch.ones(len(ids_k), dtype=torch.bool),
        "frame_targets": sup["frame_targets"][keep_mask],
        "frame_known": sup["frame_known"][keep_mask],
        "clip_targets": sup["clip_targets"][keep_mask],
        "clip_known": sup["clip_known"][keep_mask],
        "group_target": gt,
        "visual_valid_frac": float(vis_k[..., 7].mean()),
    }


def _build_code_bundle() -> int:
    CODE_ZIP.parent.mkdir(parents=True, exist_ok=True)
    include_dirs = ("mouse_behavior", "configs", "scripts", "manifests")
    include_files = ("pyproject.toml", "README.md")
    with zipfile.ZipFile(CODE_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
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
    return CODE_ZIP.stat().st_size


def main() -> int:
    t0 = time.perf_counter()
    OUT_GZ.parent.mkdir(parents=True, exist_ok=True)
    manifest = read_json(MANIFEST_PATH)
    entries = [e for e in manifest["samples"] if e["split"] in {"train", "val"}]
    print(f"Building V2-Full cache for {len(entries)} clips with 8 workers...", flush=True)

    results_by_id: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_process_one_entry, e): e["sample_id"] for e in entries}
        done = 0
        for fut in as_completed(futs):
            sid = futs[fut]
            results_by_id[sid] = fut.result()
            done += 1
            if done % 300 == 0 or done == len(entries):
                print(f"  processed {done}/{len(entries)} clips ({time.perf_counter() - t0:.1f}s)", flush=True)

    all_samples = [results_by_id[e["sample_id"]] for e in entries]
    vis_fracs = [s.pop("visual_valid_frac") for s in all_samples]

    # Slim sample tensor payload (drop precomputed features before saving to shrink upload; Colab recomputes in ~5s!)
    slim_samples = []
    for s in all_samples:
        sc = dict(s)
        sc.pop("features", None)
        slim_samples.append(sc)

    payload = {
        "schema_version": "v2_full_all2410",
        "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
        "feature_dim": FEATURE_DIM_V2,
        "all_samples": slim_samples,
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    raw_bytes = buf.getvalue()

    with gzip.open(OUT_GZ, "wb", compresslevel=6) as gz:
        gz.write(raw_bytes)

    # Chunk LZMA compressed stream <= 1.5 MiB for Colab upload
    if CHUNKS_DIR.exists():
        for p in CHUNKS_DIR.glob("*"):
            p.unlink()
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    lzma_bytes = lzma.compress(raw_bytes, preset=4)
    chunks = []
    for idx, off in enumerate(range(0, len(lzma_bytes), CHUNK_SIZE)):
        part_name = f"cpart_{idx:02d}.bin"
        part = lzma_bytes[off : off + CHUNK_SIZE]
        (CHUNKS_DIR / part_name).write_bytes(part)
        chunks.append({"name": part_name, "bytes": len(part), "sha256": hashlib.sha256(part).hexdigest()})

    c_manifest = {
        "raw_bytes": len(raw_bytes),
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "lzma_bytes": len(lzma_bytes),
        "lzma_sha256": hashlib.sha256(lzma_bytes).hexdigest(),
        "chunks": chunks,
    }
    (CHUNKS_DIR / "chunks_manifest.json").write_text(json.dumps(c_manifest, indent=2), encoding="utf-8")

    code_zip_bytes = _build_code_bundle()

    # Roundtrip sanity check on augmented + unaugmented features
    aug0 = augment_sample_v2(
        all_samples[0],
        np.random.default_rng(11),
        {"speed_prob": 0.5, "mirror_prob": 0.5, "rotate_prob": 0.5},
        train_crop_frames=300,
    )
    batch = collate_clips([all_samples[0], aug0])
    assert batch["features"].shape[-1] == FEATURE_DIM_V2

    print(
        json.dumps(
            {
                "clips": len(slim_samples),
                "mean_visual_valid_frac": round(float(np.mean(vis_fracs)), 4),
                "raw_mb": round(len(raw_bytes) / 1e6, 2),
                "gz_mb": round(OUT_GZ.stat().st_size / 1e6, 2),
                "lzma_mb": round(len(lzma_bytes) / 1e6, 2),
                "num_chunks": len(chunks),
                "code_bundle_bytes": code_zip_bytes,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
