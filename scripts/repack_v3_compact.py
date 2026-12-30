"""Repack staging_v3 pose cache (fp16+LZMA) and grayscale ROIs (128x128 mp4v) from local staging_v3/."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
import zipfile

import cv2
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGING_DIR = PROJECT_ROOT / "staging_v3"
SRC_CACHE_GZ = STAGING_DIR / "dataset_cache_v3_all2410.pt.gz"
SRC_ROI_TAR = STAGING_DIR / "roi_gray_v3.tar"
DST_ROI_TAR = STAGING_DIR / "roi_gray128_v3.tar"
CODE_ZIP_PATH = STAGING_DIR / "mouse_behavior_code_bundle_v3.zip"
CHUNKS_DIR = STAGING_DIR / "upload_chunks"
UPLOAD_CHUNK_SIZE = 3_500_000
ROI_TARGET_SIZE = 128


def _repack_one_roi(task: tuple[str, bytes]) -> tuple[str, bytes, int]:
    name, data = task
    with tempfile.TemporaryDirectory(prefix="repack_roi_") as td:
        in_p = os.path.join(td, "in.mp4")
        out_p = os.path.join(td, "out.mp4")
        with open(in_p, "wb") as f:
            f.write(data)

        cap = cv2.VideoCapture(in_p)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1.0:
            fps = 30.0
        frames = []
        try:
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
                if g.shape[0] != ROI_TARGET_SIZE or g.shape[1] != ROI_TARGET_SIZE:
                    g = cv2.resize(g, (ROI_TARGET_SIZE, ROI_TARGET_SIZE), interpolation=cv2.INTER_AREA)
                frames.append(g)
        finally:
            cap.release()

        writer = cv2.VideoWriter(
            out_p,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (ROI_TARGET_SIZE, ROI_TARGET_SIZE),
            False,
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open grayscale VideoWriter for {name}")
        try:
            for g in frames:
                writer.write(g)
        finally:
            writer.release()

        c2 = cv2.VideoCapture(out_p)
        dec_n = 0
        try:
            while True:
                ok, _ = c2.read()
                if not ok:
                    break
                dec_n += 1
        finally:
            c2.release()

        if dec_n != len(frames):
            raise RuntimeError(f"Frame mismatch after repack on {name}: decoded={dec_n} vs input={len(frames)}")

        with open(out_p, "rb") as f:
            out_bytes = f.read()
    return name, out_bytes, len(frames)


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


def main() -> int:
    t0 = time.perf_counter()
    assert SRC_CACHE_GZ.is_file(), f"Missing {SRC_CACHE_GZ}"
    assert SRC_ROI_TAR.is_file(), f"Missing {SRC_ROI_TAR}"

    # 1. Pack pose cache to fp16 + lzma(preset=6)
    with gzip.open(SRC_CACHE_GZ, "rb") as gz:
        cache = torch.load(gz, weights_only=False)

    assert cache.get("manifest_sha256"), "Missing manifest_sha256 in source cache"
    compact_samples = []
    max_feat_err = 0.0
    for s in cache["all_samples"]:
        sc = {}
        for k, v in s.items():
            if isinstance(v, torch.Tensor) and v.dtype == torch.float32 and k != "time":
                v16 = v.to(torch.float16)
                if k == "features":
                    err = float((v - v16.float()).abs().max())
                    if err > max_feat_err:
                        max_feat_err = err
                sc[k] = v16
            else:
                sc[k] = v
        compact_samples.append(sc)
    assert max_feat_err < 0.02, f"fp16 error too large: {max_feat_err}"

    payload = dict(cache)
    payload["roi_size"] = ROI_TARGET_SIZE
    payload["all_samples"] = compact_samples

    buf = io.BytesIO()
    torch.save(payload, buf)
    raw_bytes = buf.getvalue()
    cache_lzma = lzma.compress(raw_bytes, preset=6)
    print(
        f"[1/3] fp16 cache: clips={len(compact_samples)}, max_feat_err={max_feat_err:.5f}, "
        f"raw={len(raw_bytes)/1e6:.2f} MB, lzma={len(cache_lzma)/1e6:.2f} MB ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # 2. Repack ROI tar to 128x128 grayscale mp4v in batches
    roi_t0 = time.perf_counter()
    total_frames = 0
    done_clips = 0
    with tarfile.open(SRC_ROI_TAR, "r") as src_tf, tarfile.open(DST_ROI_TAR, "w") as dst_tf:
        members = [m for m in src_tf.getmembers() if m.isfile()]
        with ProcessPoolExecutor(max_workers=8) as pool:
            batch_size = 64
            for off in range(0, len(members), batch_size):
                batch_tasks = []
                for m in members[off : off + batch_size]:
                    ef = src_tf.extractfile(m)
                    assert ef is not None
                    batch_tasks.append((m.name, ef.read()))
                results_map: dict[str, tuple[bytes, int]] = {}
                futs = {pool.submit(_repack_one_roi, t): t[0] for t in batch_tasks}
                for fut in as_completed(futs):
                    name, out_b, n_fr = fut.result()
                    results_map[name] = (out_b, n_fr)
                for m in members[off : off + batch_size]:
                    out_b, n_fr = results_map[m.name]
                    ti = tarfile.TarInfo(name=m.name)
                    ti.size = len(out_b)
                    dst_tf.addfile(ti, io.BytesIO(out_b))
                    total_frames += n_fr
                    done_clips += 1
                if done_clips % 400 < batch_size or done_clips == len(members):
                    print(f"  roi repacked {done_clips}/{len(members)} ({time.perf_counter()-roi_t0:.1f}s)", flush=True)

    tar_bytes = DST_ROI_TAR.read_bytes()

    # 3. Rebuild code zip + chunks
    code_bytes_len = _build_code_bundle()
    if CHUNKS_DIR.exists():
        shutil.rmtree(CHUNKS_DIR)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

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
        "ok": True,
        "clips": len(compact_samples),
        "roi_files": done_clips,
        "total_frames": total_frames,
        "max_feat_err": round(max_feat_err, 5),
        "cache_raw_mb": round(len(raw_bytes) / 1e6, 2),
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
