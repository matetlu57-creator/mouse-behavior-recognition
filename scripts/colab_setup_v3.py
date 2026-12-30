"""Colab setup script for V3-SOTA: verify chunks, unpack code/cache/grayscale ROIs, check timm & GPU."""
from __future__ import annotations

import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

import cv2
import torch

WORK_DIR = Path("/content/work")
REPO_DIR = WORK_DIR / "repo"
CHUNKS_DIR = WORK_DIR / "upload_chunks"
ROI_DIR = WORK_DIR / "roi_mp4"
CACHE_PATH = WORK_DIR / "dataset_cache_v3_all2410.pt"
CODE_ZIP = WORK_DIR / "code_bundle_v3.zip"


def _reassemble_chunks(meta: dict, dst_path: Path | None = None) -> bytes:
    h = hashlib.sha256()
    buf = bytearray()
    for ch in meta["chunks"]:
        p = CHUNKS_DIR / ch["name"]
        b = p.read_bytes()
        assert len(b) == ch["bytes"], f"Size mismatch on {ch['name']}: {len(b)} vs {ch['bytes']}"
        assert hashlib.sha256(b).hexdigest() == ch["sha256"], f"SHA mismatch on {ch['name']}"
        h.update(b)
        buf.extend(b)
    raw = bytes(buf)
    assert len(raw) == meta["total_bytes"], f"Total size mismatch: {len(raw)} vs {meta['total_bytes']}"
    assert h.hexdigest() == meta["sha256"], "Combined blob SHA mismatch"
    if dst_path is not None:
        dst_path.write_bytes(raw)
    return raw


def _upcast_cache_fp16(cache: dict) -> dict:
    for s in cache.get("all_samples", []):
        for k, v in list(s.items()):
            if isinstance(v, torch.Tensor) and v.dtype == torch.float16:
                s[k] = v.to(torch.float32)
    return cache


def main() -> None:
    phase = os.environ.get("SETUP_PHASE", "all").strip().lower()
    assert phase in {"all", "pose", "roi", "code"}, f"Unsupported SETUP_PHASE={phase}"
    c_manifest = json.loads((CHUNKS_DIR / "chunks_manifest.json").read_text(encoding="utf-8"))

    if phase in {"all", "pose", "code"}:
        if REPO_DIR.exists():
            shutil.rmtree(REPO_DIR)
        REPO_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(CODE_ZIP, "r") as zf:
            zf.extractall(REPO_DIR)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-e", str(REPO_DIR), "--no-deps", "-q"])

    if phase in {"all", "pose"}:
        try:
            import timm  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "timm", "-q"])

        lz_bytes = _reassemble_chunks(c_manifest["cache_lzma"])
        raw_cache = lzma.decompress(lz_bytes)
        assert len(raw_cache) == c_manifest["cache_raw_bytes"]
        assert hashlib.sha256(raw_cache).hexdigest() == c_manifest["cache_raw_sha256"]
        cache = torch.load(io.BytesIO(raw_cache), weights_only=False)
        cache = _upcast_cache_fp16(cache)
        assert cache.get("manifest_sha256"), "Missing manifest_sha256 in cache"
        assert len(cache["all_samples"]) == 2410, f"Unexpected clips: {len(cache['all_samples'])}"
        torch.save(cache, CACHE_PATH)
        for ch in c_manifest["cache_lzma"]["chunks"]:
            (CHUNKS_DIR / ch["name"]).unlink(missing_ok=True)

    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    cache = torch.load(CACHE_PATH, weights_only=False)
    samples = cache["all_samples"]

    spot_ok = 0
    if phase in {"all", "roi"}:
        tar_path = WORK_DIR / "roi_gray_v3.tar"
        _reassemble_chunks(c_manifest["roi_tar"], dst_path=tar_path)
        if ROI_DIR.exists():
            shutil.rmtree(ROI_DIR)
        ROI_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(ROI_DIR)
        tar_path.unlink(missing_ok=True)
        for ch in c_manifest["roi_tar"]["chunks"]:
            (CHUNKS_DIR / ch["name"]).unlink(missing_ok=True)

        missing_roi = 0
        for s in samples:
            for rel in s["roi_relpaths"]:
                if not (ROI_DIR / rel).is_file():
                    missing_roi += 1
        assert missing_roi == 0, f"Missing ROI files: {missing_roi}"

        for s in samples[:5]:
            rel = s["roi_relpaths"][0]
            cap = cv2.VideoCapture(str(ROI_DIR / rel))
            cnt = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                cnt += 1
            cap.release()
            assert cnt == int(s["features"].shape[1]), f"ROI frame mismatch {cnt} != {s['features'].shape[1]}"
            spot_ok += 1

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    print(
        json.dumps(
            {
                "ok": True,
                "phase": phase,
                "clips": len(samples),
                "feature_dim": cache["feature_dim"],
                "roi_spot_checked": spot_ok,
                "cuda": torch.cuda.is_available(),
                "gpu": gpu_name,
                "bf16": bf16_ok,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
