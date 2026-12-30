"""Colab setup for V2-Full: unpack bundle, reassemble LZMA chunks, and precompute clean 99-dim features."""
from __future__ import annotations

import hashlib
import io
import json
import lzma
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import torch


WORK_DIR = Path("/content/work")
CODE_ZIP = WORK_DIR / "code_bundle_v2.zip"
REPO_DIR = WORK_DIR / "repo"
CHUNKS_DIR = WORK_DIR / "colab_chunks_v2"
CACHE_PATH = WORK_DIR / "dataset_cache_v2_all2410.pt"


def main() -> None:
    t0 = time.perf_counter()
    if not CODE_ZIP.is_file():
        raise FileNotFoundError(f"Missing {CODE_ZIP}")
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(CODE_ZIP, "r") as zf:
        zf.extractall(REPO_DIR)

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO_DIR), "--no-deps", "--no-build-isolation"],
        check=True,
    )
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    from mouse_behavior.features_v2 import FEATURE_DIM_V2, extract_features_v2

    clean_dir = os.environ.get("CLEAN_RUN_DIR", "").strip() if "os" in globals() else ""
    import os as _os
    clean_dir = _os.environ.get("CLEAN_RUN_DIR", "").strip()
    if clean_dir:
        cpath = Path(clean_dir)
        if cpath.exists():
            shutil.rmtree(cpath)

    if CACHE_PATH.is_file():
        payload = torch.load(CACHE_PATH, weights_only=False)
        disk = shutil.disk_usage(WORK_DIR)
        print(
            json.dumps(
                {
                    "ok": True,
                    "reused_cache": True,
                    "total_clips": len(payload["all_samples"]),
                    "feature_dim": FEATURE_DIM_V2,
                    "torch": torch.__version__,
                    "cuda": torch.cuda.is_available(),
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                    "disk_free_gb": round(disk.free / 1e9, 2),
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return

    c_manifest = json.loads((CHUNKS_DIR / "chunks_manifest.json").read_text(encoding="utf-8"))
    lzma_buf = bytearray()
    for ch in c_manifest["chunks"]:
        part = (CHUNKS_DIR / ch["name"]).read_bytes()
        if hashlib.sha256(part).hexdigest() != ch["sha256"]:
            raise ValueError(f"Checksum mismatch for {ch['name']}")
        lzma_buf.extend(part)
    if hashlib.sha256(lzma_buf).hexdigest() != c_manifest["lzma_sha256"]:
        raise ValueError("LZMA stream checksum mismatch")
    raw_bytes = lzma.decompress(bytes(lzma_buf))
    if hashlib.sha256(raw_bytes).hexdigest() != c_manifest["raw_sha256"]:
        raise ValueError("Raw stream checksum mismatch")

    payload = torch.load(io.BytesIO(raw_bytes), weights_only=False)
    for sample in payload["all_samples"]:
        feats = extract_features_v2(
            sample["xy"].numpy(),
            sample["confidence"].numpy(),
            sample["point_mask"].numpy(),
            sample["observation_mask"].numpy(),
            sample["boxes_norm"].numpy(),
            sample["time"].numpy(),
            clip_scale=float(sample["clip_scale"]),
            social_context=sample["social_context"].numpy(),
            wall_context=sample["wall_context"].numpy(),
            visual_raw=sample["visual_raw"].numpy(),
        )
        assert feats.shape[-1] == FEATURE_DIM_V2
        sample["features"] = torch.from_numpy(feats)

    torch.save(payload, CACHE_PATH)
    disk = shutil.disk_usage(WORK_DIR)
    print(
        json.dumps(
            {
                "ok": True,
                "total_clips": len(payload["all_samples"]),
                "feature_dim": FEATURE_DIM_V2,
                "torch": torch.__version__,
                "cuda": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "disk_free_gb": round(disk.free / 1e9, 2),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
