"""Colab setup: reassemble slim LZMA cache, unpack code bundle, install editable, verify GPU."""
from __future__ import annotations

import hashlib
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
CHUNKS_DIR = WORK_DIR
CACHE_PATH = WORK_DIR / "dataset_cache_80_20.pt"
CODE_ZIP = WORK_DIR / "code_bundle.zip"
DATASET_DIR = WORK_DIR / "dataset"
REPO_DIR = WORK_DIR / "repo"
MANIFEST_PATH = DATASET_DIR / "manifest_80_20.json"


def main() -> int:
    t0 = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi"], check=False)
    print(f"Python={sys.version.split()[0]} Torch={torch.__version__} CUDA={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU={torch.cuda.get_device_name(0)}", flush=True)

    t_lz = time.perf_counter()
    c_manifest = json.loads((CHUNKS_DIR / "chunks_manifest.json").read_text(encoding="utf-8"))
    pieces: list[bytes] = []
    full_hash = hashlib.sha256()
    for ch in c_manifest["chunks"]:
        data = (CHUNKS_DIR / ch["name"]).read_bytes()
        if len(data) != int(ch["size"]):
            raise ValueError(f"Chunk size mismatch {ch['name']}: {len(data)} != {ch['size']}")
        if hashlib.sha256(data).hexdigest() != ch["sha256"]:
            raise ValueError(f"Chunk SHA256 mismatch {ch['name']}")
        full_hash.update(data)
        pieces.append(data)
    xz_bytes = b"".join(pieces)
    if len(xz_bytes) != int(c_manifest["total_size"]) or full_hash.hexdigest() != c_manifest["full_sha256"]:
        raise ValueError("Reassembled cache LZMA integrity check failed")
    CACHE_PATH.write_bytes(lzma.decompress(xz_bytes))
    for ch in c_manifest["chunks"]:
        (CHUNKS_DIR / ch["name"]).unlink(missing_ok=True)
    (CHUNKS_DIR / "chunks_manifest.json").unlink(missing_ok=True)
    print(f"Decompressed {CACHE_PATH} ({CACHE_PATH.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t_lz:.1f}s", flush=True)

    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(CODE_ZIP, "r") as zf:
        zf.extractall(REPO_DIR)
    shutil.copy2(REPO_DIR / "manifests" / "individual_total_2745_colab.json", MANIFEST_PATH)

    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-e", str(REPO_DIR), "--no-deps", "--no-build-isolation", "-q"]
    )
    cache = torch.load(CACHE_PATH, weights_only=False)
    for split in ("train", "val"):
        print(
            f"Verified cache split={split}: clips={len(cache[f'{split}_samples'])} "
            f"preflight={json.dumps(cache[f'{split}_preflight'])}",
            flush=True,
        )
    disk = shutil.disk_usage("/content")
    print(f"Setup finished in {time.perf_counter() - t0:.1f}s | disk free={disk.free / 1e9:.1f} GB", flush=True)
    return 0


if __name__ == "__main__":
    main()
