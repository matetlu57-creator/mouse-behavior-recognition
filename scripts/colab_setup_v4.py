"""Unpack V4 code bundle, corpus metadata, and deduplicated 160x160 ROI tar on Colab."""
from __future__ import annotations

import gzip
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

WORK = Path("/content/work_v4")
REPO = WORK / "repo"
ROI_DIR = WORK / "roi_v4"


def _ensure_timm() -> None:
    try:
        import timm  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm"])


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    _ensure_timm()

    code_zip = Path("/content/v4_code_bundle.zip")
    if not code_zip.exists():
        code_zip = WORK / "v4_code_bundle.zip"
    if code_zip.exists():
        if REPO.exists():
            shutil.rmtree(REPO)
        REPO.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(code_zip, "r") as zf:
            zf.extractall(REPO)

    meta_xz = Path("/content/corpus_v4_meta_compact.pt.xz")
    if not meta_xz.exists():
        meta_xz = WORK / "corpus_v4_meta_compact.pt.xz"
    meta_gz = Path("/content/corpus_v4_meta.pt.gz")
    if not meta_gz.exists():
        meta_gz = WORK / "corpus_v4_meta.pt.gz"
    meta_dst = WORK / "corpus_v4_meta_compact.pt.xz"
    if meta_xz.exists():
        if meta_xz.resolve() != meta_dst.resolve():
            shutil.copy2(meta_xz, meta_dst)
        meta_read = meta_dst
    elif meta_gz.exists():
        meta_dst = WORK / "corpus_v4_meta.pt.gz"
        if meta_gz.resolve() != meta_dst.resolve():
            shutil.copy2(meta_gz, meta_dst)
        meta_read = meta_dst
    else:
        raise FileNotFoundError("Missing corpus_v4_meta_compact.pt.xz or corpus_v4_meta.pt.gz")

    roi_tar = Path("/content/roi_v4_gray160.tar")
    if not roi_tar.exists():
        roi_tar = WORK / "roi_v4_gray160.tar"
    if roi_tar.exists():
        if ROI_DIR.exists():
            shutil.rmtree(ROI_DIR)
        ROI_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(roi_tar, "r") as tf:
            tf.extractall(ROI_DIR)

    import torch

    opener = lzma.open if str(meta_read).endswith(".xz") else gzip.open
    with opener(meta_read, "rb") as gf:
        records = torch.load(gf, map_location="cpu", weights_only=False)
    n_roi = sum(1 for p in ROI_DIR.glob("*.mp4")) if ROI_DIR.exists() else 0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0
    print(
        json.dumps(
            {
                "ok": True,
                "gpu": gpu_name,
                "vram_gb": vram_gb,
                "bf16": bf16_ok,
                "torch": torch.__version__,
                "records": len(records),
                "roi_mp4_files": n_roi,
                "env_work": str(WORK),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
