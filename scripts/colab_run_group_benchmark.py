"""Colab remote runner: unpack bundle, train all group models on CUDA, and pack artifacts."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tarfile
import torch


def main() -> int:
    work_dir = Path("/content/work")
    work_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = Path("/content/colab_bundle.tar.gz")
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing {bundle_path}")

    with tarfile.open(bundle_path, "r:gz") as tf:
        tf.extractall(work_dir)
    print(f"Extracted {bundle_path} ({bundle_path.stat().st_size} bytes) to {work_dir}", flush=True)

    print(
        f"Python={sys.version.split()[0]} torch={torch.__version__} "
        f"cuda={torch.cuda.is_available()} "
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
        flush=True,
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_dir)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable,
        str(work_dir / "scripts" / "train_group_benchmark.py"),
        "--cache-dir", str(work_dir / "runs" / "group_v2" / "cache"),
        "--out-dir", str(work_dir / "runs" / "group_v2"),
        "--device", "cuda" if torch.cuda.is_available() else "cpu",
        "--epochs", "50",
        "--batch-size", "32",
        "--seed", "42",
    ]
    proc = subprocess.run(cmd, env=env, cwd=str(work_dir), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"train_group_benchmark.py exited with code {proc.returncode}")

    out_root = work_dir / "runs" / "group_v2"
    art_path = Path("/content/group_v2_artifacts.tar.gz")
    with tarfile.open(art_path, "w:gz") as tf:
        summary_file = out_root / "benchmark_summary.json"
        if summary_file.is_file():
            tf.add(summary_file, arcname="benchmark_summary.json")
        for ckpt in sorted(out_root.glob("*/seed_*.pt")):
            tf.add(ckpt, arcname=f"{ckpt.parent.name}/{ckpt.name}")
        for arr in sorted(out_root.glob("*/*.npy")):
            tf.add(arr, arcname=f"{arr.parent.name}/{arr.name}")
    print(f"Packed artifacts: {art_path} ({art_path.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
