"""Repack dataset_cache_80_20.pt.gz into slim LZMA 1.5 MiB chunks for colab_upload."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import lzma
from pathlib import Path
import shutil
import time

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IN_GZ = PROJECT_ROOT / "staging" / "dataset_cache_80_20.pt.gz"
OUT_DIR = PROJECT_ROOT / "staging" / "colab_chunks"
CHUNK_SIZE = 1536 * 1024  # 1.5 MiB (<30s per PUT)


def main() -> int:
    t0 = time.perf_counter()
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with gzip.open(IN_GZ, "rb") as gz:
        payload = torch.load(io.BytesIO(gz.read()), weights_only=False)

    for split in ("train", "val"):
        for sample in payload[f"{split}_samples"]:
            for drop_key in ("xy", "confidence", "point_mask"):
                sample.pop(drop_key, None)

    buf = io.BytesIO()
    torch.save(payload, buf)
    raw_pt = buf.getvalue()
    xz_bytes = lzma.compress(raw_pt, preset=6)
    full_sha = hashlib.sha256(xz_bytes).hexdigest()

    chunks = []
    for idx in range(0, len(xz_bytes), CHUNK_SIZE):
        part = xz_bytes[idx : idx + CHUNK_SIZE]
        name = f"cpart_{len(chunks):02d}.bin"
        (OUT_DIR / name).write_bytes(part)
        chunks.append({
            "name": name,
            "size": len(part),
            "sha256": hashlib.sha256(part).hexdigest(),
        })

    manifest = {
        "total_size": len(xz_bytes),
        "full_sha256": full_sha,
        "chunk_size": CHUNK_SIZE,
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
    (OUT_DIR / "chunks_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({
        "raw_pt_mb": round(len(raw_pt) / 1e6, 2),
        "xz_mb": round(len(xz_bytes) / 1e6, 2),
        "chunk_count": len(chunks),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
