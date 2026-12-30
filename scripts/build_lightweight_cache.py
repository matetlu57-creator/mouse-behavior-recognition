"""Build a lossless gzipped PyTorch cache of supervised mice for 80/20 individual training."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mouse_behavior.data import ClipDataset, collate_clips, read_json
from mouse_behavior.engine import dataset_provenance, preflight

MANIFEST_PATH = PROJECT_ROOT / "manifests" / "individual_total_2745_local.json"
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments_total_2745" / "tcn.json"
OUT_GZ = PROJECT_ROOT / "staging" / "dataset_cache_80_20.pt.gz"


def slice_supervised_mice(sample: dict) -> dict:
    """Keep only mouse slots with frame_known supervision (lossless for individual models)."""
    keep_mask = sample["frame_known"].any(dim=(1, 2))
    assert bool(keep_mask.any()), f"Sample {sample.get('sample_id')} has 0 supervised mice"
    out = dict(sample)
    for key in (
        "xy",
        "confidence",
        "point_mask",
        "observation_mask",
        "features",
        "animal_mask",
        "frame_targets",
        "frame_known",
        "clip_targets",
        "clip_known",
    ):
        out[key] = sample[key][keep_mask]
    out["ids"] = [tid for tid, k in zip(sample["ids"], keep_mask.tolist()) if k]
    gt = dict(sample["group_target"])
    gt["members"] = gt["members"][:, keep_mask]
    gt["member_mask"] = gt["member_mask"][:, keep_mask]
    out["group_target"] = gt
    return out


def slim_entry(entry: dict) -> dict:
    keep_keys = (
        "sample_id",
        "directory",
        "split",
        "session_id",
        "source_behavior",
        "source_dataset",
        "source_video",
        "resolution",
    )
    return {k: entry[k] for k in keep_keys if k in entry}


def main() -> int:
    t0 = time.perf_counter()
    OUT_GZ.parent.mkdir(parents=True, exist_ok=True)
    cfg = read_json(CONFIG_PATH)
    data_cfg = dict(cfg.get("data", {}))
    data_cfg["cache_in_memory"] = False

    payload: dict = {
        "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
        "data_config": data_cfg,
    }
    for split in ("train", "val"):
        t_s = time.perf_counter()
        ds = ClipDataset(MANIFEST_PATH, split, data_cfg)
        pf = preflight(ds, cfg, training=(split == "train"))
        prov = dataset_provenance(ds)
        sliced = [slice_supervised_mice(ds[i]) for i in range(len(ds))]
        payload[f"{split}_entries"] = [slim_entry(e) for e in ds.entries]
        payload[f"{split}_samples"] = sliced
        payload[f"{split}_preflight"] = pf
        payload[f"{split}_provenance"] = prov
        print(
            f"Prepared split={split}: {len(sliced)} clips in {time.perf_counter() - t_s:.1f}s | preflight={pf}",
            flush=True,
        )

    buf = io.BytesIO()
    torch.save(payload, buf)
    raw_bytes = buf.getvalue()
    with gzip.open(OUT_GZ, "wb", compresslevel=6) as gz:
        gz.write(raw_bytes)
    gz_bytes = OUT_GZ.stat().st_size

    # Roundtrip verification + collate_clips check
    with gzip.open(OUT_GZ, "rb") as gz:
        loaded = torch.load(io.BytesIO(gz.read()), weights_only=False)
    batch = collate_clips(loaded["train_samples"][:4])
    assert batch["features"].shape[0] == 4
    print(
        json.dumps(
            {
                "out_gz": str(OUT_GZ),
                "raw_pt_mb": round(len(raw_bytes) / 1e6, 2),
                "gz_mb": round(gz_bytes / 1e6, 2),
                "train_clips": len(loaded["train_samples"]),
                "val_clips": len(loaded["val_samples"]),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
