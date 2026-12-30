"""Time-budgeted checkpointed training slices inside Colab IPython kernel."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import random
import sys
import time
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader


WORK_DIR = Path("/content/work")
REPO_DIR = WORK_DIR / "repo"
CACHE_PATH = WORK_DIR / "dataset_cache_80_20.pt"
MANIFEST_PATH = WORK_DIR / "dataset" / "manifest_80_20.json"
RUNS_ROOT = WORK_DIR / "runs" / "individual_total_2745"


def _pack_run_zip(out_dir: Path, zip_path: Path) -> int:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(out_dir.rglob("*")):
            if fp.is_file() and fp.name != "resume_state.pt":
                zf.write(fp, arcname=fp.relative_to(out_dir).as_posix())
    return zip_path.stat().st_size


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model_name = os.environ["MODEL_NAME"].strip()
    slice_max_s = float(os.environ.get("SLICE_MAX_SECONDS", "105"))
    slice_t0 = time.perf_counter()

    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    import mouse_behavior.engine as engine
    from mouse_behavior.data import (
        FEATURE_DIM,
        GROUP_CLASSES,
        INDIVIDUAL_CLASSES,
        KEYPOINT_NAMES,
        collate_clips,
        read_json,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()

    config_path = REPO_DIR / "configs" / "experiments_total_2745" / f"{model_name}.json"
    config = read_json(config_path)
    out_dir = RUNS_ROOT / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = WORK_DIR / f"{model_name}_run.zip"

    if (out_dir / "timing.json").is_file():
        if not zip_path.is_file():
            _pack_run_zip(out_dir, zip_path)
        print(json.dumps({"status": "done", "skipped": True, "model": model_name}), flush=True)
        return

    cache = torch.load(CACHE_PATH, weights_only=False)
    for split in ("train", "val"):
        for sample in cache[f"{split}_samples"]:
            if "xy" not in sample:
                n, t = sample["features"].shape[:2]
                sample["xy"] = torch.zeros((n, t, 7, 2), dtype=torch.float32)
                sample["confidence"] = torch.zeros((n, t, 7), dtype=torch.float32)
                sample["point_mask"] = torch.zeros((n, t, 7), dtype=torch.bool)

    class CachedClipDataset(torch.utils.data.Dataset):
        def __init__(self, manifest: str | Path, split: str, data_config: dict | None = None):
            self.base = Path(manifest).expanduser().resolve().parent
            self.split = split
            self.entries = cache[f"{split}_entries"]
            self.samples = cache[f"{split}_samples"]
            self.config = dict(data_config or {})

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, index: int) -> dict:
            return self.samples[index]

    def cached_provenance(dataset) -> dict:
        return cache[f"{dataset.split}_provenance"]

    engine.ClipDataset = CachedClipDataset
    engine.dataset_provenance = cached_provenance

    engine.seed_everything(int(config.get("seed", 42)))
    torch.set_num_threads(int(config.get("cpu_threads", 2)))

    train_data = CachedClipDataset(MANIFEST_PATH, "train", config.get("data"))
    val_data = CachedClipDataset(MANIFEST_PATH, "val", config.get("data"))
    provenance = {
        "train": cache["train_provenance"],
        "val": cache["val_provenance"],
        "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
    }

    batch_size = int(config.get("batch_size", 16))
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_clips)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_clips)

    model = engine.make_model(config).to(device)
    optim_cfg = config.get("optimizer", {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optim_cfg.get("lr", 1e-3)),
        weight_decay=float(optim_cfg.get("weight_decay", 1e-4)),
    )

    resume_path = out_dir / "resume_state.pt"
    max_epochs = int(config.get("epochs", 80))
    patience = int(config.get("patience", 15))

    if resume_path.is_file():
        st = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model_state"])
        optimizer.load_state_dict(st["optimizer_state"])
        best_loss = float(st["best_loss"])
        stale = int(st["stale"])
        completed = int(st["completed"])
        elapsed_train_s = float(st["elapsed_train_seconds"])
        peak_train_vram_mb = float(st["peak_train_vram_mb"])
        random.setstate(st["py_rng"])
        np.random.set_state(st["np_rng"])
        torch.set_rng_state(st["torch_rng"].cpu())
        if device.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in st["cuda_rng"]])
        print(f"[{model_name}] Resumed at epoch {completed}/{max_epochs} (best_loss={best_loss:.5f}, stale={stale})", flush=True)
    else:
        checked = {"train": cache["train_preflight"], "val": cache["val_preflight"]}
        (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "preflight.json").write_text(json.dumps(checked, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "history.jsonl").write_text("", encoding="utf-8")
        best_loss = float("inf")
        stale = 0
        completed = 0
        elapsed_train_s = 0.0
        peak_train_vram_mb = 0.0

    slice_epochs = 0
    while completed < max_epochs and stale < patience:
        ep_t0 = time.perf_counter()
        number = completed
        tr = engine.epoch(model, train_loader, config, device, optimizer)
        va = engine.epoch(model, val_loader, config, device)
        ep_dt = time.perf_counter() - ep_t0
        elapsed_train_s += ep_dt
        if device.type == "cuda":
            peak_train_vram_mb = max(peak_train_vram_mb, torch.cuda.max_memory_allocated() / (1024 ** 2))

        row = {"epoch": number + 1, "train": tr, "val": va}
        with (out_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        completed = number + 1
        slice_epochs += 1
        if va["loss"] < best_loss:
            best_loss, stale = va["loss"], 0
            checkpoint = {
                "format_version": 1,
                "trained": True,
                "model_state": model.state_dict(),
                "config": config,
                "epoch": number + 1,
                "selection": "validation_loss",
                "validation": va,
                "keypoint_names": list(KEYPOINT_NAMES),
                "feature_dim": FEATURE_DIM,
                "dataset_provenance": provenance,
                "classes": list(INDIVIDUAL_CLASSES if config["task"] == "individual" else GROUP_CLASSES),
            }
            torch.save(checkpoint, out_dir / "best.pt")
        else:
            stale += 1

        print(
            f"[{model_name}] epoch={completed}/{max_epochs} train_loss={tr['loss']:.5f} val_loss={va['loss']:.5f} "
            f"val_macro_f1={va['frame_metrics']['macro_f1_known_classes']:.4f} stale={stale}/{patience} ({ep_dt:.2f}s)",
            flush=True,
        )

        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_loss": best_loss,
                "stale": stale,
                "completed": completed,
                "elapsed_train_seconds": elapsed_train_s,
                "peak_train_vram_mb": peak_train_vram_mb,
                "py_rng": random.getstate(),
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state().cpu(),
                "cuda_rng": [t.cpu() for t in torch.cuda.get_rng_state_all()] if device.type == "cuda" else None,
            },
            resume_path,
        )

        if (time.perf_counter() - slice_t0) >= slice_max_s:
            break

    converged = (stale >= patience) or (completed >= max_epochs)
    if not converged:
        print(
            json.dumps(
                {
                    "status": "continue",
                    "model": model_name,
                    "completed_epochs": completed,
                    "slice_epochs": slice_epochs,
                    "best_val_loss": round(best_loss, 5),
                    "stale": stale,
                    "slice_seconds": round(time.perf_counter() - slice_t0, 2),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return

    resume_path.unlink(missing_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_eval = time.perf_counter()
    eval_val = engine.evaluate(out_dir / "best.pt", MANIFEST_PATH, split="val", device_name="cuda")
    eval_wall_s = time.perf_counter() - t_eval
    peak_eval_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0

    (out_dir / "eval_val.json").write_text(
        json.dumps(eval_val, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    timing = {
        "model": model_name,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_result": {
            "completed_epochs": completed,
            "best_validation_loss": best_loss,
            "checkpoint": str(out_dir / "best.pt"),
        },
        "train_wall_seconds": round(elapsed_train_s, 3),
        "eval_val_wall_seconds": round(eval_wall_s, 3),
        "peak_train_vram_mb": round(peak_train_vram_mb, 3),
        "peak_eval_vram_mb": round(peak_eval_mb, 3),
        "val_loss": eval_val["loss"],
        "val_macro_f1": eval_val["frame_metrics"]["macro_f1_known_classes"],
    }
    (out_dir / "timing.json").write_text(
        json.dumps(timing, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    zip_bytes = _pack_run_zip(out_dir, zip_path)
    print(
        json.dumps(
            {
                "status": "done",
                "model": model_name,
                "completed_epochs": completed,
                "best_val_loss": round(best_loss, 5),
                "val_macro_f1": round(float(eval_val["frame_metrics"]["macro_f1_known_classes"]), 4),
                "train_wall_seconds": round(elapsed_train_s, 2),
                "zip_bytes": zip_bytes,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
