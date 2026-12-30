"""Time-budgeted resumable V2-Full trainer with online augmentation, EMA, cosine LR, and macro-F1 selection."""
from __future__ import annotations

import copy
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
from torch import nn
from torch.utils.data import DataLoader


WORK_DIR = Path("/content/work")
REPO_DIR = WORK_DIR / "repo"
CACHE_PATH = WORK_DIR / "dataset_cache_v2_all2410.pt"
FOLDS_PATH = REPO_DIR / "configs" / "experiments_total_2745_v2" / "folds_5group.json"
RUNS_ROOT = WORK_DIR / "runs" / "individual_total_2745_v2"


def _pack_run_zip(out_dir: Path, zip_path: Path) -> int:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(out_dir.rglob("*")):
            if fp.is_file() and fp.name != "resume_state.pt":
                zf.write(fp, arcname=fp.relative_to(out_dir).as_posix())
    return zip_path.stat().st_size


def _preflight_samples(samples: list[dict]) -> dict:
    pos, neg = np.zeros(2, np.int64), np.zeros(2, np.int64)
    for s in samples:
        y, m = s["frame_targets"].numpy(), s["frame_known"].numpy()
        for k in range(2):
            pos[k] += int(((y[..., k] > 0.5) & m[..., k]).sum())
            neg[k] += int(((y[..., k] <= 0.5) & m[..., k]).sum())
    return {"samples": len(samples), "positive_counts": pos.tolist(), "negative_counts": neg.tolist()}


def _provenance_samples(samples: list[dict]) -> dict:
    return {
        "sessions": sorted({str(s["session_id"]) for s in samples}),
        "source_videos": sorted({str(s["source_video"]) for s in samples}),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model_name = os.environ["MODEL_NAME"].strip()
    fold_id = int(os.environ.get("FOLD_ID", "0"))
    slice_max_s = float(os.environ.get("SLICE_MAX_SECONDS", "105"))
    slice_t0 = time.perf_counter()

    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    import mouse_behavior.engine as engine
    from mouse_behavior.data import INDIVIDUAL_CLASSES, KEYPOINT_NAMES, collate_clips, read_json
    from mouse_behavior.features_v2 import FEATURE_DIM_V2, augment_features_v2_fast

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()

    config_path = REPO_DIR / "configs" / "experiments_total_2745_v2" / f"{model_name}.json"
    config = read_json(config_path)
    folds = read_json(FOLDS_PATH)
    fold_key = f"fold_{fold_id}"
    val_sessions = set(folds[fold_key])

    out_dir = RUNS_ROOT / fold_key / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = WORK_DIR / f"v2_{fold_key}_{model_name}.zip"

    if (out_dir / "timing.json").is_file() and (out_dir / "eval_val.json").is_file():
        if not zip_path.is_file():
            _pack_run_zip(out_dir, zip_path)
        print(json.dumps({"status": "done", "skipped": True, "fold": fold_id, "model": model_name}), flush=True)
        return

    cache = torch.load(CACHE_PATH, weights_only=False)
    all_samples = cache["all_samples"]
    train_samples = [s for s in all_samples if s["session_id"] not in val_sessions]
    val_samples = [s for s in all_samples if s["session_id"] in val_sessions]
    assert train_samples and val_samples, f"Invalid fold {fold_key}"

    train_prov = _provenance_samples(train_samples)
    val_prov = _provenance_samples(val_samples)
    assert not (set(train_prov["sessions"]) & set(val_prov["sessions"])), "Session leakage"
    assert not (set(train_prov["source_videos"]) & set(val_prov["source_videos"])), "Source video leakage"
    provenance = {
        "fold": fold_key,
        "train": train_prov,
        "val": val_prov,
        "manifest_sha256": cache["manifest_sha256"],
    }

    seed = int(config.get("seed", 42)) + fold_id * 101
    engine.seed_everything(seed)
    torch.set_num_threads(int(config.get("cpu_threads", 4)))

    aug_cfg = dict(config.get("data", {}).get("augment", {}))
    crop_frames = config.get("data", {}).get("train_crop_frames")
    epoch_ref = [0]

    class TrainAugDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(train_samples)

        def __getitem__(self, idx: int) -> dict:
            s = train_samples[idx]
            if aug_cfg.get("enabled", False):
                rng = np.random.default_rng(seed * 1000003 + epoch_ref[0] * 10007 + idx)
                return augment_features_v2_fast(s, rng, aug_cfg, train_crop_frames=crop_frames)
            return s

    class ValDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(val_samples)

        def __getitem__(self, idx: int) -> dict:
            return val_samples[idx]

    batch_size = int(config.get("batch_size", 16))
    train_loader = DataLoader(TrainAugDataset(), batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_clips)
    val_loader = DataLoader(ValDataset(), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_clips)

    model = engine.make_model(config).to(device)
    ema_decay = float(config.get("ema_decay", 0.0))
    ema_model = copy.deepcopy(model).to(device) if ema_decay > 0.0 else model

    optim_cfg = config.get("optimizer", {})
    base_lr = float(optim_cfg.get("lr", 1.5e-3))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(optim_cfg.get("weight_decay", 5e-4)),
    )
    sched_cfg = config.get("scheduler")
    loss_cfg = config.get("loss")
    checked = {"train": _preflight_samples(train_samples), "val": _preflight_samples(val_samples)}
    auto_pw = engine.compute_auto_pos_weight(checked["train"], max_weight=1.5)

    resume_path = out_dir / "resume_state.pt"
    max_epochs = int(os.environ.get("MAX_EPOCHS", config.get("epochs", 80)))
    patience = int(os.environ.get("PATIENCE", config.get("patience", 20)))
    selection_metric = str(config.get("selection_metric", "val_macro_f1"))

    if resume_path.is_file():
        st = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model_state"])
        if ema_decay > 0.0 and "ema_state" in st:
            ema_model.load_state_dict(st["ema_state"])
        optimizer.load_state_dict(st["optimizer_state"])
        best_score = float(st["best_score"])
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
        print(f"[{fold_key}/{model_name}] Resumed ep {completed}/{max_epochs} (best_score={best_score:.4f}, stale={stale})", flush=True)
    else:
        (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "preflight.json").write_text(json.dumps(checked, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "history.jsonl").write_text("", encoding="utf-8")
        best_score = -float("inf") if selection_metric != "val_loss" else float("inf")
        best_loss = float("inf")
        stale = 0
        completed = 0
        elapsed_train_s = 0.0
        peak_train_vram_mb = 0.0

    threshold = float(config.get("threshold", 0.5))
    slice_epochs = 0
    while completed < max_epochs and stale < patience:
        ep_t0 = time.perf_counter()
        epoch_ref[0] = completed + 1
        factor = engine._epoch_lr_factor(completed, max_epochs, sched_cfg, base_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = base_lr * factor

        model.train(True)
        tr_losses, tr_weighted, tr_total = [], 0.0, 0
        tr_fc = np.zeros((2, 4), np.int64)
        for raw_batch in train_loader:
            batch = engine.move_batch(raw_batch, device)
            output = engine.run_model(model, batch, config)
            loss, count = engine.compute_individual_loss(
                output, batch, loss_cfg=loss_cfg, auto_pos_weight=auto_pw
            )
            if count == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if ema_decay > 0.0:
                if completed == 0:
                    ema_model.load_state_dict(model.state_dict())
                else:
                    with torch.no_grad():
                        for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                            p_ema.data.lerp_(p_cur.data, 1.0 - ema_decay)
                        for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                            b_ema.data.copy_(b_cur.data)
            fc, _ = engine.individual_counts(output.detach(), batch, threshold)
            tr_fc += fc
            lval = float(loss.detach())
            tr_losses.append(lval)
            tr_weighted += lval * count
            tr_total += count

        tr = {
            "loss": tr_weighted / max(1, tr_total),
            "mean_supervised_batch_loss": float(np.mean(tr_losses)),
            "frame_metrics": engine._class_metrics(tr_fc, INDIVIDUAL_CLASSES),
        }
        va = engine.epoch(ema_model, val_loader, config, device, auto_pos_weight=auto_pw)

        ep_dt = time.perf_counter() - ep_t0
        elapsed_train_s += ep_dt
        if device.type == "cuda":
            peak_train_vram_mb = max(peak_train_vram_mb, torch.cuda.max_memory_allocated() / 1e6)

        row = {"epoch": completed + 1, "lr": optimizer.param_groups[0]["lr"], "train": tr, "val": va}
        with (out_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        completed += 1
        slice_epochs += 1
        val_f1 = float((va.get("frame_metrics") or {}).get("macro_f1_known_classes") or 0.0)
        if va["loss"] < best_loss:
            best_loss = float(va["loss"])
        if selection_metric == "val_macro_f1":
            improved = val_f1 > best_score
            cur_score = val_f1
        else:
            improved = float(va["loss"]) < best_score
            cur_score = float(va["loss"])

        if improved:
            best_score, stale = cur_score, 0
            checkpoint = {
                "format_version": 1,
                "trained": True,
                "model_state": copy.deepcopy(ema_model.state_dict()),
                "config": config,
                "epoch": completed,
                "selection": selection_metric,
                "validation": va,
                "keypoint_names": list(KEYPOINT_NAMES),
                "feature_dim": FEATURE_DIM_V2,
                "dataset_provenance": provenance,
                "classes": list(INDIVIDUAL_CLASSES),
            }
            torch.save(checkpoint, out_dir / "best.pt")
        else:
            stale += 1

        print(
            f"[{fold_key}/{model_name}] ep={completed}/{max_epochs} tr_loss={tr['loss']:.4f} val_loss={va['loss']:.4f} val_F1={val_f1:.4f} stale={stale}/{patience} ({ep_dt:.1f}s)",
            flush=True,
        )

        save_obj = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_score": best_score,
            "best_loss": best_loss,
            "stale": stale,
            "completed": completed,
            "elapsed_train_seconds": elapsed_train_s,
            "peak_train_vram_mb": peak_train_vram_mb,
            "py_rng": random.getstate(),
            "np_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }
        if ema_decay > 0.0:
            save_obj["ema_state"] = ema_model.state_dict()
        torch.save(save_obj, resume_path)

        if completed < max_epochs and stale < patience and (time.perf_counter() - slice_t0) >= slice_max_s:
            print(
                json.dumps(
                    {
                        "status": "continue",
                        "fold": fold_id,
                        "model": model_name,
                        "completed_epochs": completed,
                        "slice_epochs": slice_epochs,
                        "best_score": round(best_score, 5),
                        "best_val_loss": round(best_loss, 5),
                        "stale": stale,
                        "slice_seconds": round(time.perf_counter() - slice_t0, 2),
                    }
                ),
                flush=True,
            )
            return

    best_model, _ = engine.load_checkpoint(out_dir / "best.pt", device)
    eval_res = engine.epoch(best_model, val_loader, config, device, auto_pos_weight=auto_pw)
    (out_dir / "eval_val.json").write_text(json.dumps(eval_res, ensure_ascii=False, indent=2), encoding="utf-8")

    timing = {
        "fold": fold_key,
        "model": model_name,
        "completed_epochs": completed,
        "best_score": best_score,
        "best_validation_loss": best_loss,
        "train_wall_seconds": round(elapsed_train_s, 3),
        "peak_train_vram_mb": round(peak_train_vram_mb, 3),
        "auto_pos_weight": auto_pw,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    (out_dir / "timing.json").write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")
    if resume_path.is_file():
        resume_path.unlink()
    z_bytes = _pack_run_zip(out_dir, zip_path)
    val_f1_final = float(eval_res["frame_metrics"]["macro_f1_known_classes"])
    print(
        json.dumps(
            {
                "status": "done",
                "fold": fold_id,
                "model": model_name,
                "completed_epochs": completed,
                "best_val_loss": round(best_loss, 5),
                "val_macro_f1": round(val_f1_final, 4),
                "val_groom_f1": round(float(eval_res["frame_metrics"]["classes"]["grooming"]["f1"]), 4),
                "val_rear_f1": round(float(eval_res["frame_metrics"]["classes"]["rear_climb"]["f1"]), 4),
                "train_wall_seconds": round(elapsed_train_s, 2),
                "zip_bytes": z_bytes,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
