"""Time-budgeted resumable V3-SOTA trainer with overlap masking, stitching, ASL+Dice+TMSE+Aux10, and PR-F1 selection."""
from __future__ import annotations

from collections import defaultdict
import copy
import json
import logging
import math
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
CACHE_PATH = WORK_DIR / "dataset_cache_v3_all2410.pt"
FOLDS_PATH = REPO_DIR / "configs" / "experiments_total_2745_v3" / "folds_5group.json"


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


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int((y_true > 0).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, y_sorted.size + 1, dtype=np.float64)
    return float((tp[y_sorted == 1] / ranks[y_sorted == 1]).sum() / n_pos)


class _TrainV3Dataset(torch.utils.data.Dataset):
    def __init__(self, train_samples, domain_buckets, seed, stitch_prob, aug_cfg, crop_frames, var_crop_t) -> None:
        self.train_samples = train_samples
        self.domain_buckets = domain_buckets
        self.seed = seed
        self.stitch_prob = stitch_prob
        self.aug_cfg = aug_cfg
        self.crop_frames = crop_frames
        self.var_crop_t = var_crop_t
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.train_samples)

    def __getitem__(self, idx: int) -> dict:
        from mouse_behavior.features_v3 import augment_features_v3_fast, stitch_same_domain_samples

        s = self.train_samples[idx]
        rng = np.random.default_rng(self.seed * 1000003 + self.epoch * 10007 + idx)
        if self.stitch_prob > 0.0 and float(rng.random()) < self.stitch_prob:
            key = (str(s["session_id"]), str(s.get("resolution") or ""))
            cands = self.domain_buckets.get(key, [])
            if len(cands) >= 2:
                idx2 = int(rng.choice(cands))
                if idx2 != idx:
                    s = stitch_same_domain_samples([s, self.train_samples[idx2]], rng, max_total_frames=360)
        if self.aug_cfg.get("enabled", False):
            return augment_features_v3_fast(
                s,
                rng,
                self.aug_cfg,
                train_crop_frames=self.crop_frames,
                variable_crop_range=self.var_crop_t,
            )
        return s


class _ValV3Dataset(torch.utils.data.Dataset):
    def __init__(self, val_samples) -> None:
        self.val_samples = val_samples

    def __len__(self) -> int:
        return len(self.val_samples)

    def __getitem__(self, idx: int) -> dict:
        s = dict(self.val_samples[idx])
        s.pop("vis_features_mirror", None)
        return s


def _eval_v3_val(
    model: nn.Module,
    val_samples: list[dict],
    val_loader: DataLoader,
    device: torch.device,
    smooth_windows: tuple[int, int] = (11, 7),
    batch_loss_fn=None,
) -> dict:
    from mouse_behavior.data import INDIVIDUAL_CLASSES
    from mouse_behavior.features_v2 import smooth_probabilities
    import mouse_behavior.engine as engine

    model.eval()
    loss_sum, loss_w = 0.0, 0.0
    yt_list: list[list[np.ndarray]] = [[], []]
    yp_raw_list: list[list[np.ndarray]] = [[], []]
    yp_sm_list: list[list[np.ndarray]] = [[], []]

    raw_tp = np.zeros(2, np.int64)
    raw_fp = np.zeros(2, np.int64)
    raw_fn = np.zeros(2, np.int64)
    sm_tp = np.zeros(2, np.int64)
    sm_fp = np.zeros(2, np.int64)
    sm_fn = np.zeros(2, np.int64)

    with torch.no_grad():
        for raw_batch in val_loader:
            batch = engine.move_batch(raw_batch, device)
            out = model(
                batch["features"],
                batch["observation_mask"],
                vis_features=batch.get("vis_features"),
                return_aux=True,
            )
            if batch_loss_fn is not None:
                l_val, w_cnt = batch_loss_fn(out, batch)
                loss_sum += float(l_val.detach()) * w_cnt
                loss_w += w_cnt

            probs = out["logits"].sigmoid().cpu().numpy()
            obs = batch["observation_mask"].cpu().numpy()
            ft = batch["frame_targets"].cpu().numpy()
            fk = batch["frame_known"].cpu().numpy()
            bs = probs.shape[0]
            for bi in range(bs):
                ni = int(batch["animal_mask"][bi].sum().item())
                ti = int(batch["time_mask"][bi].sum().item())
                pr = probs[bi, :ni, :ti]
                ob = obs[bi, :ni, :ti]
                y = ft[bi, :ni, :ti]
                k = fk[bi, :ni, :ti]
                sm = np.stack(
                    [
                        smooth_probabilities(pr[..., 0:1], ob, int(smooth_windows[0]))[..., 0],
                        smooth_probabilities(pr[..., 1:2], ob, int(smooth_windows[1]))[..., 0],
                    ],
                    axis=-1,
                )
                for c in range(2):
                    m = k[..., c] & ob
                    if not m.any():
                        continue
                    yc = (y[..., c][m] > 0.5).astype(np.int32)
                    rc = pr[..., c][m]
                    sc = sm[..., c][m]
                    yt_list[c].append(yc)
                    yp_raw_list[c].append(rc)
                    yp_sm_list[c].append(sc)
                    pr_b = rc >= 0.5
                    ps_b = sc >= 0.5
                    yb = yc == 1
                    raw_tp[c] += int((pr_b & yb).sum())
                    raw_fp[c] += int((pr_b & ~yb).sum())
                    raw_fn[c] += int((~pr_b & yb).sum())
                    sm_tp[c] += int((ps_b & yb).sum())
                    sm_fp[c] += int((ps_b & ~yb).sum())
                    sm_fn[c] += int((~ps_b & yb).sum())

    def _pack(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, score_lists: list[list[np.ndarray]]) -> dict:
        cls_out = {}
        ps, rs, f1s, prs = [], [], [], []
        for c, cname in enumerate(INDIVIDUAL_CLASSES):
            p = float(tp[c] / max(1, tp[c] + fp[c]))
            r = float(tp[c] / max(1, tp[c] + fn[c]))
            f1 = float(2 * tp[c] / max(1, 2 * tp[c] + fp[c] + fn[c]))
            yt_all = np.concatenate(yt_list[c]) if yt_list[c] else np.zeros(0, np.int32)
            ys_all = np.concatenate(score_lists[c]) if score_lists[c] else np.zeros(0, np.float32)
            pr_auc = _average_precision(yt_all, ys_all) if yt_all.size else 0.0
            cls_out[cname] = {"precision": p, "recall": r, "f1": f1, "pr_auc": pr_auc}
            ps.append(p)
            rs.append(r)
            f1s.append(f1)
            prs.append(pr_auc)
        return {
            "classes": cls_out,
            "macro_p": float(np.mean(ps)),
            "macro_r": float(np.mean(rs)),
            "macro_f1": float(np.mean(f1s)),
            "macro_pr_auc": float(np.mean(prs)),
        }

    return {
        "loss": loss_sum / max(1e-6, loss_w),
        "raw": _pack(raw_tp, raw_fp, raw_fn, yp_raw_list),
        "smooth": _pack(sm_tp, sm_fp, sm_fn, yp_sm_list),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_tag = os.environ.get("RUN_TAG", "v3_sota").strip()
    model_name = os.environ["MODEL_NAME"].strip()
    fold_id = int(os.environ.get("FOLD_ID", "0"))
    vis_cache_path = os.environ.get("VIS_CACHE_PATH", "").strip()
    slice_max_s = float(os.environ.get("SLICE_MAX_SECONDS", "105"))
    slice_t0 = time.perf_counter()

    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    import mouse_behavior.engine as engine
    from mouse_behavior.data import INDIVIDUAL_CLASSES, collate_clips, read_json
    from mouse_behavior.features_v3 import (
        FEATURE_DIM_V3,
        augment_features_v3_fast,
        compute_train_overlap_weights,
        stitch_same_domain_samples,
    )
    from mouse_behavior.losses_v3 import (
        masked_asl_bce_loss,
        masked_aux_10class_loss,
        masked_binary_kd_loss,
        masked_soft_3way_loss,
        masked_soft_dice_loss,
        masked_truncated_mse_loss,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Variable crop + speed stretch changes T every batch; cudnn.benchmark=True stalls autotuning Conv1d shapes.
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats()

    config_path = REPO_DIR / "configs" / "experiments_total_2745_v3" / f"{model_name}.json"
    config = read_json(config_path)
    folds = read_json(FOLDS_PATH)
    fold_key = f"fold_{fold_id}"
    val_sessions = set(folds[fold_key])

    runs_root = WORK_DIR / "runs" / run_tag
    out_dir = runs_root / fold_key / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = WORK_DIR / f"v3_{run_tag}_{fold_key}_{model_name}.zip"

    if (out_dir / "timing.json").is_file() and (out_dir / "eval_val.json").is_file():
        if not zip_path.is_file():
            _pack_run_zip(out_dir, zip_path)
        print(json.dumps({"status": "done", "skipped": True, "tag": run_tag, "fold": fold_id, "model": model_name}), flush=True)
        return

    cache = torch.load(CACHE_PATH, weights_only=False)
    vis_dict = torch.load(vis_cache_path, weights_only=False) if vis_cache_path else None
    if vis_dict is not None:
        sample_v = next(iter(vis_dict.values()))
        vis_dim = int(sample_v["emb"].shape[-1])
        config["model"]["vis_dim"] = vis_dim
    else:
        config["model"]["vis_dim"] = 0

    all_samples = []
    for s in cache["all_samples"]:
        sc = dict(s)
        if vis_dict is not None:
            vd = vis_dict[sc["sample_id"]]
            emb = vd["emb"].float()
            emb_m = vd["emb_mirror"].float()
            ni = int(sc["features"].shape[0])
            if emb.shape[0] < ni:
                pad_shape = (ni - emb.shape[0], emb.shape[1], emb.shape[2])
                emb = torch.cat([emb, torch.zeros(pad_shape, dtype=emb.dtype)], dim=0)
                emb_m = torch.cat([emb_m, torch.zeros(pad_shape, dtype=emb_m.dtype)], dim=0)
            sc["vis_features"] = emb[:ni]
            sc["vis_features_mirror"] = emb_m[:ni]
        all_samples.append(sc)

    train_samples = [dict(s) for s in all_samples if s["session_id"] not in val_sessions]
    val_samples = [dict(s) for s in all_samples if s["session_id"] in val_sessions]
    assert train_samples and val_samples, f"Invalid fold {fold_key}"

    train_prov = _provenance_samples(train_samples)
    val_prov = _provenance_samples(val_samples)
    assert not (set(train_prov["sessions"]) & set(val_prov["sessions"])), "Session leakage"
    assert not (set(train_prov["source_videos"]) & set(val_prov["source_videos"])), "Source video leakage"

    # Train-only overlap masking & deduplication
    overlap_stats = compute_train_overlap_weights(train_samples)

    # Train-only negative-behavior weights & sqrt-length weighting
    loss_cfg = dict(config.get("loss", {}))
    neg_mult = dict(loss_cfg.get("neg_mult", {}))
    use_sqrt_len = bool(loss_cfg.get("sqrt_length_weight", True))
    for s in train_samples:
        fw = s["frame_weight"].numpy().copy()
        ft = s["frame_targets"].numpy()
        fk = s["frame_known"].numpy()
        sb = str(s.get("source_behavior") or "")
        mult = float(neg_mult.get(sb, 1.0))
        if mult != 1.0:
            neg_m = (ft <= 0.5) & fk
            fw[neg_m] *= mult
        if use_sqrt_len:
            eff_len = max(1, int(fk.any(axis=(0, 2)).sum()))
            fw *= 1.0 / math.sqrt(float(eff_len))
        s["frame_weight"] = torch.from_numpy(fw.astype(np.float32))

    # Build same-domain buckets for synthetic behavior stitching
    domain_buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx_s, s in enumerate(train_samples):
        if s["features"].shape[0] == 1:
            domain_buckets[(str(s["session_id"]), str(s.get("resolution") or ""))].append(idx_s)

    seed_offset = int(os.environ.get("SEED_OFFSET", "0"))
    seed = int(config.get("seed", 42)) + fold_id * 101 + seed_offset
    engine.seed_everything(seed)
    torch.set_num_threads(int(config.get("cpu_threads", 4)))

    data_cfg = dict(config.get("data", {}))
    aug_cfg = dict(data_cfg.get("augment", {}))
    crop_frames = data_cfg.get("train_crop_frames")
    var_crop = data_cfg.get("variable_crop_range")
    var_crop_t = (int(var_crop[0]), int(var_crop[1])) if var_crop else None
    stitch_prob = float(data_cfg.get("stitch_prob", 0.25))

    train_ds = _TrainV3Dataset(train_samples, domain_buckets, seed, stitch_prob, aug_cfg, crop_frames, var_crop_t)
    val_ds = _ValV3Dataset(val_samples)
    nw = int(os.environ.get("NUM_WORKERS", "2" if os.name == "posix" else "0"))
    pin_mem = device.type == "cuda"

    batch_size = int(config.get("batch_size", 16))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=pin_mem,
        collate_fn=collate_clips,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=pin_mem,
        collate_fn=collate_clips,
    )

    model = engine.make_model(config).to(device)
    ema_decay = float(config.get("ema_decay", 0.99))
    ema_model = copy.deepcopy(model).to(device) if ema_decay > 0.0 else model

    kd_teacher_dir = os.environ.get("KD_TEACHER_DIR", "").strip()
    kd_weight = float(os.environ.get("KD_WEIGHT", "0.35"))
    kd_temp = float(os.environ.get("KD_TEMP", "2.0"))
    kd_teachers: list[nn.Module] = []
    kd_amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16
    if kd_teacher_dir:
        kd_names = [
            x.strip()
            for x in os.environ.get("KD_TEACHER_MODELS", "local_conformer_v3,mstcn2_v3,bigru_conv_v3").split(",")
            if x.strip()
        ]
        for tname in kd_names:
            tck = torch.load(Path(kd_teacher_dir) / tname / "best.pt", map_location=device, weights_only=False)
            assert tck.get("provenance", {}).get("fold") == fold_key, f"KD teacher fold mismatch: {tck.get('provenance')}"
            tmod = engine.make_model(tck["config"]).to(device).eval()
            tmod.load_state_dict(tck["model_state"])
            for tp in tmod.parameters():
                tp.requires_grad_(False)
            kd_teachers.append(tmod)
        print(f"[{run_tag}/{fold_key}/{model_name}] Loaded {len(kd_teachers)} KD teachers from {kd_teacher_dir}", flush=True)

    optim_cfg = config.get("optimizer", {})
    base_lr = float(optim_cfg.get("lr", 1.2e-3))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(optim_cfg.get("weight_decay", 5e-4)),
    )
    sched_cfg = config.get("scheduler")
    checked = {"train": _preflight_samples(train_samples), "val": _preflight_samples(val_samples)}
    max_pw = float(loss_cfg.get("pos_weight_max", 1.12))
    auto_pw = engine.compute_auto_pos_weight(checked["train"], max_weight=max_pw)
    pw_tensor = torch.tensor(auto_pw, dtype=torch.float32, device=device)

    gamma_neg = float(loss_cfg.get("gamma_neg", 1.5))
    gamma_pos = float(loss_cfg.get("gamma_pos", 0.0))
    clip_val = float(loss_cfg.get("clip", 0.03))
    ls_val = float(loss_cfg.get("label_smoothing", 0.02))
    dice_w = float(loss_cfg.get("dice_weight", 0.25))
    tmse_w = float(loss_cfg.get("tmse_weight", 0.15))
    tmse_tau = float(loss_cfg.get("tmse_tau", 4.0))
    aux10_w = float(loss_cfg.get("aux10_weight", 0.30))
    aux3_w = float(loss_cfg.get("aux3_weight", 0.15))
    stage1_w = float(loss_cfg.get("stage1_loss_weight", 0.50))

    post_cfg = config.get("postprocess", {}).get("smooth_windows", {"grooming": 11, "rear_climb": 7})
    sm_wins = (int(post_cfg.get("grooming", 11)), int(post_cfg.get("rear_climb", 7)))

    def _compute_v3_loss(out_dict: dict[str, torch.Tensor], batch: dict, is_train: bool = True) -> tuple[torch.Tensor, float]:
        logits = out_dict["logits"]
        ft = batch["frame_targets"]
        fk = batch["frame_known"]
        obs = batch["observation_mask"]
        fw = batch.get("frame_weight") if is_train else None
        l_asl, w_cnt = masked_asl_bce_loss(
            logits,
            ft,
            fk,
            pos_weight=pw_tensor,
            sample_weight=fw,
            gamma_neg=gamma_neg,
            gamma_pos=gamma_pos,
            clip=clip_val,
            label_smoothing=ls_val,
        )
        total = l_asl
        if dice_w > 0.0 and w_cnt > 0.0:
            total = total + dice_w * masked_soft_dice_loss(logits, ft, fk, sample_weight=fw)
        if tmse_w > 0.0 and w_cnt > 0.0:
            total = total + tmse_w * masked_truncated_mse_loss(logits, obs, tau=tmse_tau)
        if is_train and aux10_w > 0.0 and "aux10_targets" in batch:
            total = total + aux10_w * masked_aux_10class_loss(out_dict["aux10_logits"], batch["aux10_targets"], obs)
        if is_train and aux3_w > 0.0 and w_cnt > 0.0:
            total = total + aux3_w * masked_soft_3way_loss(out_dict["aux3_logits"], ft, fk, obs)
        if stage1_w > 0.0 and "stage1_logits" in out_dict and w_cnt > 0.0:
            s1_asl, _ = masked_asl_bce_loss(
                out_dict["stage1_logits"],
                ft,
                fk,
                pos_weight=pw_tensor,
                sample_weight=fw,
                gamma_neg=gamma_neg,
                gamma_pos=gamma_pos,
                clip=clip_val,
                label_smoothing=ls_val,
            )
            s1_dice = masked_soft_dice_loss(out_dict["stage1_logits"], ft, fk, sample_weight=fw)
            total = total + stage1_w * (s1_asl + dice_w * s1_dice)
        return total, float(max(w_cnt, 1.0))

    resume_path = out_dir / "resume_state.pt"
    max_epochs = int(os.environ.get("MAX_EPOCHS", config.get("epochs", 50)))
    patience = int(os.environ.get("PATIENCE", config.get("patience", 14)))
    selection_metric = str(config.get("selection_metric", "val_smooth_pr_f1"))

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
        print(f"[{run_tag}/{fold_key}/{model_name}] Resumed ep {completed}/{max_epochs} (best={best_score:.4f}, stale={stale})", flush=True)
    else:
        (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "preflight.json").write_text(
            json.dumps({**checked, "overlap_stats": overlap_stats, "auto_pw": auto_pw}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (out_dir / "history.jsonl").write_text("", encoding="utf-8")
        best_score = -float("inf")
        best_loss = float("inf")
        stale = 0
        completed = 0
        elapsed_train_s = 0.0
        peak_train_vram_mb = 0.0

    slice_epochs = 0
    while completed < max_epochs and stale < patience:
        ep_t0 = time.perf_counter()
        train_ds.epoch = completed + 1
        factor = engine._epoch_lr_factor(completed, max_epochs, sched_cfg, base_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = base_lr * factor

        model.train(True)
        tr_weighted, tr_total = 0.0, 0.0
        for raw_batch in train_loader:
            batch = engine.move_batch(raw_batch, device)
            out_dict = model(
                batch["features"],
                batch["observation_mask"],
                vis_features=batch.get("vis_features"),
                return_aux=True,
            )
            loss, w_cnt = _compute_v3_loss(out_dict, batch, is_train=True)
            if w_cnt <= 0.0:
                continue
            if kd_teachers and kd_weight > 0.0:
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=kd_amp_dtype, enabled=(device.type == "cuda")):
                    t_prob_sum = None
                    for tmod in kd_teachers:
                        t_out = tmod(batch["features"], batch["observation_mask"], vis_features=batch.get("vis_features"))
                        tp = (t_out["logits"] if isinstance(t_out, dict) else t_out).sigmoid()
                        t_prob_sum = tp if t_prob_sum is None else (t_prob_sum + tp)
                    teacher_probs = (t_prob_sum / float(len(kd_teachers))).float()
                kd_mask = batch["frame_known"] & batch["observation_mask"].unsqueeze(-1)
                fw_m = batch.get("frame_weight")
                if fw_m is not None:
                    kd_mask = kd_mask & (torch.broadcast_to(fw_m, kd_mask.shape) > 0.0)
                loss = loss + kd_weight * masked_binary_kd_loss(out_dict["logits"], teacher_probs, kd_mask, temperature=kd_temp)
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
            tr_weighted += float(loss.detach()) * w_cnt
            tr_total += w_cnt

        va = _eval_v3_val(ema_model, val_samples, val_loader, device, sm_wins, lambda o, b: _compute_v3_loss(o, b, is_train=False))
        ep_dt = time.perf_counter() - ep_t0
        elapsed_train_s += ep_dt
        if device.type == "cuda":
            peak_train_vram_mb = max(peak_train_vram_mb, torch.cuda.max_memory_allocated() / 1e6)

        sm_f1 = va["smooth"]["macro_f1"]
        sm_pr = va["smooth"]["macro_pr_auc"]
        cur_score = 0.5 * sm_f1 + 0.5 * sm_pr if selection_metric == "val_smooth_pr_f1" else sm_f1
        row = {"epoch": completed + 1, "lr": optimizer.param_groups[0]["lr"], "tr_loss": tr_weighted / max(1e-6, tr_total), "val": va, "score": cur_score}
        with (out_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        completed += 1
        slice_epochs += 1
        if va["loss"] < best_loss:
            best_loss = float(va["loss"])
        if cur_score > best_score:
            best_score, stale = cur_score, 0
            checkpoint = {
                "format_version": 3,
                "trained": True,
                "model_state": copy.deepcopy(ema_model.state_dict()),
                "config": config,
                "epoch": completed,
                "val_smooth_macro_f1": sm_f1,
                "val_smooth_macro_pr_auc": sm_pr,
                "selection_metric": selection_metric,
                "best_score": best_score,
                "provenance": {"fold": fold_key, "train": train_prov, "val": val_prov, "manifest_sha256": cache["manifest_sha256"]},
            }
            torch.save(checkpoint, out_dir / "best.pt")
        else:
            stale += 1

        print(
            f"[{run_tag}/{fold_key}/{model_name}] ep={completed}/{max_epochs} "
            f"tr={row['tr_loss']:.4f} val_smF1={sm_f1:.4f} (P={va['smooth']['macro_p']:.4f},R={va['smooth']['macro_r']:.4f}) "
            f"PR={sm_pr:.4f} rawF1={va['raw']['macro_f1']:.4f} stale={stale}/{patience} ({ep_dt:.1f}s)",
            flush=True,
        )

        torch.save(
            {
                "model_state": model.state_dict(),
                "ema_state": ema_model.state_dict() if ema_decay > 0.0 else None,
                "optimizer_state": optimizer.state_dict(),
                "best_score": best_score,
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
        if (time.perf_counter() - slice_t0) >= slice_max_s and completed < max_epochs and stale < patience:
            print(
                json.dumps(
                    {
                        "status": "continue",
                        "tag": run_tag,
                        "fold": fold_id,
                        "model": model_name,
                        "completed_epochs": completed,
                        "slice_epochs": slice_epochs,
                        "best_score": round(best_score, 5),
                        "stale": stale,
                        "slice_seconds": round(time.perf_counter() - slice_t0, 2),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return

    best_ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    eval_model = engine.make_model(config).to(device)
    eval_model.load_state_dict(best_ckpt["model_state"])
    final_eval = _eval_v3_val(eval_model, val_samples, val_loader, device, sm_wins)
    (out_dir / "eval_val.json").write_text(json.dumps(final_eval, ensure_ascii=False, indent=2), encoding="utf-8")
    timing = {
        "run_tag": run_tag,
        "fold": fold_key,
        "model": model_name,
        "vis_dim": int(config["model"].get("vis_dim", 0)),
        "completed_epochs": completed,
        "best_epoch": int(best_ckpt["epoch"]),
        "best_score": float(best_score),
        "best_validation_loss": float(best_loss),
        "train_wall_seconds": round(elapsed_train_s, 3),
        "peak_train_vram_mb": round(peak_train_vram_mb, 3),
        "overlap_stats": overlap_stats,
        "auto_pos_weight": [round(float(x), 4) for x in auto_pw],
    }
    (out_dir / "timing.json").write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")
    resume_path.unlink(missing_ok=True)
    zbytes = _pack_run_zip(out_dir, zip_path)
    print(
        json.dumps(
            {
                "status": "done",
                "tag": run_tag,
                "fold": fold_id,
                "model": model_name,
                "completed_epochs": completed,
                "best_epoch": int(best_ckpt["epoch"]),
                "val_smooth_macro_p": round(final_eval["smooth"]["macro_p"], 4),
                "val_smooth_macro_r": round(final_eval["smooth"]["macro_r"], 4),
                "val_smooth_macro_f1": round(final_eval["smooth"]["macro_f1"], 4),
                "val_smooth_pr_auc": round(final_eval["smooth"]["macro_pr_auc"], 4),
                "val_raw_macro_f1": round(final_eval["raw"]["macro_f1"], 4),
                "train_wall_seconds": round(elapsed_train_s, 2),
                "zip_bytes": zbytes,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
