"""Colab V6 Route 2: Pure-Individual 4-Way Context-MIL Vision-Only Training (ConvNeXt-TSM ONLY, Swin3D-T dropped).

Key V6 upgrades over V5 Route 2:
  1. Pure-Individual 4-way decoupling (ZERO social negatives) with 185-clip human audit overrides applied
     BEFORE splitting and hard-case tags recomputed (`prepare_v6_pure_individual_corpus`), sharing
     IDENTICAL session-disjoint 3-fold splits (`v6_fold`, `seed=42`, `use_inner_es_val=True`) with Route 1!
  2. Fixes V5's single-2.13s-crop truncation bug on long context-rich clips:
     - Train: Dual-mode tube sampling (`sample_v6_vision_tube_indices`):
         * `p=0.50` adaptive full-clip span (so `T=32` frames cover the entire clip start -> end!)
         * `p=0.50` tight local window centered in `[15%..85%]` (simulating pure-segment clips!)
       combined with train-only calibrated Bright<->Dark IR photometrics, 360-deg rot, H/V flip,
       wall-preserving affine scale/shift jitter, temporal speed jitter, hard-case oversampling,
       EMA tracking, and `v6_context_mil_loss` (MIL clip + edge-relaxed/self-guided frame loss + SupCon).
     - Eval (`es_val` & `test`): Multi-window sliding evaluation (`build_v6_eval_windows` +
       `aggregate_v6_window_probs`): up to 3 evenly spaced local windows + 1 adaptive full-clip span
       tube, cleanly aggregating frame probabilities across the whole clip (with H-flip TTA on outer test)
       so long context-rich clips NEVER miss an off-center rearing or grooming core!
  3. Evaluates BOTH standard clip-mean AND nested-OOF Context-MIL clip decoding across
     `pure_individual_all`, `v4_val_ood_clean`, and `v4_val_total_ood`, saves outputs under
     `/content/work_v6/runs/v6_pure_individual/`, and packs FP16 deploy zip `v6_route2_vision_deploy.zip`.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import io
import json
import lzma
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any
import zipfile

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_WORK = Path(os.environ.get("V6_WORK_DIR", "/content/work_v6"))
_REPO_FALLBACK = Path(__file__).resolve().parents[1]


def _bootstrap_repo(work_dir: Path, repo_dir: Path | None) -> Path:
    cand = repo_dir if repo_dir is not None else (work_dir / "repo")
    chosen = cand if cand.is_dir() else _REPO_FALLBACK
    if str(chosen) not in sys.path:
        sys.path.insert(0, str(chosen))
    return chosen


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_gray_mp4(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr)
    cap.release()
    if not frames:
        return np.zeros((1, 160, 160), dtype=np.uint8)
    return np.stack(frames, axis=0)


def _write_status(run_root: Path, data: dict[str, Any]) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    payload = dict(data)
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (run_root / "progress.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _state_dict_to_fp16(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if torch.is_tensor(v) and torch.is_floating_point(v):
            out[k] = v.detach().cpu().half()
        elif torch.is_tensor(v):
            out[k] = v.detach().cpu()
        else:
            out[k] = v
    return out


def _state_dict_to_fp32(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if torch.is_tensor(v) and torch.is_floating_point(v):
            out[k] = v.float()
        else:
            out[k] = v
    return out


def _pack_oof_record_v6(rec: dict[str, Any], probs_frame_np: np.ndarray) -> dict[str, Any]:
    return {
        "sample_uid": rec["sample_uid"],
        "roi_key": rec["roi_key"],
        "dataset": rec.get("dataset"),
        "session_id": rec.get("session_id"),
        "source_video": rec.get("source_video"),
        "behavior": rec.get("behavior"),
        "clip_id": rec.get("clip_id"),
        "lighting": rec.get("lighting", "unknown"),
        "label_4way": int(rec["label_4way"]),
        "static_known": True,
        "n_frames": int(rec.get("n_frames", probs_frame_np.shape[0])),
        "kp_coverage": float(rec.get("kp_coverage", 1.0)),
        "v6_fold": int(rec["v6_fold"]),
        "v5_fold": int(rec.get("v5_fold", rec["v6_fold"])),
        "in_v4_val_ood_clean": bool(rec.get("in_v4_val_ood_clean", False)),
        "in_v4_val_total_ood": bool(rec.get("in_v4_val_total_ood", False)),
        "tags": dict(rec.get("tags") or {}),
        "probs_frame": torch.from_numpy(np.asarray(probs_frame_np, dtype=np.float32)).half(),
    }


def _oof_to_numpy_records(oof_recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in oof_recs:
        item = dict(r)
        pf = item["probs_frame"]
        if torch.is_tensor(pf):
            item["probs_frame"] = pf.float().cpu().numpy()
        else:
            item["probs_frame"] = np.asarray(pf, dtype=np.float32)
        out.append(item)
    return out


class _ModelEMA:
    """Lightweight Exponential Moving Average tracker with step warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k]
            if torch.is_floating_point(v):
                v.mul_(d).add_(src.detach(), alpha=1.0 - d)
            else:
                v.copy_(src)


def _extract_roi_clip_tensors(
    r: dict[str, Any],
    roi_cache: dict[str, np.ndarray],
    device: torch.device,
    stride_default: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    gray_u8 = roi_cache[r["roi_key"]]
    roi_st = int(r.get("roi_stride", 1))
    t_len = int(r["n_frames"])
    t_roi = min(len(gray_u8), (t_len + roi_st - 1) // roi_st)
    base_stride = 1 if roi_st >= 2 else stride_default
    gray_t = torch.from_numpy(gray_u8[:t_roi]).to(device=device, dtype=torch.float32) / 255.0
    pre = bool(r.get("roi_meta_prestrided", False))
    tbox_t = (r["target_box_crop"][:t_roi] if pre else r["target_box_crop"][:t_len:roi_st][:t_roi]).to(
        device=device, dtype=torch.float32
    )
    nbox_t = (r["neighbor_boxes_crop"][:t_roi] if pre else r["neighbor_boxes_crop"][:t_len:roi_st][:t_roi]).to(
        device=device, dtype=torch.float32
    )
    det_t = r["box_detected"][:t_len:roi_st][:t_roi].to(device=device, dtype=torch.bool)
    return gray_t, tbox_t, nbox_t, det_t, t_roi, base_stride


def _make_train_batch_tubes_v6(
    recs: list[dict[str, Any]],
    loss_weights: list[float],
    roi_cache: dict[str, np.ndarray],
    train_stats: dict[str, Any],
    device: torch.device,
    rng: np.random.Generator,
    *,
    num_frames: int = 32,
    stride: int = 2,
    out_size: int = 160,
    full_span_prob: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build dual-mode V6 training tubes (p=0.50 adaptive full-clip span + p=0.50 tight local window)."""
    from mouse_behavior.features_v4 import build_v4_video_tube_gpu
    from mouse_behavior.v6_pure_individual import (
        apply_v5_tube_affine_jitter,
        sample_v5_photometric_params,
        sample_v5_vision_tube_spatial_aug,
        sample_v6_vision_tube_indices,
    )

    tubes, masks, ys, sws = [], [], [], []
    for idx_r, r in enumerate(recs):
        gray_t, tbox_t, nbox_t, det_t, t_roi, base_stride = _extract_roi_clip_tensors(
            r, roi_cache, device, stride_default=stride
        )
        p_aug = sample_v5_photometric_params(r, train_stats, rng)
        s_aug = sample_v5_vision_tube_spatial_aug(rng)
        speed_f = float(s_aug.get("speed_factor", 1.0))

        pos_np, _mode = sample_v6_vision_tube_indices(
            t_roi,
            num_frames=num_frames,
            base_stride=base_stride,
            rng=rng,
            speed_factor=speed_f,
            full_span_prob=full_span_prob,
        )
        idx_warp = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
        sub_gray = gray_t[idx_warp]
        sub_tbox = tbox_t[idx_warp]
        sub_nbox = nbox_t[idx_warp]
        sub_det = det_t[idx_warp]

        tube, s_idx_local = build_v4_video_tube_gpu(
            sub_gray,
            sub_tbox,
            sub_nbox,
            sub_det,
            num_frames=num_frames,
            stride=1,
            out_size=out_size,
            start_frame=0,
            rotate_deg=float(s_aug.get("rotate_deg", 0.0)),
            flip_h=bool(s_aug.get("flip_h", False)),
            flip_v=bool(s_aug.get("flip_v", False)),
            gamma_val=float(p_aug.get("gamma_val", 1.0)),
            brightness_shift=float(p_aug.get("brightness_shift", 0.0)),
            contrast_scale=float(p_aug.get("contrast_scale", 1.0)),
            blur_downscale=p_aug.get("blur_downscale", None),
            noise_std=float(p_aug.get("noise_std", 0.0)),
        )
        tube = apply_v5_tube_affine_jitter(
            tube,
            scale=float(s_aug.get("scale", 1.0)),
            shift_x=float(s_aug.get("shift_x", 0.0)),
            shift_y=float(s_aug.get("shift_y", 0.0)),
        )
        m = sub_det[s_idx_local]
        if not bool(m.any().item()):
            m = torch.ones_like(m)

        tubes.append(tube)
        masks.append(m)
        ys.append(int(r["label_4way"]))
        sws.append(float(loss_weights[idx_r]))

    return (
        torch.stack(tubes, dim=0),
        torch.stack(masks, dim=0),
        torch.tensor(ys, device=device, dtype=torch.long),
        torch.tensor(sws, device=device, dtype=torch.float32),
    )


def _eval_vision_multiwindow_v6(
    model: nn.Module,
    recs: list[dict[str, Any]],
    roi_cache: dict[str, np.ndarray],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    num_frames: int = 32,
    stride: int = 2,
    out_size: int = 160,
    bsz: int = 8,
    max_local_windows: int = 3,
    use_tta: bool = True,
) -> list[dict[str, Any]]:
    """Multi-window sliding evaluation (100% clean) covering full clip + up to 3 local sliding windows."""
    from mouse_behavior.features_v4 import build_v4_video_tube_gpu
    from mouse_behavior.v6_pure_individual import (
        aggregate_v6_window_probs,
        build_v6_eval_windows,
    )

    model.eval()
    out: list[dict[str, Any]] = []

    # Build batched window tubes across clips for maximum A100 utilization
    pending_tubes: list[torch.Tensor] = []
    pending_meta: list[tuple[int, np.ndarray, str]] = []
    clip_specs: list[dict[str, Any]] = []
    clip_window_results: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    def _flush_pending() -> None:
        if not pending_tubes:
            return
        batch_t = torch.stack(pending_tubes, dim=0)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            p = F.softmax(model(batch_t)["logits"].float(), dim=-1)
            if use_tta:
                p = 0.5 * (p + F.softmax(model(torch.flip(batch_t, dims=(-1,)))["logits"].float(), dim=-1))
        p_np = p.cpu().numpy()
        for j, (clip_idx, idx_arr, _wname) in enumerate(pending_meta):
            clip_window_results.setdefault(clip_idx, []).append((idx_arr, p_np[j]))
        pending_tubes.clear()
        pending_meta.clear()

    with torch.no_grad():
        for c_idx, r in enumerate(recs):
            gray_t, tbox_t, nbox_t, det_t, t_roi, base_stride = _extract_roi_clip_tensors(
                r, roi_cache, device, stride_default=stride
            )
            windows = build_v6_eval_windows(
                t_roi,
                num_frames=num_frames,
                base_stride=base_stride,
                max_local_windows=max_local_windows,
            )
            clip_specs.append({"rec": r, "t_roi": t_roi, "det_np": det_t.cpu().numpy()})
            for idx_arr, wname in windows:
                idx_t = torch.from_numpy(idx_arr).to(device=device, dtype=torch.long)
                tube, _ = build_v4_video_tube_gpu(
                    gray_t[idx_t],
                    tbox_t[idx_t],
                    nbox_t[idx_t],
                    det_t[idx_t],
                    num_frames=num_frames,
                    stride=1,
                    out_size=out_size,
                    start_frame=0,
                    rotate_deg=0.0,
                    flip_h=False,
                    flip_v=False,
                    gamma_val=1.0,
                    brightness_shift=0.0,
                    contrast_scale=1.0,
                    blur_downscale=None,
                    noise_std=0.0,
                )
                pending_tubes.append(tube)
                pending_meta.append((c_idx, idx_arr, wname))
                if len(pending_tubes) >= bsz:
                    _flush_pending()

        _flush_pending()

    for c_idx, spec in enumerate(clip_specs):
        win_pairs = clip_window_results.get(c_idx, [])
        idx_list = [x[0] for x in win_pairs]
        prob_list = [x[1] for x in win_pairs]
        pf = aggregate_v6_window_probs(
            spec["t_roi"],
            idx_list,
            prob_list,
            det_mask_roi=spec["det_np"],
        )
        out.append(_pack_oof_record_v6(spec["rec"], pf))
    return out


def _train_convnext_tsm_fold_v6(
    fold: int,
    train_recs: list[dict[str, Any]],
    es_val_recs: list[dict[str, Any]],
    roi_cache: dict[str, np.ndarray],
    train_stats: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype,
    epochs: int,
    bsz: int,
    steps_per_ep: int,
    num_frames: int,
    out_size: int,
    run_root: Path,
    *,
    warmup_epochs: int = 2,
    ema_decay: float = 0.995,
    max_local_windows: int = 3,
) -> tuple[nn.Module, dict[str, Any]]:
    from mouse_behavior.models.v4_vision_only import build_v4_vision_model
    from mouse_behavior.v6_pure_individual import (
        compute_v6_hard_case_weights,
        evaluate_v6_predictions,
        v6_context_mil_loss,
    )

    f_dir = run_root / "convnext_tsm" / f"fold_{fold}"
    f_dir.mkdir(parents=True, exist_ok=True)
    ck_p = f_dir / "best.pt"
    if ck_p.exists():
        m = build_v4_vision_model("convnext_tsm", num_classes=4, num_frames=num_frames, pretrained=False).to(device)
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        m.load_state_dict(_state_dict_to_fp32(ck["model_state"]))
        m.eval()
        print(f"[V6 R2 convnext_tsm f{fold}] cached, skipping", flush=True)
        return m, {
            "arch": "convnext_tsm",
            "fold": fold,
            "skipped": True,
            "best_es_val_3t_f1": ck.get("best_es_val_3t_f1"),
            "best_source": ck.get("best_source", "cached"),
        }

    _set_seed(5600 + fold * 31)
    model = build_v4_vision_model(
        "convnext_tsm", num_classes=4, num_frames=num_frames, pretrained=True, dropout=0.25
    ).to(device)
    ema_tracker = _ModelEMA(model, decay=ema_decay)

    head_params = [
        p
        for n, p in model.named_parameters()
        if any(k in n for k in ("proj.", "temporal.", "cls_head.", "supcon_head.", "out_norm.", "norm."))
    ]
    head_ids = {id(p) for p in head_params}
    bb_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": 1.2e-4}, {"params": head_params, "lr": 6e-4}],
        weight_decay=1e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

    cnt = [max(1, sum(1 for r in train_recs if int(r["label_4way"]) == c)) for c in range(4)]
    cw = torch.tensor([(sum(cnt) / (4.0 * c)) ** 0.45 for c in cnt], device=device, dtype=torch.float32)
    sample_probs, loss_weights = compute_v6_hard_case_weights(train_recs)

    rng = np.random.default_rng(6600 + fold * 41)
    best_score = -1.0
    best_ep = 0
    best_source = "raw"
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.choice(len(train_recs), size=steps_per_ep * bsz, replace=True, p=sample_probs)
        loss_sum = 0.0
        for si in range(steps_per_ep):
            sub_idx = order[si * bsz : (si + 1) * bsz]
            b_recs = [train_recs[int(i)] for i in sub_idx]
            b_lws = [float(loss_weights[int(i)]) for i in sub_idx]
            tubes, masks, y, sw = _make_train_batch_tubes_v6(
                b_recs, b_lws, roi_cache, train_stats, device, rng,
                num_frames=num_frames, stride=2, out_size=out_size, full_span_prob=0.50,
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(tubes)
                loss = v6_context_mil_loss(
                    out["logits"],
                    out["embed"],
                    y,
                    masks,
                    sw,
                    class_weights=cw,
                    epoch=ep,
                    warmup_epochs=warmup_epochs,
                    supcon_weight=0.10,
                    tmse_weight=0.05,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema_tracker.update(model)
            loss_sum += float(loss.detach().item())
        sched.step()

        # Early-stop strictly on CLEAN multi-window inner es_val_recs (NEVER touches outer test_recs!)
        if ep % 2 == 0 or ep >= epochs - 2:
            raw_recs = _oof_to_numpy_records(
                _eval_vision_multiwindow_v6(
                    model, es_val_recs, roi_cache, device, amp_dtype,
                    num_frames=num_frames, out_size=out_size, bsz=bsz,
                    max_local_windows=max_local_windows, use_tta=False,
                )
            )
            raw_mil = float(
                (evaluate_v6_predictions(raw_recs, decoding_mode="context_mil").get("raw") or {})
                .get("clip_level", {}).get("macro_3target", {}).get("f1") or 0.0
            )
            raw_mean = float(
                (evaluate_v6_predictions(raw_recs, decoding_mode="mean").get("raw") or {})
                .get("clip_level", {}).get("macro_3target", {}).get("f1") or 0.0
            )
            raw_sc = 0.6 * raw_mil + 0.4 * raw_mean

            ema_recs = _oof_to_numpy_records(
                _eval_vision_multiwindow_v6(
                    ema_tracker.ema, es_val_recs, roi_cache, device, amp_dtype,
                    num_frames=num_frames, out_size=out_size, bsz=bsz,
                    max_local_windows=max_local_windows, use_tta=False,
                )
            )
            ema_mil = float(
                (evaluate_v6_predictions(ema_recs, decoding_mode="context_mil").get("raw") or {})
                .get("clip_level", {}).get("macro_3target", {}).get("f1") or 0.0
            )
            ema_mean = float(
                (evaluate_v6_predictions(ema_recs, decoding_mode="mean").get("raw") or {})
                .get("clip_level", {}).get("macro_3target", {}).get("f1") or 0.0
            )
            ema_sc = 0.6 * ema_mil + 0.4 * ema_mean

            ep_best = max(raw_sc, ema_sc)
            ep_src = "ema" if ema_sc >= raw_sc else "raw"
            print(
                f"[V6 R2 convnext_tsm f{fold}] ep {ep}/{epochs} loss={loss_sum/steps_per_ep:.4f} "
                f"es_val_3t raw={raw_sc:.4f} (mil={raw_mil:.3f}) ema={ema_sc:.4f} (mil={ema_mil:.3f}) "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if ep_best >= best_score:
                best_score = ep_best
                best_ep = ep
                best_source = ep_src
                src_mod = ema_tracker.ema if ep_src == "ema" else model
                best_state = {k: v.detach().cpu().clone() for k, v in src_mod.state_dict().items()}
        else:
            print(
                f"[V6 R2 convnext_tsm f{fold}] ep {ep}/{epochs} loss={loss_sum/steps_per_ep:.4f} "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    torch.save(
        {
            "schema": "v6_route2_convnext_tsm_v1",
            "arch": "convnext_tsm",
            "fold": fold,
            "num_frames": num_frames,
            "out_size": out_size,
            "model_state": best_state,
            "best_es_val_3t_f1": round(best_score, 4),
            "best_epoch": best_ep,
            "best_source": best_source,
            "has_empirical_dark": bool(train_stats.get("has_empirical_dark", False)),
        },
        ck_p,
    )
    model.load_state_dict(best_state)
    model.eval()
    del ema_tracker
    return model, {
        "arch": "convnext_tsm",
        "fold": fold,
        "best_epoch": best_ep,
        "best_source": best_source,
        "best_es_val_3t_f1": round(best_score, 4),
        "has_empirical_dark": bool(train_stats.get("has_empirical_dark", False)),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def _benchmark_throughput(model: nn.Module, device: torch.device, amp_dtype: torch.dtype, num_frames: int, out_size: int) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        x = torch.randn((4, 4, num_frames, out_size, out_size), device=device)
        for _ in range(3):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _ = model(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _ = model(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    raw_frames = iters * 4 * num_frames * 2
    ms_per_100f = (dt * 1000.0) * (100.0 / raw_frames)
    realtime_x = (raw_frames / 30.0) / max(dt, 1e-6)
    return {"ms_per_100_raw_frames": round(ms_per_100f, 3), "realtime_x_at_30fps": round(realtime_x, 1)}


def _evaluate_model_subsets_v6(oof_recs: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    from mouse_behavior.v6_pure_individual import (
        evaluate_v6_predictions,
        fit_v6_nested_oof_calibration,
    )

    np_recs = _oof_to_numpy_records(oof_recs)
    cal_mean = fit_v6_nested_oof_calibration(np_recs, fold_key="v6_fold", tune_mil=False)
    cal_mil = fit_v6_nested_oof_calibration(np_recs, fold_key="v6_fold", tune_mil=True)

    subsets = {
        "pure_individual_all": np_recs,
        "v4_val_ood_clean": [r for r in np_recs if r.get("in_v4_val_ood_clean")],
        "v4_val_total_ood": [r for r in np_recs if r.get("in_v4_val_total_ood")],
    }
    metrics = {
        "clip_mean": {
            name: evaluate_v6_predictions(
                sub, per_fold_calibs=cal_mean["per_fold_calibs"], fold_key="v6_fold", decoding_mode="mean"
            )
            for name, sub in subsets.items()
        },
        "context_mil": {
            name: evaluate_v6_predictions(
                sub, per_fold_calibs=cal_mil["per_fold_calibs"], fold_key="v6_fold", decoding_mode="context_mil"
            )
            for name, sub in subsets.items()
        },
    }
    calib_payload = {
        "clip_mean": {
            "deploy_calib": cal_mean["deploy_calib"],
            "per_fold_calibs": {str(k): v for k, v in cal_mean["per_fold_calibs"].items()},
        },
        "context_mil": {
            "deploy_calib": cal_mil["deploy_calib"],
            "per_fold_calibs": {str(k): v for k, v in cal_mil["per_fold_calibs"].items()},
        },
    }
    return metrics, calib_payload


def _pack_fp16_deploy_zip_v6(run_root: Path, deploy_zip: Path, folds: list[int]) -> dict[str, Any]:
    deploy_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = deploy_zip.with_suffix(".tmp.zip")
    files_added: list[str] = []

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in folds:
            rel = f"convnext_tsm/fold_{f}/best.pt"
            src = run_root / rel
            if src.is_file():
                ck = torch.load(src, map_location="cpu", weights_only=False)
                ck_fp16 = dict(ck)
                if isinstance(ck_fp16.get("model_state"), dict):
                    ck_fp16["model_state"] = _state_dict_to_fp16(ck_fp16["model_state"])
                ck_fp16["weights_dtype"] = "float16"
                buf = io.BytesIO()
                torch.save(ck_fp16, buf)
                zf.writestr(rel, buf.getvalue())
                files_added.append(rel)

        for extra_rel in (
            "summary_v6_route2.json",
            "v6_route2_calib.json",
            "oof_predictions/oof_convnext_tsm_v6.pt",
        ):
            p = run_root / extra_rel
            if p.is_file():
                zf.write(p, arcname=extra_rel)
                files_added.append(extra_rel)

    tmp_zip.replace(deploy_zip)
    return {"zip_path": str(deploy_zip), "bytes": deploy_zip.stat().st_size, "files": files_added}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Colab V6 Route 2 Pure-Individual Context-MIL Vision-Only (ConvNeXt-TSM ONLY) Training"
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--roi-dir", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--overrides-json", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("V6_R2_EPOCHS", "0")), help="0 = auto (15 on >=22GB GPU else 12)")
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("V6_R2_BATCH_SIZE", "0")), help="0 = auto (8 on >=22GB GPU else 4)")
    parser.add_argument("--steps-per-ep", type=int, default=int(os.environ.get("V6_R2_STEPS_PER_EP", "0")), help="0 = auto (160 on >=22GB GPU else 110)")
    parser.add_argument("--num-frames", type=int, default=int(os.environ.get("V6_R2_NUM_FRAMES", "32")))
    parser.add_argument("--out-size", type=int, default=int(os.environ.get("V6_R2_OUT_SIZE", "160")))
    parser.add_argument("--warmup-epochs", type=int, default=int(os.environ.get("V6_R2_WARMUP_EPOCHS", "2")))
    parser.add_argument("--max-local-windows", type=int, default=3)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--folds", type=str, default="0,1,2")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t_all = time.perf_counter()
    args = parse_args(argv)
    work_dir: Path = args.work_dir
    repo_dir = _bootstrap_repo(work_dir, args.repo_dir)
    roi_dir = args.roi_dir if args.roi_dir is not None else (work_dir / "roi_v4")
    v6_base = work_dir / "runs" / "v6_pure_individual"
    run_root = args.run_root if args.run_root is not None else (v6_base / "route2_vision")
    oof_dir = run_root / "oof_predictions"
    run_root.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _run_route2_v6(args, work_dir, repo_dir, roi_dir, v6_base, run_root, oof_dir, t_all)
    except Exception as exc:
        _write_status(run_root, {"stage": "error", "done": True, "error": f"{type(exc).__name__}: {exc}"})
        raise


def _run_route2_v6(
    args: argparse.Namespace,
    work_dir: Path,
    repo_dir: Path,
    roi_dir: Path,
    v6_base: Path,
    run_root: Path,
    oof_dir: Path,
    t_all: float,
) -> int:
    from mouse_behavior.v6_pure_individual import (
        DEFAULT_V6_OVERRIDES_RELPATH,
        fit_train_domain_photometric_stats,
        get_v6_fold_partitions,
        prepare_v6_pure_individual_corpus,
        verify_v6_zero_leakage,
    )

    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    is_big_gpu = vram_gb >= 22.0
    epochs = args.epochs if args.epochs > 0 else (15 if is_big_gpu else 12)
    bsz = args.batch_size if args.batch_size > 0 else (8 if is_big_gpu else 4)
    steps_per_ep = args.steps_per_ep if args.steps_per_ep > 0 else (160 if is_big_gpu else 110)

    print(
        f"=== V6 Route 2 Pure-Individual Context-MIL (ConvNeXt-TSM ONLY) on {gpu_name} ({vram_gb:.1f}GB, {amp_dtype}) "
        f"ep={epochs} bsz={bsz} steps={steps_per_ep} warmup={args.warmup_epochs} folds={folds} ===",
        flush=True,
    )

    overrides_path = args.overrides_json if args.overrides_json is not None else (repo_dir / DEFAULT_V6_OVERRIDES_RELPATH)
    meta_xz = work_dir / "corpus_v4_meta_compact.pt.xz"
    meta_p = meta_xz if meta_xz.exists() else (work_dir / "corpus_v4_meta.pt.gz")
    opener = lzma.open if str(meta_p).endswith(".xz") else gzip.open
    with opener(meta_p, "rb") as gf:
        raw_records = torch.load(gf, map_location="cpu", weights_only=False)

    # IDENTICAL split pipeline as Route 1 -> exact fold-by-fold alignment for zero-leakage Fusion!
    records, corpus_report = prepare_v6_pure_individual_corpus(
        raw_records,
        overrides_path=overrides_path,
        n_folds=3,
        seed=args.seed,
        fold_key="v6_fold",
        require_features_v4=True,
    )
    print(
        f"[V6 R2] Pure-Individual corpus: {len(raw_records)} raw -> {len(records)} pure records "
        f"(0 social, {corpus_report['override_report']['relabels_applied']} relabels, "
        f"{corpus_report['override_report']['dropped_quarantined_total']} quarantined dropped, "
        f"{corpus_report['n_unique_sessions']} sessions)",
        flush=True,
    )

    unique_keys = sorted({r["roi_key"] for r in records})
    roi_cache = {k: _read_gray_mp4(roi_dir / f"{k}.mp4") for k in unique_keys}
    print(f"[V6 R2] Preloaded {len(roi_cache)} unique ROIs in {time.perf_counter()-t_all:.1f}s", flush=True)

    conv_meta: list[dict[str, Any]] = []
    oof_conv: list[dict[str, Any]] = []
    tp_conv: dict[str, float] | None = None

    for f in folds:
        parts = get_v6_fold_partitions(records, f, fold_key="v6_fold", use_inner_es_val=True)
        tr = parts["train"]
        es_va = parts["es_val"]
        te = parts["test"]

        verify_v6_zero_leakage(records, fold_key="v6_fold", train_recs=tr, eval_recs=es_va)
        verify_v6_zero_leakage(records, fold_key="v6_fold", train_recs=tr + es_va, eval_recs=te)

        train_stats = fit_train_domain_photometric_stats(tr, roi_cache, seed=5600 + f)

        _write_status(run_root, {"stage": f"v6_r2_convnext_tsm_fold_{f}", "fold": f, "done": False})
        model, info = _train_convnext_tsm_fold_v6(
            f, tr, es_va, roi_cache, train_stats, device, amp_dtype,
            epochs, bsz, steps_per_ep, args.num_frames, args.out_size, run_root,
            warmup_epochs=args.warmup_epochs,
            ema_decay=args.ema_decay,
            max_local_windows=args.max_local_windows,
        )
        conv_meta.append(info)

        if tp_conv is None:
            tp_conv = _benchmark_throughput(model, device, amp_dtype, args.num_frames, args.out_size)

        # Multi-window sliding evaluation strictly on sealed outer test fold `te` (100% clean + H-flip TTA)
        _write_status(run_root, {"stage": f"v6_r2_eval_oof_fold_{f}", "fold": f, "done": False})
        f_oof = _eval_vision_multiwindow_v6(
            model, te, roi_cache, device, amp_dtype,
            num_frames=args.num_frames, out_size=args.out_size, bsz=bsz,
            max_local_windows=args.max_local_windows, use_tta=True,
        )
        torch.save({"fold": f, "convnext_tsm_v6": f_oof}, oof_dir / f"fold_{f}_r2_oof.pt")
        oof_conv.extend(f_oof)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    torch.save(oof_conv, oof_dir / "oof_convnext_tsm_v6.pt")

    _write_status(run_root, {"stage": "v6_r2_nested_calibration_and_eval", "done": False})
    eval_conv, cal_conv = _evaluate_model_subsets_v6(oof_conv)

    calib_out = {
        "schema": "v6_route2_calib_v1",
        "convnext_tsm_v6": cal_conv,
    }
    (run_root / "v6_route2_calib.json").write_text(json.dumps(calib_out, indent=2), encoding="utf-8")

    summary = {
        "schema": "v6_route2_summary_v1",
        "route": "v6_route2_vision_only",
        "arch": "convnext_tsm",
        "swin3d_t_dropped": True,
        "multi_window_eval_max_local": args.max_local_windows,
        "gpu": gpu_name,
        "amp_dtype": str(amp_dtype),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "corpus_report": corpus_report,
        "convnext_tsm": conv_meta,
        "throughput": {"convnext_tsm": tp_conv},
        "oof_predictions_dir": str(oof_dir),
        "metrics_nested_oof": {
            "convnext_tsm_v6": eval_conv,
        },
    }
    summary_path = run_root / "summary_v6_route2.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    v6_base.mkdir(parents=True, exist_ok=True)
    shutil.copy2(summary_path, v6_base / "summary_v6_route2.json")

    deploy_zip = v6_base / "v6_route2_vision_deploy.zip"
    zip_info = _pack_fp16_deploy_zip_v6(run_root, deploy_zip, folds)
    if work_dir.is_dir() and deploy_zip.resolve() != (work_dir / deploy_zip.name).resolve():
        shutil.copy2(deploy_zip, work_dir / deploy_zip.name)
    summary["deploy_zip"] = zip_info
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copy2(summary_path, v6_base / "summary_v6_route2.json")

    _write_status(
        run_root,
        {
            "stage": "complete",
            "done": True,
            "error": None,
            "summary_path": str(summary_path),
            "deploy_zip": str(deploy_zip),
        },
    )
    uni_mean = eval_conv["clip_mean"]["pure_individual_all"]
    uni_mil = eval_conv["context_mil"]["pure_individual_all"]
    print(
        "V6_ROUTE2_COMPLETE",
        json.dumps(
            {
                "convnext_mean_cal_3t": uni_mean["calibrated"]["clip_level"]["macro_3target"] if uni_mean.get("calibrated") else None,
                "convnext_mil_cal_3t": uni_mil["calibrated"]["clip_level"]["macro_3target"] if uni_mil.get("calibrated") else None,
                "throughput": tp_conv,
                "deploy_zip_mb": round(zip_info["bytes"] / 1e6, 2),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
