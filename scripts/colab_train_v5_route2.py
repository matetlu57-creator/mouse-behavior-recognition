"""Colab V5 Route 2: Unified Vision-Only ConvNeXt-TSM Training (100% keypoint-free, Swin3D-T dropped).

Shares IDENTICAL zero-leakage session-disjoint 3-fold splits (`v5_fold`) with V5 Route 1 so that
`colab_eval_v5_fusion.py` performs exact, leakage-free Route 1 + Route 2 fusion & nested-OOF calibration.

Key upgrades over V4 Route 2:
  - Trains on the full Unified deduplicated corpus (TOTAL + HEUR2, 5,375 multimodal-complete clips).
  - Drops underfit Swin3D-T completely; focuses full A100 BF16 compute budget on 3-fold ConvNeXt-TSM (15 epochs + EMA).
  - Strictly in-train-fold photometric stats (`fit_train_domain_photometric_stats`), hard-case weights
    (`compute_v5_hard_case_weights`), calibrated Bright->Dark IR / Dark->Bright / cross-camera augmentation
    (`sample_v5_photometric_params`), 360-deg rotation + H/V flip + wall-preserving affine scale/shift jitter
    (`sample_v5_vision_tube_spatial_aug`, `apply_v5_tube_affine_jitter`), and temporal stride/speed jitter (0.8x-1.25x).
  - Sealed outer test fold (`v5_fold == f`) is NEVER touched by training, stats, early stopping (`es_val`), or calibration.
  - Saves compact fp16 OOF predictions, benchmarks A100 throughput, runs nested-OOF calibration across
    Unified-All / V4 Val-OOD-Clean / V4 Val-Total-OOD, and packs FP16 deploy zip.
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

DEFAULT_WORK = Path(os.environ.get("V5_WORK_DIR", "/content/work_v5"))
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


def _pack_oof_record(rec: dict[str, Any], probs_frame_np: np.ndarray) -> dict[str, Any]:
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
        "static_known": bool(rec.get("static_known", True)),
        "v5_fold": int(rec["v5_fold"]),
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


def _make_batch_tubes_v5(
    recs: list[dict[str, Any]],
    loss_weights: list[float] | None,
    roi_cache: dict[str, np.ndarray],
    train_stats: dict[str, Any] | None,
    device: torch.device,
    rng: np.random.Generator | None,
    *,
    num_frames: int = 32,
    stride: int = 2,
    out_size: int = 160,
    is_train: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from mouse_behavior.features_v4 import build_v4_video_tube_gpu
    from mouse_behavior.v5_splits_and_aug import (
        apply_v5_tube_affine_jitter,
        sample_v5_photometric_params,
        sample_v5_vision_tube_spatial_aug,
    )

    tubes, masks, ys, sws, sks = [], [], [], [], []
    for idx_r, r in enumerate(recs):
        gray_u8 = roi_cache[r["roi_key"]]
        roi_st = int(r.get("roi_stride", 1))
        t_len = int(r["n_frames"])
        t_roi = min(len(gray_u8), (t_len + roi_st - 1) // roi_st)
        base_stride = 1 if roi_st >= 2 else stride
        gray_t = torch.from_numpy(gray_u8[:t_roi]).to(device=device, dtype=torch.float32) / 255.0
        pre = bool(r.get("roi_meta_prestrided", False))
        tbox_t = (r["target_box_crop"][:t_roi] if pre else r["target_box_crop"][:t_len:roi_st][:t_roi]).to(
            device=device, dtype=torch.float32
        )
        nbox_t = (r["neighbor_boxes_crop"][:t_roi] if pre else r["neighbor_boxes_crop"][:t_len:roi_st][:t_roi]).to(
            device=device, dtype=torch.float32
        )
        det_t = r["box_detected"][:t_len:roi_st][:t_roi].to(device=device, dtype=torch.bool)

        if is_train and rng is not None and train_stats is not None:
            p_aug = sample_v5_photometric_params(r, train_stats, rng)
            s_aug = sample_v5_vision_tube_spatial_aug(rng)
            speed_f = float(s_aug.get("speed_factor", 1.0))
            eff_step = float(base_stride) * speed_f
            eff_span = max(1, int(round((num_frames - 1) * eff_step))) + 1
            st = int(rng.integers(0, max(1, t_roi - eff_span + 1))) if t_roi > eff_span else 0

            # Continuous temporal stride/speed jitter preserving exact frame-box alignment
            if abs(speed_f - 1.0) > 1e-3 and t_roi > 1:
                pos = np.round(st + np.arange(num_frames, dtype=np.float64) * eff_step).astype(np.int64)
                pos = np.clip(pos, 0, t_roi - 1)
                idx_warp = torch.from_numpy(pos).to(device=device, dtype=torch.long)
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
                m = sub_det[s_idx_local]
            else:
                tube, s_idx = build_v4_video_tube_gpu(
                    gray_t,
                    tbox_t,
                    nbox_t,
                    det_t,
                    num_frames=num_frames,
                    stride=base_stride,
                    out_size=out_size,
                    start_frame=st,
                    rotate_deg=float(s_aug.get("rotate_deg", 0.0)),
                    flip_h=bool(s_aug.get("flip_h", False)),
                    flip_v=bool(s_aug.get("flip_v", False)),
                    gamma_val=float(p_aug.get("gamma_val", 1.0)),
                    brightness_shift=float(p_aug.get("brightness_shift", 0.0)),
                    contrast_scale=float(p_aug.get("contrast_scale", 1.0)),
                    blur_downscale=p_aug.get("blur_downscale", None),
                    noise_std=float(p_aug.get("noise_std", 0.0)),
                )
                m = det_t[s_idx]

            # Mild wall-preserving spatial scale/shift jitter
            tube = apply_v5_tube_affine_jitter(
                tube,
                scale=float(s_aug.get("scale", 1.0)),
                shift_x=float(s_aug.get("shift_x", 0.0)),
                shift_y=float(s_aug.get("shift_y", 0.0)),
            )
            sw_val = float(loss_weights[idx_r]) if loss_weights is not None else 1.0
        else:
            # 100% CLEAN un-augmented clip for es_val & outer test evaluation!
            tube, s_idx = build_v4_video_tube_gpu(
                gray_t,
                tbox_t,
                nbox_t,
                det_t,
                num_frames=num_frames,
                stride=base_stride,
                out_size=out_size,
                start_frame=None,
                rotate_deg=0.0,
                flip_h=False,
                flip_v=False,
                gamma_val=1.0,
                brightness_shift=0.0,
                contrast_scale=1.0,
                blur_downscale=None,
                noise_std=0.0,
            )
            m = det_t[s_idx]
            sw_val = 1.0

        if not bool(m.any().item()):
            m = torch.ones_like(m)
        tubes.append(tube)
        masks.append(m)
        ys.append(int(r["label_4way"]))
        sws.append(sw_val)
        sks.append(bool(r["static_known"]))

    return (
        torch.stack(tubes, dim=0),
        torch.stack(masks, dim=0),
        torch.tensor(ys, device=device, dtype=torch.long),
        torch.tensor(sws, device=device, dtype=torch.float32),
        torch.tensor(sks, device=device, dtype=torch.bool),
    )


def _eval_vision_clean(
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
    use_tta: bool = True,
) -> list[dict[str, Any]]:
    active = [r for r in recs if r["static_known"]]
    out: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for st in range(0, len(active), bsz):
            b_recs = active[st : st + bsz]
            tubes, masks, _, _, _ = _make_batch_tubes_v5(
                b_recs, None, roi_cache, None, device, None,
                num_frames=num_frames, stride=stride, out_size=out_size, is_train=False,
            )
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                p = F.softmax(model(tubes)["logits"].float(), dim=-1)
                if use_tta:
                    p = 0.5 * (p + F.softmax(model(torch.flip(tubes, dims=(-1,)))["logits"].float(), dim=-1))
            p_np = p.cpu().numpy()
            m_np = masks.cpu().numpy()
            for i, r in enumerate(b_recs):
                pf = p_np[i][m_np[i]] if m_np[i].any() else p_np[i][:1]
                out.append(_pack_oof_record(r, pf))
    return out


def _train_convnext_tsm_fold(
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
    ema_decay: float = 0.995,
) -> tuple[nn.Module, dict[str, Any]]:
    from mouse_behavior.models.v4_multimodal import v4_joint_loss
    from mouse_behavior.models.v4_vision_only import build_v4_vision_model
    from mouse_behavior.v5_splits_and_aug import (
        compute_v5_hard_case_weights,
        evaluate_v5_predictions,
    )

    f_dir = run_root / "convnext_tsm" / f"fold_{fold}"
    f_dir.mkdir(parents=True, exist_ok=True)
    ck_p = f_dir / "best.pt"
    if ck_p.exists():
        m = build_v4_vision_model("convnext_tsm", num_classes=4, num_frames=num_frames, pretrained=False).to(device)
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        m.load_state_dict(_state_dict_to_fp32(ck["model_state"]))
        m.eval()
        print(f"[V5 R2 convnext_tsm f{fold}] cached, skipping", flush=True)
        return m, {
            "arch": "convnext_tsm",
            "fold": fold,
            "skipped": True,
            "best_es_val_3t_f1": ck.get("best_es_val_3t_f1"),
            "best_source": ck.get("best_source", "cached"),
        }

    _set_seed(5500 + fold * 31)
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

    # Class weights & hard-case sampling strictly on train_recs ONLY
    cnt = [max(1, sum(1 for r in train_recs if r["static_known"] and r["label_4way"] == c)) for c in range(4)]
    cw = torch.tensor([(sum(cnt) / (4.0 * c)) ** 0.45 for c in cnt], device=device, dtype=torch.float32)
    sample_probs, loss_weights = compute_v5_hard_case_weights(train_recs)

    rng = np.random.default_rng(6500 + fold * 41)
    best_f1 = -1.0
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
            tubes, masks, y, sw, sk = _make_batch_tubes_v5(
                b_recs, b_lws, roi_cache, train_stats, device, rng,
                num_frames=num_frames, stride=2, out_size=out_size, is_train=True,
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(tubes)
                loss = v4_joint_loss(
                    out["logits"],
                    out["embed"],
                    y,
                    masks,
                    sw,
                    class_weights=cw,
                    static_known=sk,
                    supcon_weight=0.10,
                    tmse_weight=0.05,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema_tracker.update(model)
            loss_sum += float(loss.detach().item())
        sched.step()

        # Early-stop strictly on CLEAN inner es_val_recs (NEVER touches outer test_recs!)
        if ep % 2 == 0 or ep >= epochs - 2:
            raw_recs = _oof_to_numpy_records(
                _eval_vision_clean(model, es_val_recs, roi_cache, device, amp_dtype, num_frames=num_frames, out_size=out_size, bsz=bsz, use_tta=False)
            )
            raw_f1 = float(
                (evaluate_v5_predictions(raw_recs).get("raw") or {}).get("clip_level", {}).get("macro_3target", {}).get("f1")
                or 0.0
            )

            ema_recs = _oof_to_numpy_records(
                _eval_vision_clean(ema_tracker.ema, es_val_recs, roi_cache, device, amp_dtype, num_frames=num_frames, out_size=out_size, bsz=bsz, use_tta=False)
            )
            ema_f1 = float(
                (evaluate_v5_predictions(ema_recs).get("raw") or {}).get("clip_level", {}).get("macro_3target", {}).get("f1")
                or 0.0
            )

            ep_best = max(raw_f1, ema_f1)
            ep_src = "ema" if ema_f1 >= raw_f1 else "raw"
            print(
                f"[V5 R2 convnext_tsm f{fold}] ep {ep}/{epochs} loss={loss_sum/steps_per_ep:.4f} "
                f"es_val_3t_F1 raw={raw_f1:.4f} ema={ema_f1:.4f} t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if ep_best >= best_f1:
                best_f1 = ep_best
                best_ep = ep
                best_source = ep_src
                src_mod = ema_tracker.ema if ep_src == "ema" else model
                best_state = {k: v.detach().cpu().clone() for k, v in src_mod.state_dict().items()}
        else:
            print(
                f"[V5 R2 convnext_tsm f{fold}] ep {ep}/{epochs} loss={loss_sum/steps_per_ep:.4f} "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    torch.save(
        {
            "arch": "convnext_tsm",
            "fold": fold,
            "num_frames": num_frames,
            "out_size": out_size,
            "model_state": best_state,
            "best_es_val_3t_f1": round(best_f1, 4),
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
        "best_es_val_3t_f1": round(best_f1, 4),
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


def _evaluate_model_subsets(oof_recs: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    from mouse_behavior.v5_splits_and_aug import (
        evaluate_v5_predictions,
        fit_nested_oof_calibration,
    )

    np_recs = _oof_to_numpy_records(oof_recs)
    cal_res = fit_nested_oof_calibration(np_recs, fold_key="v5_fold")
    per_fold_calibs = cal_res["per_fold_calibs"]

    subsets = {
        "unified_all": np_recs,
        "v4_val_ood_clean": [r for r in np_recs if r.get("in_v4_val_ood_clean")],
        "v4_val_total_ood": [r for r in np_recs if r.get("in_v4_val_total_ood")],
    }
    metrics = {
        name: evaluate_v5_predictions(sub, per_fold_calibs=per_fold_calibs, fold_key="v5_fold")
        for name, sub in subsets.items()
    }
    calib_payload = {
        "deploy_calib": cal_res["deploy_calib"],
        "per_fold_calibs": {str(k): v for k, v in per_fold_calibs.items()},
    }
    return metrics, calib_payload


def _pack_fp16_deploy_zip(run_root: Path, deploy_zip: Path, folds: list[int]) -> dict[str, Any]:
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
            "summary_v5_route2.json",
            "v5_route2_calib.json",
            "oof_predictions/oof_convnext_tsm_v5.pt",
        ):
            p = run_root / extra_rel
            if p.is_file():
                zf.write(p, arcname=extra_rel)
                files_added.append(extra_rel)

    tmp_zip.replace(deploy_zip)
    return {"zip_path": str(deploy_zip), "bytes": deploy_zip.stat().st_size, "files": files_added}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colab V5 Route 2 Unified Vision-Only (ConvNeXt-TSM ONLY) Training")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--roi-dir", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("V5_R2_EPOCHS", "0")), help="0 = auto (15 on >=22GB GPU else 12)")
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("V5_R2_BATCH_SIZE", "0")), help="0 = auto (8 on >=22GB GPU else 4)")
    parser.add_argument("--steps-per-ep", type=int, default=int(os.environ.get("V5_R2_STEPS_PER_EP", "0")), help="0 = auto (160 on >=22GB GPU else 110)")
    parser.add_argument("--num-frames", type=int, default=int(os.environ.get("V5_R2_NUM_FRAMES", "32")))
    parser.add_argument("--out-size", type=int, default=int(os.environ.get("V5_R2_OUT_SIZE", "160")))
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--folds", type=str, default="0,1,2")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t_all = time.perf_counter()
    args = parse_args(argv)
    work_dir: Path = args.work_dir
    _bootstrap_repo(work_dir, args.repo_dir)
    roi_dir = args.roi_dir if args.roi_dir is not None else (work_dir / "roi_v4")
    run_root = args.run_root if args.run_root is not None else (work_dir / "runs" / "v5_route2_vision")
    oof_dir = run_root / "oof_predictions"
    run_root.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _run_route2(args, work_dir, roi_dir, run_root, oof_dir, t_all)
    except Exception as exc:
        _write_status(run_root, {"stage": "error", "done": True, "error": f"{type(exc).__name__}: {exc}"})
        raise


def _run_route2(
    args: argparse.Namespace,
    work_dir: Path,
    roi_dir: Path,
    run_root: Path,
    oof_dir: Path,
    t_all: float,
) -> int:

    from mouse_behavior.v5_splits_and_aug import (
        assign_v5_isolated_splits,
        deduplicate_unified_records,
        enrich_v5_hard_case_tags,
        fit_train_domain_photometric_stats,
        get_v5_fold_partitions,
        verify_zero_leakage,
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
        f"=== V5 Route 2 Vision-Only (ConvNeXt-TSM ONLY) on {gpu_name} ({vram_gb:.1f}GB, {amp_dtype}) "
        f"ep={epochs} bsz={bsz} steps={steps_per_ep} folds={folds} ===",
        flush=True,
    )

    meta_xz = work_dir / "corpus_v4_meta_compact.pt.xz"
    meta_p = meta_xz if meta_xz.exists() else (work_dir / "corpus_v4_meta.pt.gz")
    opener = lzma.open if str(meta_p).endswith(".xz") else gzip.open
    with opener(meta_p, "rb") as gf:
        raw_records = torch.load(gf, map_location="cpu", weights_only=False)

    # IDENTICAL split pipeline as Route 1 -> exact fold-by-fold alignment for zero-leakage Fusion!
    records, dedup_report = deduplicate_unified_records(
        raw_records, require_features_v4=True, drop_label_conflicts=True, return_report=True
    )
    records = enrich_v5_hard_case_tags(records)
    records = assign_v5_isolated_splits(records, n_folds=3, seed=args.seed, fold_key="v5_fold")
    global_leak_report = verify_zero_leakage(records, fold_key="v5_fold")
    print(
        f"[V5 R2] Unified corpus: {len(raw_records)} raw -> {len(records)} deduplicated & zero-leakage verified",
        flush=True,
    )

    unique_keys = sorted({r["roi_key"] for r in records})
    roi_cache = {k: _read_gray_mp4(roi_dir / f"{k}.mp4") for k in unique_keys}
    print(f"[V5 R2] Preloaded {len(roi_cache)} unique ROIs in {time.perf_counter()-t_all:.1f}s", flush=True)

    conv_meta: list[dict[str, Any]] = []
    oof_conv: list[dict[str, Any]] = []
    tp_conv: dict[str, float] | None = None

    for f in folds:
        parts = get_v5_fold_partitions(records, f, fold_key="v5_fold", use_inner_es_val=True)
        tr = parts["train"]
        es_va = parts["es_val"]
        te = parts["test"]

        verify_zero_leakage(records, fold_key="v5_fold", train_recs=tr, eval_recs=es_va)
        verify_zero_leakage(records, fold_key="v5_fold", train_recs=tr + es_va, eval_recs=te)

        # Photometric stats fitted STRICTLY on tr ONLY
        train_stats = fit_train_domain_photometric_stats(tr, roi_cache, seed=5000 + f)

        _write_status(run_root, {"stage": f"v5_r2_convnext_tsm_fold_{f}", "fold": f, "done": False})
        model, info = _train_convnext_tsm_fold(
            f, tr, es_va, roi_cache, train_stats, device, amp_dtype,
            epochs, bsz, steps_per_ep, args.num_frames, args.out_size, run_root, ema_decay=args.ema_decay,
        )
        conv_meta.append(info)

        if tp_conv is None:
            tp_conv = _benchmark_throughput(model, device, amp_dtype, args.num_frames, args.out_size)

        # Evaluate strictly on sealed outer test fold `te` (100% clean + deterministic H-flip TTA)
        _write_status(run_root, {"stage": f"v5_r2_eval_oof_fold_{f}", "fold": f, "done": False})
        f_oof = _eval_vision_clean(
            model, te, roi_cache, device, amp_dtype,
            num_frames=args.num_frames, out_size=args.out_size, bsz=bsz, use_tta=True,
        )
        torch.save({"fold": f, "convnext_tsm_v5": f_oof}, oof_dir / f"fold_{f}_r2_oof.pt")
        oof_conv.extend(f_oof)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    torch.save(oof_conv, oof_dir / "oof_convnext_tsm_v5.pt")

    _write_status(run_root, {"stage": "v5_r2_nested_calibration_and_eval", "done": False})
    eval_conv, cal_conv = _evaluate_model_subsets(oof_conv)

    calib_out = {
        "schema": "v5_route2_calib_v1",
        "convnext_tsm_v5": cal_conv,
    }
    (run_root / "v5_route2_calib.json").write_text(json.dumps(calib_out, indent=2), encoding="utf-8")

    summary = {
        "schema": "v5_route2_summary_v1",
        "route": "v5_route2_vision_only",
        "arch": "convnext_tsm",
        "swin3d_t_dropped": True,
        "gpu": gpu_name,
        "amp_dtype": str(amp_dtype),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "dedup_report": dedup_report,
        "zero_leakage_report": global_leak_report,
        "convnext_tsm": conv_meta,
        "throughput": {"convnext_tsm": tp_conv},
        "oof_predictions_dir": str(oof_dir),
        "metrics_nested_oof": {
            "convnext_tsm_v5": eval_conv,
        },
    }
    summary_path = run_root / "summary_v5_route2.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copy2(summary_path, work_dir / "summary_v5_route2.json")

    deploy_zip = work_dir / "v5_route2_vision_deploy.zip"
    zip_info = _pack_fp16_deploy_zip(run_root, deploy_zip, folds)
    summary["deploy_zip"] = zip_info
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copy2(summary_path, work_dir / "summary_v5_route2.json")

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
    uni = eval_conv["unified_all"]
    print(
        "V5_ROUTE2_COMPLETE",
        json.dumps(
            {
                "convnext_raw_3t_clip": uni["raw"]["clip_level"]["macro_3target"],
                "convnext_cal_3t_clip": uni["calibrated"]["clip_level"]["macro_3target"] if uni.get("calibrated") else None,
                "throughput": tp_conv,
                "deploy_zip_mb": round(zip_info["bytes"] / 1e6, 2),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
