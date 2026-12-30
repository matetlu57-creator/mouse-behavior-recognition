"""Colab Route 2: Standalone Vision-Only Box-Guided Video Models (100% keypoint-free).

Trains on F:\\二次启发式数据集 (8 sessions, 3,753 clean 4-class clips, 3 balanced session-disjoint folds)
using continuous wall-preserving 4-channel ROI video tubes (T=32, stride=2 -> 2.13s, 160x160:
[gray, micro_bg_diff, target_box_mask, neighbor_boxes_mask]) with 360-deg rotation + H/V flip +
bright/dark gamma/blur/noise domain randomization + 2.5x hard-case weighting + SupCon.

Zero keypoints and zero nose-to-tail heuristics anywhere.
Evaluates strictly zero-leakage on Val-Total-OOD (1,469 unseen clips from F:\\总数据集) AND
strict Out-Of-Fold on Val-OOD-Clean (3,066 20261203 Hikrobot clips).
"""
from __future__ import annotations

import gzip
import json
import lzma
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = Path("/content/work_v4")
REPO = WORK / "repo"
ROI_DIR = WORK / "roi_v4"
RUN_ROOT = WORK / "runs" / "v4_route2_vision"
STATUS_PATH = RUN_ROOT / "progress.json"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mouse_behavior.eval_v4 import evaluate_v4_predictions
from mouse_behavior.features_v4 import build_v4_video_tube_gpu
from mouse_behavior.models.v4_multimodal import v4_joint_loss
from mouse_behavior.models.v4_vision_only import build_v4_vision_model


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


def _write_status(data: dict[str, Any]) -> None:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _sample_weights(recs: list[dict[str, Any]]) -> np.ndarray:
    cnt = [max(1, sum(1 for r in recs if r["static_known"] and r["label_4way"] == c)) for c in range(4)]
    inv = [1.0 / (c ** 0.55) for c in cnt]
    ws = []
    for r in recs:
        w = inv[r["label_4way"]] if r["static_known"] else inv[3] * 0.5
        if r["tags"].get("is_hard_case"):
            w *= 1.8
        ws.append(float(w))
    arr = np.array(ws, dtype=np.float64)
    return arr / arr.sum()


def _make_batch_tubes(
    recs: list[dict[str, Any]],
    roi_cache: dict[str, np.ndarray],
    device: torch.device,
    rng: np.random.Generator | None,
    *,
    num_frames: int = 32,
    stride: int = 2,
    out_size: int = 160,
    is_train: bool = True,
):
    tubes, masks, ys, sws, sks = [], [], [], [], []
    span = (num_frames - 1) * stride + 1
    for r in recs:
        gray_u8 = roi_cache[r["roi_key"]]
        roi_st = int(r.get("roi_stride", 1))
        t_len = int(r["n_frames"])
        t_roi = min(len(gray_u8), (t_len + roi_st - 1) // roi_st)
        tube_stride = 1 if roi_st >= 2 else stride
        eff_span = (num_frames - 1) * tube_stride + 1
        gray_t = torch.from_numpy(gray_u8[:t_roi]).to(device=device, dtype=torch.float32) / 255.0
        pre = bool(r.get("roi_meta_prestrided", False))
        tbox_t = (r["target_box_crop"][:t_roi] if pre else r["target_box_crop"][:t_len:roi_st][:t_roi]).to(device=device, dtype=torch.float32)
        nbox_t = (r["neighbor_boxes_crop"][:t_roi] if pre else r["neighbor_boxes_crop"][:t_len:roi_st][:t_roi]).to(device=device, dtype=torch.float32)
        det_t = r["box_detected"][:t_len:roi_st][:t_roi].to(device=device, dtype=torch.bool)

        if is_train and rng is not None:
            st = int(rng.integers(0, max(1, t_roi - eff_span + 1))) if t_roi > eff_span else 0
            rot = float(rng.uniform(0.0, 360.0))
            fh = bool(rng.random() < 0.5)
            fv = bool(rng.random() < 0.5)
            gam = float(rng.uniform(0.55, 1.75)) if rng.random() < 0.7 else 1.0
            bsh = float(rng.uniform(-0.14, 0.14)) if rng.random() < 0.7 else 0.0
            csc = float(rng.uniform(0.75, 1.30)) if rng.random() < 0.6 else 1.0
            blr = float(rng.uniform(0.55, 0.90)) if rng.random() < 0.3 else None
            ns = float(rng.uniform(0.0, 0.03)) if rng.random() < 0.4 else 0.0
        else:
            st, rot, fh, fv, gam, bsh, csc, blr, ns = None, 0.0, False, False, 1.0, 0.0, 1.0, None, 0.0

        tube, s_idx = build_v4_video_tube_gpu(
            gray_t, tbox_t, nbox_t, det_t,
            num_frames=num_frames, stride=tube_stride, out_size=out_size,
            start_frame=st, rotate_deg=rot, flip_h=fh, flip_v=fv,
            gamma_val=gam, brightness_shift=bsh, contrast_scale=csc,
            blur_downscale=blr, noise_std=ns,
        )
        m = det_t[s_idx]
        if not bool(m.any().item()):
            m = torch.ones_like(m)
        tubes.append(tube)
        masks.append(m)
        ys.append(int(r["label_4way"]))
        sws.append(2.5 if r["tags"].get("is_hard_case") else 1.0)
        sks.append(bool(r["static_known"]))
    return (
        torch.stack(tubes, dim=0),
        torch.stack(masks, dim=0),
        torch.tensor(ys, device=device, dtype=torch.long),
        torch.tensor(sws, device=device, dtype=torch.float32),
        torch.tensor(sks, device=device, dtype=torch.bool),
    )


def _eval_vision_models(
    models: list[nn.Module],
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
    out = []
    with torch.no_grad():
        for st in range(0, len(active), bsz):
            b_recs = active[st : st + bsz]
            tubes, masks, _, _, _ = _make_batch_tubes(
                b_recs, roi_cache, device, None,
                num_frames=num_frames, stride=stride, out_size=out_size, is_train=False,
            )
            p_acc = torch.zeros((len(b_recs), num_frames, 4), device=device, dtype=torch.float32)
            for mod in models:
                mod.eval()
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    p = F.softmax(mod(tubes)["logits"].float(), dim=-1)
                    if use_tta:
                        p = 0.5 * (p + F.softmax(mod(torch.flip(tubes, dims=(-1,)))["logits"].float(), dim=-1))
                p_acc += p
            p_np = (p_acc / len(models)).cpu().numpy()
            m_np = masks.cpu().numpy()
            for i, r in enumerate(b_recs):
                pf = p_np[i][m_np[i]] if m_np[i].any() else p_np[i][:1]
                out.append(
                    {
                        "sample_uid": r["sample_uid"],
                        "label_4way": int(r["label_4way"]),
                        "lighting": r["lighting"],
                        "tags": r["tags"],
                        "probs_frame": pf,
                    }
                )
    return out


def _train_one_fold(
    arch: str,
    fold: int,
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    roi_cache: dict[str, np.ndarray],
    device: torch.device,
    amp_dtype: torch.dtype,
    epochs: int,
    bsz: int,
    steps_per_ep: int,
    num_frames: int,
    out_size: int,
) -> tuple[nn.Module, dict[str, Any]]:
    f_dir = RUN_ROOT / arch / f"fold_{fold}"
    f_dir.mkdir(parents=True, exist_ok=True)
    ck_p = f_dir / "best.pt"
    if ck_p.exists():
        m = build_v4_vision_model(arch, num_classes=4, num_frames=num_frames, pretrained=False).to(device)
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model_state"])
        m.eval()
        print(f"[R2 {arch} f{fold}] cached, skipping", flush=True)
        return m, {"skipped": True, "best_val_3t_f1": ck.get("best_val_3t_f1")}

    _set_seed(5000 + fold * 29 + (0 if "convnext" in arch else 101))
    model = build_v4_vision_model(arch, num_classes=4, num_frames=num_frames, pretrained=True, dropout=0.25).to(device)
    # Differential LR: slightly lower for pretrained backbone, higher for GRU/classification head
    head_params = [p for n, p in model.named_parameters() if any(k in n for k in ("proj.", "temporal.", "cls_head.", "supcon_head.", "out_norm.", "norm."))]
    head_ids = {id(p) for p in head_params}
    bb_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": 1.2e-4}, {"params": head_params, "lr": 6e-4}],
        weight_decay=1e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

    cnt = [max(1, sum(1 for r in train_recs if r["static_known"] and r["label_4way"] == c)) for c in range(4)]
    cw = torch.tensor([(sum(cnt) / (4.0 * c)) ** 0.45 for c in cnt], device=device, dtype=torch.float32)
    probs = _sample_weights(train_recs)
    rng = np.random.default_rng(6000 + fold * 37)

    best_f1 = -1.0
    best_ep = 0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.choice(len(train_recs), size=steps_per_ep * bsz, replace=True, p=probs)
        loss_sum = 0.0
        for si in range(steps_per_ep):
            b_recs = [train_recs[int(i)] for i in order[si * bsz : (si + 1) * bsz]]
            tubes, masks, y, sw, sk = _make_batch_tubes(
                b_recs, roi_cache, device, rng,
                num_frames=num_frames, stride=2, out_size=out_size, is_train=True,
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(tubes)
                loss = v4_joint_loss(
                    out["logits"], out["embed"], y, masks, sw,
                    class_weights=cw, static_known=sk, supcon_weight=0.10, tmse_weight=0.05,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.detach().item())
        sched.step()

        if ep % 2 == 0 or ep == epochs:
            ev = evaluate_v4_predictions(
                _eval_vision_models([model], val_recs, roi_cache, device, amp_dtype, num_frames=num_frames, out_size=out_size, bsz=bsz, use_tta=False)
            )
            mf1 = float(ev["clip_level"]["macro_3target"]["f1"] or 0.0)
            print(f"[R2 {arch} f{fold}] ep {ep}/{epochs} loss={loss_sum/steps_per_ep:.4f} val_3t_F1={mf1:.4f} t={time.perf_counter()-t0:.1f}s", flush=True)
            if mf1 >= best_f1:
                best_f1 = mf1
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"[R2 {arch} f{fold}] ep {ep}/{epochs} loss={loss_sum/steps_per_ep:.4f} t={time.perf_counter()-t0:.1f}s", flush=True)

    torch.save({"arch": arch, "fold": fold, "num_frames": num_frames, "out_size": out_size, "model_state": best_state, "best_val_3t_f1": best_f1, "best_epoch": best_ep}, ck_p)
    model.load_state_dict(best_state)
    model.eval()
    return model, {"arch": arch, "fold": fold, "best_epoch": best_ep, "best_val_3t_f1": round(best_f1, 4), "wall_s": round(time.perf_counter() - t0, 1)}


def _benchmark_throughput(model: nn.Module, device: torch.device, amp_dtype: torch.dtype, num_frames: int, out_size: int) -> dict[str, float]:
    with torch.no_grad():
        x = torch.randn((4, 4, num_frames, out_size, out_size), device=device)
        for _ in range(3):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _ = model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _ = model(x)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    # Each tube spans num_frames * stride(2) raw frames = 64 frames (~2.133s at 30 FPS)
    raw_frames = iters * 4 * num_frames * 2
    ms_per_100f = (dt * 1000.0) * (100.0 / raw_frames)
    realtime_x = (raw_frames / 30.0) / max(dt, 1e-6)
    return {"ms_per_100_raw_frames": round(ms_per_100f, 3), "realtime_x_at_30fps": round(realtime_x, 1)}


def main() -> None:
    t_all = time.perf_counter()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    # Auto-tune batch/epochs for GPU tier
    is_big_gpu = vram_gb >= 22.0
    num_frames = int(os.environ.get("R2_NUM_FRAMES", "32"))
    out_size = int(os.environ.get("R2_OUT_SIZE", "160"))
    epochs = int(os.environ.get("R2_EPOCHS", "12" if is_big_gpu else "10"))
    bsz = int(os.environ.get("R2_BATCH_SIZE", "8" if is_big_gpu else "4"))
    steps_per_ep = int(os.environ.get("R2_STEPS_PER_EP", "110" if is_big_gpu else "90"))
    swin_folds = [0, 1, 2] if is_big_gpu else [0]

    print(f"=== V4 Route 2 Vision-Only on {gpu_name} ({vram_gb:.1f}GB, {amp_dtype}) ep={epochs} bsz={bsz} steps={steps_per_ep} swin_folds={swin_folds} ===", flush=True)

    meta_xz = WORK / "corpus_v4_meta_compact.pt.xz"
    meta_p = meta_xz if meta_xz.exists() else (WORK / "corpus_v4_meta.pt.gz")
    opener = lzma.open if str(meta_p).endswith(".xz") else gzip.open
    with opener(meta_p, "rb") as gf:
        records = torch.load(gf, map_location="cpu", weights_only=False)

    r2_all = [r for r in records if r["in_r2_train"]]
    val_total_ood = [r for r in records if r["in_r2_val_ood"] and r["static_known"]]
    val_ood_clean = [r for r in records if r["in_r1_val_ood"] and r["static_known"]]

    unique_keys = sorted({r["roi_key"] for r in (r2_all + val_total_ood)})
    roi_cache = {k: _read_gray_mp4(ROI_DIR / f"{k}.mp4") for k in unique_keys}
    print(f"Preloaded {len(roi_cache)} ROIs into RAM in {time.perf_counter()-t_all:.1f}s", flush=True)

    conv_models, conv_meta = [], []
    for f in range(3):
        tr = [r for r in r2_all if r["r2_fold"] != f]
        va = [r for r in r2_all if r["r2_fold"] == f]
        _write_status({"stage": f"r2_convnext_tsm_fold_{f}", "done": False})
        m, info = _train_one_fold("convnext_tsm", f, tr, va, roi_cache, device, amp_dtype, epochs, bsz, steps_per_ep, num_frames, out_size)
        conv_models.append(m)
        conv_meta.append(info)

    swin_models, swin_meta = [], []
    for f in swin_folds:
        tr = [r for r in r2_all if r["r2_fold"] != f]
        va = [r for r in r2_all if r["r2_fold"] == f]
        _write_status({"stage": f"r2_swin3d_t_fold_{f}", "done": False})
        m, info = _train_one_fold("swin3d_t", f, tr, va, roi_cache, device, amp_dtype, epochs, max(2, bsz // 2), steps_per_ep, num_frames, out_size)
        swin_models.append(m)
        swin_meta.append(info)

    # Zero-leakage evaluation on Val-Total-OOD (1,469 unseen clips from F:\总数据集)
    ev_tot_conv = evaluate_v4_predictions(_eval_vision_models(conv_models, val_total_ood, roi_cache, device, amp_dtype, num_frames=num_frames, out_size=out_size, bsz=bsz))
    ev_tot_swin = evaluate_v4_predictions(_eval_vision_models(swin_models, val_total_ood, roi_cache, device, amp_dtype, num_frames=num_frames, out_size=out_size, bsz=max(2, bsz // 2))) if swin_models else None
    ev_tot_ens = evaluate_v4_predictions(_eval_vision_models(conv_models + swin_models, val_total_ood, roi_cache, device, amp_dtype, num_frames=num_frames, out_size=out_size, bsz=max(2, bsz // 2))) if len(swin_models) == 3 else None

    # Strict session-disjoint OOF on Val-OOD-Clean (3,066 unseen 20261203 Hikrobot clips)
    oof_conv_recs = []
    for f in range(3):
        sub = [r for r in val_ood_clean if r["r2_fold"] == f]
        if sub:
            oof_conv_recs.extend(_eval_vision_models([conv_models[f]], sub, roi_cache, device, amp_dtype, num_frames=num_frames, out_size=out_size, bsz=bsz))
    ev_clean_oof_conv = evaluate_v4_predictions(oof_conv_recs)

    tp_conv = _benchmark_throughput(conv_models[0], device, amp_dtype, num_frames, out_size)
    tp_swin = _benchmark_throughput(swin_models[0], device, amp_dtype, num_frames, out_size) if swin_models else None

    # Smoke-validate unified A100 CLI script for route1, route2, and fusion on both sample dirs!
    cli_checks = {}
    try:
        from scripts.predict_v4_a100 import main as v4_cli_main

        r1_root = WORK / "runs" / "v4_route1_multimodal"
        for s_name, s_dir in [("input_sample", REPO / "examples" / "input_sample"), ("heur2_empty_kp", REPO / "examples" / "heur2_empty_kp_sample")]:
            if not s_dir.is_dir():
                continue
            for rt in ("route2", "route1", "fusion"):
                if rt in ("route1", "fusion") and not (r1_root / "stage1").is_dir():
                    continue
                out_p = WORK / f"cli_smoke_{rt}_{s_name}.json"
                args_cli = ["--route", rt, "--sample", str(s_dir), "--output", str(out_p), "--r1-root", str(r1_root), "--r2-root", str(RUN_ROOT / "convnext_tsm"), "--device", "cuda", "--chunk-frames", "24", "--overlap-frames", "6"]
                rc = v4_cli_main(args_cli)
                data = json.loads(out_p.read_text("utf-8"))
                cli_checks[f"{rt}__{s_name}"] = {"rc": rc, "chunks": data["chunks_processed"], "events": len(data["events"]), "elapsed_s": data["elapsed_seconds"], "frames": len(data["frame_predictions"])}
    except Exception as exc:
        cli_checks["error"] = f"{type(exc).__name__}: {exc}"

    summary = {
        "route": "route2_vision_only",
        "gpu": gpu_name,
        "amp_dtype": str(amp_dtype),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "convnext_tsm": conv_meta,
        "swin3d_t": swin_meta,
        "throughput": {"convnext_tsm": tp_conv, "swin3d_t": tp_swin},
        "val_total_ood": {
            "convnext_tsm_3fold": ev_tot_conv,
            "swin3d_t": ev_tot_swin,
            "ens_conv_swin": ev_tot_ens,
        },
        "val_ood_clean_strict_oof": {
            "convnext_tsm_oof": ev_clean_oof_conv,
        },
        "cli_smoke_validation": cli_checks,
    }
    (RUN_ROOT / "summary_v4_route2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_status({"stage": "complete", "done": True, "error": None, "summary_path": str(RUN_ROOT / "summary_v4_route2.json")})
    print("ROUTE2_COMPLETE", json.dumps(summary["val_total_ood"]["convnext_tsm_3fold"]["clip_level"]["macro_3target"]), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        _write_status({"stage": "error", "done": True, "error": f"{type(exc).__name__}: {exc}"})
        raise
