"""NVIDIA A100 unified production inference CLI for V4 Dual-Route models.

Supports multi-hour continuous videos & short clips:
  - --route route1 : V4 Multimodal (132-dim perspective features + Dual-View DINOv2+LoRA + BiGRUConvV4)
  - --route route2 : V4 Standalone Vision-Only (100% keypoint-free box-guided ROI video tube + ConvNeXt-TSM / Swin3D)
  - --route fusion : Probability-averaged fusion of Route 1 + Route 2 (when both checkpoints supplied)
  - Native A100 BF16 / T4 FP16 autocast + optional torch.compile + chunked overlap blending
  - Gracefully handles box-only frames with empty keypoints ([])
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from mouse_behavior.data import load_clip
from mouse_behavior.features_v3 import (
    compute_clip_scale_and_social_v3,
    compute_wall_context_v3,
    smooth_heading_circular,
)
from mouse_behavior.features_v2 import extract_visual_motion_features
from mouse_behavior.features_v4 import (
    CLASSES_4WAY_V4,
    build_v4_dual_roi_batch_gpu,
    build_v4_video_tube_gpu,
    extract_features_v4,
)
from mouse_behavior.models.v4_multimodal import BiGRUConvV4, DINOv2DualViewEncoder, LocalConformerV4
from mouse_behavior.models.v4_vision_only import build_v4_vision_model


def _decode_gray_window(video_path: Path, start_f: int, end_f: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_f))
    frames = []
    for _ in range(end_f - start_f):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path} [{start_f}, {end_f})")
    while len(frames) < (end_f - start_f):
        frames.append(frames[-1])
    return np.stack(frames, axis=0)


def _crop_gray_seq(gray_frames: np.ndarray, centers_xy: np.ndarray, side_px: int, out_size: int = 192) -> np.ndarray:
    t_len, h, w = gray_frames.shape
    half = side_px // 2
    out = np.zeros((t_len, out_size, out_size), dtype=np.uint8)
    for ti in range(t_len):
        cx, cy = float(centers_xy[ti, 0]), float(centers_xy[ti, 1])
        x1 = int(round(cx)) - half
        y1 = int(round(cy)) - half
        x2, y2 = x1 + side_px, y1 + side_px
        pl, pt = max(0, -x1), max(0, -y1)
        pr, pb = max(0, x2 - w), max(0, y2 - h)
        sx1, sy1 = max(0, x1), max(0, y1)
        sx2, sy2 = min(w, x2), min(h, y2)
        if sx2 <= sx1 or sy2 <= sy1:
            continue
        patch = gray_frames[ti, sy1:sy2, sx1:sx2]
        if pl or pt or pr or pb:
            patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)
        interp = cv2.INTER_AREA if patch.shape[0] > out_size else cv2.INTER_LINEAR
        out[ti] = cv2.resize(patch, (out_size, out_size), interpolation=interp)
    return out


def _decode_hysteresis_events(
    probs_t: np.ndarray,
    valid_t: np.ndarray,
    timestamps: np.ndarray,
    mouse_id: int,
    thresholds: tuple[float, float, float] = (0.5, 0.5, 0.5),
    min_frames: int = 5,
    max_gap: int = 2,
    low_ratio: float = 0.7,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    t_len = probs_t.shape[0]
    for ci, name in enumerate(("grooming", "rear_climb", "static")):
        hi = float(thresholds[ci])
        lo = hi * float(low_ratio)
        active = False
        st = 0
        gap = 0
        runs: list[tuple[int, int]] = []
        for t in range(t_len):
            if not valid_t[t]:
                if active:
                    runs.append((st, t))
                    active = False
                gap = 0
                continue
            pv = float(probs_t[t, ci])
            if not active:
                if pv >= hi:
                    active = True
                    st = t
                    gap = 0
            else:
                if pv >= lo:
                    gap = 0
                else:
                    gap += 1
                    if gap > max_gap:
                        runs.append((st, t - gap + 1))
                        active = False
                        gap = 0
        if active:
            runs.append((st, t_len))
        for rs, re in runs:
            if (re - rs) < min_frames:
                continue
            seg = probs_t[rs:re, ci]
            events.append(
                {
                    "mouse_id": int(mouse_id),
                    "behavior": name,
                    "start_frame": int(rs),
                    "end_frame_exclusive": int(re),
                    "start_time": float(timestamps[rs]),
                    "end_time": float(timestamps[re - 1]),
                    "peak_probability": float(seg.max()),
                    "mean_probability": float(seg.mean()),
                }
            )
    return events


def _prepare_mouse_crop_meta(
    boxes_px: np.ndarray,
    raw_xy_px: np.ndarray,
    pm: np.ndarray,
    obs: np.ndarray,
    box_det: np.ndarray,
    mi: int,
    clip_scale_px: float,
    fov_mult: float = 4.6,
    max_nb: int = 8,
) -> dict[str, np.ndarray]:
    n_mice, t_len = box_det.shape
    side_px = max(48, int(round(fov_mult * max(clip_scale_px, 24.0))) // 2 * 2)
    half_px = 0.5 * float(side_px)
    b_mi = boxes_px[mi]
    bc = 0.5 * (b_mi[:, :2] + b_mi[:, 2:])
    body_ok = pm[mi, :, 3] & pm[mi, :, 6] & obs[mi]
    ac = 0.5 * (raw_xy_px[mi, :, 3, :] + raw_xy_px[mi, :, 6, :])
    raw_c = np.where(body_ok[:, None], ac, bc).astype(np.float32)

    # Interpolate missing frames smoothly; EMA smooth center for rock-steady wall-preserving crop
    det_idx = np.flatnonzero(box_det[mi])
    centers = np.zeros((t_len, 2), dtype=np.float32)
    if det_idx.size > 0:
        for ch in range(2):
            centers[:, ch] = np.interp(np.arange(t_len), det_idx, raw_c[det_idx, ch])
        ema = centers.copy()
        for t in range(1, t_len):
            ema[t] = 0.65 * ema[t - 1] + 0.35 * centers[t]
        centers = ema

    kp_crop = np.clip((raw_xy_px[mi] - centers[:, None, :]) / max(half_px, 1e-4), -1.5, 1.5).astype(np.float32)
    tbox_crop = np.concatenate(
        [
            (b_mi[:, :2] - centers) / max(half_px, 1e-4),
            (b_mi[:, 2:] - centers) / max(half_px, 1e-4),
        ],
        axis=-1,
    ).astype(np.float32)
    tbox_crop[~box_det[mi]] = -2.0

    nbox_crop = np.full((t_len, max_nb, 4), -2.0, dtype=np.float32)
    if n_mice > 1:
        for ti in range(t_len):
            if not box_det[mi, ti]:
                continue
            cand = []
            for oj in range(n_mice):
                if oj == mi or not box_det[oj, ti]:
                    continue
                ob = boxes_px[oj, ti]
                oc = 0.5 * (ob[:2] + ob[2:])
                d2 = float(((oc - centers[ti]) ** 2).sum())
                cand.append((d2, ob))
            cand.sort(key=lambda x: x[0])
            for slot, (_, ob) in enumerate(cand[:max_nb]):
                nbox_crop[ti, slot, :2] = (ob[:2] - centers[ti]) / max(half_px, 1e-4)
                nbox_crop[ti, slot, 2:] = (ob[2:] - centers[ti]) / max(half_px, 1e-4)

    vec = raw_xy_px[mi, :, 3, :] - raw_xy_px[mi, :, 6, :]
    theta = np.arctan2(vec[:, 1], vec[:, 0]).astype(np.float32)
    theta_sm = smooth_heading_circular(theta, body_ok)
    return {
        "side_px": np.array(side_px, dtype=np.int32),
        "centers": centers,
        "kp_in_crop": kp_crop,
        "kp_mask": (pm[mi] & obs[mi, :, None]).astype(bool),
        "target_box_crop": tbox_crop,
        "neighbor_boxes_crop": nbox_crop,
        "theta_rad": theta_sm,
    }


def _load_route1_bundle(r1_root: Path, device: torch.device, use_compile: bool) -> dict[str, Any]:
    import timm  # noqa: PLC0415

    backbone = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=126)
    s1_files = sorted((r1_root / "stage1").glob("stage1_dinov2_v4_fold_*.pt"))
    if not s1_files:
        raise FileNotFoundError(f"No Route 1 Stage-1 checkpoints under {r1_root / 'stage1'}")
    vis_enc = DINOv2DualViewEncoder(dinov2_backbone=backbone, dino_dim=384, out_dim=192, lora_r=8, lora_last_n_blocks=2)
    ck_s1 = torch.load(s1_files[0], map_location="cpu", weights_only=False)
    vis_enc.load_state_dict(ck_s1["trainable_state"], strict=False)
    vis_enc.to(device).eval()

    temporal_models = []
    for ck_p in sorted(r1_root.rglob("best.pt")):
        if "stage1" in ck_p.parts:
            continue
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        arch = ck.get("arch", "bigru_conv_v4")
        if arch == "local_conformer_v4":
            m: torch.nn.Module = LocalConformerV4(input_dim=132, vis_dim=192, num_classes=4)
        else:
            m = BiGRUConvV4(input_dim=132, vis_dim=192, num_classes=4)
        m.load_state_dict(ck["model_state"])
        m.to(device).eval()
        if use_compile and hasattr(torch, "compile"):
            m = torch.compile(m)
        temporal_models.append(m)
    if not temporal_models:
        raise FileNotFoundError(f"No Route 1 temporal best.pt checkpoints under {r1_root}")
    return {"vis_enc": vis_enc, "models": temporal_models}


def _load_route2_bundle(r2_root: Path, device: torch.device, use_compile: bool) -> list[tuple[torch.nn.Module, int]]:
    models: list[tuple[torch.nn.Module, int]] = []
    for ck_p in sorted(r2_root.rglob("best.pt")):
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        arch = ck.get("arch", "convnext_tsm")
        nf = int(ck.get("num_frames", 32))
        m = build_v4_vision_model(arch, num_classes=4, num_frames=nf, pretrained=False)
        m.load_state_dict(ck["model_state"])
        m.to(device).eval()
        if use_compile and hasattr(torch, "compile"):
            m = torch.compile(m)
        models.append((m, nf))
    if not models:
        raise FileNotFoundError(f"No Route 2 best.pt checkpoints under {r2_root}")
    return models


def predict_v4(
    sample_dir: str | Path,
    *,
    route: str = "route1",
    r1_root: str | Path | None = None,
    r2_root: str | Path | None = None,
    device_arg: str = "auto",
    chunk_frames: int = 1800,
    overlap_frames: int = 180,
    thresholds: tuple[float, float, float] = (0.5, 0.5, 0.5),
    use_tta: bool = True,
    use_compile: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    sample_dir = Path(sample_dir)
    clip = load_clip(sample_dir, confidence_threshold=0.2, arena_box=None, feature_scale=0.05, max_mice=64, feature_version="v1")
    box_det = clip.box_detected if clip.box_detected is not None else clip.observation_mask
    c_meta = clip.metadata["clip"]
    width, height = float(c_meta["width"]), float(c_meta["height"])
    coord_scale = max(width, height)
    boxes_norm = (clip.boxes / coord_scale).astype(np.float32)

    clip_scale, social, directed = compute_clip_scale_and_social_v3(
        clip.xy, clip.point_mask, clip.observation_mask, boxes_norm, clip.timestamps
    )
    clip_scale_px = max(float(clip_scale) * coord_scale, 24.0)

    r1_bundle = _load_route1_bundle(Path(r1_root), device, use_compile) if route in ("route1", "fusion") else None
    r2_models = _load_route2_bundle(Path(r2_root), device, use_compile) if route in ("route2", "fusion") else None

    feats_v4 = None
    if r1_bundle is not None:
        wall = compute_wall_context_v3(
            clip.xy, clip.point_mask, clip.observation_mask, boxes_norm, clip_scale,
            frame_bounds_norm=(width / coord_scale, height / coord_scale),
        )
        vis_raw = extract_visual_motion_features(
            sample_dir / "clip.mp4", clip.raw_xy, clip.point_mask, clip.observation_mask, clip.boxes, clip.n_frames
        )
        feats_v4 = extract_features_v4(
            clip.xy, clip.confidence, clip.point_mask, clip.observation_mask, boxes_norm, clip.timestamps,
            box_detected=box_det, clip_scale=clip_scale, social_context=social, directed_raw=directed,
            wall_context=wall, visual_raw=vis_raw, frame_bounds_norm=(width / coord_scale, height / coord_scale),
        )

    n_mice, t_total = box_det.shape
    prob_sum = np.zeros((n_mice, t_total, 4), dtype=np.float32)
    prob_wt = np.zeros((n_mice, t_total), dtype=np.float32)

    # Chunked sliding-window inference across multi-hour videos
    step = max(1, int(chunk_frames) - int(overlap_frames))
    starts = list(range(0, max(1, t_total - int(chunk_frames) + 1), step))
    if not starts or starts[-1] + int(chunk_frames) < t_total:
        starts.append(max(0, t_total - int(chunk_frames)))

    with torch.no_grad():
        for st_f in starts:
            en_f = min(t_total, st_f + int(chunk_frames))
            clen = en_f - st_f
            win_w = np.ones((clen,), dtype=np.float32)
            if len(starts) > 1:
                ov = min(int(overlap_frames), clen // 2)
                if ov > 0:
                    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, ov, dtype=np.float32))
                    if st_f > 0:
                        win_w[:ov] *= ramp
                    if en_f < t_total:
                        win_w[-ov:] *= ramp[::-1]

            gray_win = _decode_gray_window(sample_dir / "clip.mp4", st_f, en_f)
            for mi in range(n_mice):
                det_mi = box_det[mi, st_f:en_f]
                if not det_mi.any():
                    continue
                meta_mi = _prepare_mouse_crop_meta(
                    clip.boxes[:, st_f:en_f], clip.raw_xy[:, st_f:en_f],
                    clip.point_mask[:, st_f:en_f], clip.observation_mask[:, st_f:en_f],
                    box_det[:, st_f:en_f], mi, clip_scale_px,
                )
                roi_u8 = _crop_gray_seq(gray_win, meta_mi["centers"], int(meta_mi["side_px"]), out_size=192)
                gray_t = torch.from_numpy(roi_u8).to(device=device, dtype=torch.float32) / 255.0
                tbox_t = torch.from_numpy(meta_mi["target_box_crop"]).to(device)
                nbox_t = torch.from_numpy(meta_mi["neighbor_boxes_crop"]).to(device)
                det_t = torch.from_numpy(det_mi).to(device)

                route_probs = []
                if r1_bundle is not None and feats_v4 is not None:
                    kp_t = torch.from_numpy(meta_mi["kp_in_crop"]).to(device)
                    km_t = torch.from_numpy(meta_mi["kp_mask"]).to(device)
                    th_t = torch.from_numpy(meta_mi["theta_rad"]).to(device)
                    # Sample sparse anchors every 2 frames
                    anc = torch.arange(0, clen, 2, device=device, dtype=torch.long)
                    if anc[-1] != clen - 1:
                        anc = torch.cat([anc, torch.tensor([clen - 1], device=device)])
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        fr, wr = build_v4_dual_roi_batch_gpu(
                            gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, anc, out_size=126
                        )
                        ve_anc = r1_bundle["vis_enc"](fr, wr).float()  # [K, 192]
                    ve_full = F.interpolate(
                        ve_anc.transpose(0, 1).unsqueeze(0), size=clen, mode="linear", align_corners=False
                    ).squeeze(0).transpose(0, 1).unsqueeze(0)  # [1, clen, 192]
                    pf_t = torch.from_numpy(feats_v4[mi, st_f:en_f]).unsqueeze(0).to(device)
                    m_t = det_t.unsqueeze(0)
                    p_acc = torch.zeros((clen, 4), device=device, dtype=torch.float32)
                    for tm in r1_bundle["models"]:
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                            lg = tm(pf_t, ve_full, m_t)["logits"][0]
                        p_acc += F.softmax(lg.float(), dim=-1)
                    route_probs.append((p_acc / len(r1_bundle["models"])).cpu().numpy())

                if r2_models is not None:
                    p_acc2 = np.zeros((clen, 4), dtype=np.float32)
                    for m2, nf2 in r2_models:
                        stride = 2
                        span = (nf2 - 1) * stride + 1
                        w_step = max(stride, span // 2)
                        w_starts = list(range(0, max(1, clen - span + 1), w_step))
                        if not w_starts or w_starts[-1] + span < clen:
                            w_starts.append(max(0, clen - span))
                        p_m2 = np.zeros((clen, 4), dtype=np.float32)
                        c_m2 = np.zeros((clen,), dtype=np.float32)
                        for ws in w_starts:
                            tube, s_idx = build_v4_video_tube_gpu(
                                gray_t, tbox_t, nbox_t, det_t,
                                num_frames=nf2, stride=stride, out_size=160, start_frame=ws,
                            )
                            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                                p_t = F.softmax(m2(tube.unsqueeze(0))["logits"][0].float(), dim=-1)
                                if use_tta:
                                    tube_f = torch.flip(tube, dims=(-1,))
                                    p_t = 0.5 * (p_t + F.softmax(m2(tube_f.unsqueeze(0))["logits"][0].float(), dim=-1))
                            p_np = p_t.cpu().numpy()
                            si_np = s_idx.cpu().numpy()
                            for k_i, ti_loc in enumerate(si_np):
                                p_m2[ti_loc] += p_np[k_i]
                                c_m2[ti_loc] += 1.0
                        # Linearly fill stride gaps
                        obs_loc = np.flatnonzero(c_m2 > 0)
                        if obs_loc.size > 0:
                            p_m2[obs_loc] /= c_m2[obs_loc, None]
                            for ch in range(4):
                                p_m2[:, ch] = np.interp(np.arange(clen), obs_loc, p_m2[obs_loc, ch])
                        p_acc2 += p_m2
                    route_probs.append(p_acc2 / len(r2_models))

                p_chunk = np.mean(np.stack(route_probs, axis=0), axis=0)
                w_eff = win_w * det_mi.astype(np.float32)
                prob_sum[mi, st_f:en_f] += p_chunk * w_eff[:, None]
                prob_wt[mi, st_f:en_f] += w_eff

    probs = np.zeros_like(prob_sum)
    valid = prob_wt > 1e-6
    probs[valid] = prob_sum[valid] / prob_wt[valid, None]

    frame_preds = []
    events = []
    for mi, mid in enumerate(clip.ids):
        events.extend(
            _decode_hysteresis_events(probs[mi], box_det[mi], clip.timestamps, mid, thresholds=thresholds)
        )
        for ti in range(t_total):
            det_ok = bool(box_det[mi, ti])
            frame_preds.append(
                {
                    "mouse_id": int(mid),
                    "frame": int(ti),
                    "time": float(clip.timestamps[ti]),
                    "observed": det_ok,
                    "probabilities": {
                        name: (round(float(probs[mi, ti, ci]), 6) if det_ok else None)
                        for ci, name in enumerate(CLASSES_4WAY_V4)
                    },
                }
            )

    return {
        "schema": "mouse_behavior_v4_prediction_v1",
        "route": route,
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "chunks_processed": len(starts),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "classes": list(CLASSES_4WAY_V4),
        "events": events,
        "frame_predictions": frame_preds,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NVIDIA A100 V4 Dual-Route mouse behavior inference")
    parser.add_argument("--route", default="route1", choices=("route1", "route2", "fusion"))
    parser.add_argument("--sample", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--r1-root", default="runs/v4_route1_multimodal")
    parser.add_argument("--r2-root", default="runs/v4_route2_vision")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--chunk-frames", type=int, default=1800)
    parser.add_argument("--overlap-frames", type=int, default=180)
    parser.add_argument("--thresholds", default="0.5,0.5,0.5")
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args(argv)

    thrs = tuple(float(x.strip()) for x in args.thresholds.split(",") if x.strip())
    if len(thrs) == 1:
        thrs = (thrs[0], thrs[0], thrs[0])
    res = predict_v4(
        args.sample,
        route=args.route,
        r1_root=args.r1_root,
        r2_root=args.r2_root,
        device_arg=args.device,
        chunk_frames=args.chunk_frames,
        overlap_frames=args.overlap_frames,
        thresholds=(thrs[0], thrs[1], thrs[2]),
        use_tta=not args.no_tta,
        use_compile=args.compile,
    )
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote V4 A100 ({args.route}) prediction ({len(res['events'])} events, {res['elapsed_seconds']}s) -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
