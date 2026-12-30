"""NVIDIA A100 production inference CLI for multi-hour continuous videos and short clips.

Supports:
  - Multi-hour continuous videos via chunked streaming (--chunk-frames / --overlap-frames cosine blend)
  - torchcodec NVDEC hardware decoding with clean OpenCV fallback
  - Batched GPU F.grid_sample ROI affine alignment + BF16/FP16 autocast + optional torch.compile
  - Shared BF16 visual backbone + single or 3-arch temporal ensemble + 2x Horizontal Mirror TTA
  - Strict null output for unobserved / occluded mouse frames
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from mouse_behavior.data import INDIVIDUAL_CLASSES, collate_clips, load_clip
from mouse_behavior.engine import make_model, move_batch
from mouse_behavior.features_v2 import smooth_probabilities
from mouse_behavior.features_v3 import (
    FEATURE_DIM_V3,
    augment_features_v3_fast,
    build_anchor_roi_batch_gpu,
    compute_clip_scale_and_social_v3,
    compute_wall_context_v3,
    extract_features_v3,
    smooth_heading_circular,
)
from mouse_behavior.features_v2 import decode_hysteresis_events, extract_visual_motion_features
from mouse_behavior.models.v3 import ConvNeXtLoRAEncoder, DINOv2MaskDiffEncoder


def _decode_video_frames_gray(video_path: Path, start_f: int, end_f: int) -> np.ndarray:
    """Decode ``[start_f, end_f)`` grayscale frames via torchcodec NVDEC or OpenCV fallback."""
    t_need = max(0, end_f - start_f)
    if t_need == 0:
        return np.zeros((0, 1, 1), dtype=np.uint8)
    try:
        from torchcodec.decoders import VideoDecoder  # type: ignore

        dec = VideoDecoder(str(video_path))
        batch = dec.get_frames_in_range(start_f, end_f).data  # [T, C, H, W] uint8
        if batch.shape[1] == 3:
            rgb = batch.float()
            gray = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).clamp(0, 255).to(torch.uint8)
        else:
            gray = batch[:, 0]
        return gray.cpu().numpy()
    except Exception:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if start_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_f))
        frames = []
        try:
            for _ in range(t_need):
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr)
        finally:
            cap.release()
        if not frames:
            return np.zeros((0, 64, 64), dtype=np.uint8)
        return np.stack(frames, axis=0)


def _crop_gray_chunk_np(gray_seq: np.ndarray, centers_px: np.ndarray, obs: np.ndarray, crop_side_px: int, out_size: int = 160) -> np.ndarray:
    import cv2

    t_len, h, w = gray_seq.shape
    half = crop_side_px // 2
    out = np.zeros((t_len, out_size, out_size), dtype=np.uint8)
    for ti in range(t_len):
        if not obs[ti]:
            continue
        cx, cy = float(centers_px[ti, 0]), float(centers_px[ti, 1])
        x1, y1 = int(round(cx)) - half, int(round(cy)) - half
        x2, y2 = x1 + crop_side_px, y1 + crop_side_px
        pl, pt, pr, pb = max(0, -x1), max(0, -y1), max(0, x2 - w), max(0, y2 - h)
        sx1, sy1, sx2, sy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if sx2 <= sx1 or sy2 <= sy1:
            continue
        patch = gray_seq[ti, sy1:sy2, sx1:sx2]
        if pl > 0 or pt > 0 or pr > 0 or pb > 0:
            patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, borderType=cv2.BORDER_CONSTANT, value=0)
        interp = cv2.INTER_AREA if patch.shape[0] > out_size else cv2.INTER_LINEAR
        out[ti] = cv2.resize(patch, (out_size, out_size), interpolation=interp)
    return out


def _load_stage1_encoder(stage1_ckpt: Path, device: torch.device, backbone_cache=None):
    st = torch.load(stage1_ckpt, map_location=device, weights_only=False)
    cand = str(st.get("candidate", "dinov2"))
    if cand == "dinov2":
        if backbone_cache is None:
            try:
                bb = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", trust_repo=True).to(device).eval()
            except Exception:
                import timm

                bb = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=140).to(device).eval()
        else:
            bb = backbone_cache
        enc = DINOv2MaskDiffEncoder(dinov2_backbone=bb, dino_dim=384, diff_out_dim=64, out_dim=128, dropout=0.0)
        img_sz = 140
    else:
        enc = ConvNeXtLoRAEncoder(out_dim=128, lora_r=8, pretrained=False, dropout=0.0)
        img_sz = 128
    # Strip "encoder." prefix from Stage1VisualHead state dict
    enc_sd = {k[len("encoder.") :]: v for k, v in st["model"].items() if k.startswith("encoder.")}
    enc.load_state_dict(enc_sd, strict=False)
    mix_sd = {k: v for k, v in st["model"].items() if k.startswith(("temporal_mix.", "norm."))}
    from scripts.colab_visual_pk_v3 import _Stage1VisualHead

    head = _Stage1VisualHead(enc, cand=cand, out_dim=128).to(device).eval()
    head.load_state_dict({**{f"encoder.{k}": v for k, v in enc_sd.items()}, **mix_sd}, strict=False)
    return head, cand, img_sz


def predict_v3_clip_or_stream(
    sample_dir: str | Path,
    runs_root: str | Path,
    *,
    models: tuple[str, ...] = ("local_conformer_v3", "mstcn2_v3", "bigru_conv_v3"),
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    stage1_dir: str | Path | None = None,
    vis_candidate: str = "dinov2",
    device_arg: str = "auto",
    arena_box: list[float] | None = None,
    chunk_frames: int = 1800,
    overlap_frames: int = 180,
    smooth_windows: tuple[int, int] = (11, 7),
    thresholds: tuple[float, float] = (0.5, 0.5),
    use_mirror_tta: bool = True,
    use_compile: bool = False,
) -> dict:
    t_wall0 = time.perf_counter()
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    runs_root = Path(runs_root)
    sample_dir = Path(sample_dir)
    clip = load_clip(sample_dir, confidence_threshold=0.2, arena_box=arena_box, feature_scale=0.05, max_mice=64, feature_version="v1")

    c_meta = clip.metadata["clip"]
    width, height = float(c_meta["width"]), float(c_meta["height"])
    fps = float(c_meta.get("fps", 30.0))
    coord_scale = max(width, height)
    boxes_norm = (clip.boxes / coord_scale).astype(np.float32)

    clip_scale, social_all, dir_raw = compute_clip_scale_and_social_v3(
        clip.xy, clip.point_mask, clip.observation_mask, boxes_norm, clip.timestamps
    )
    wall_all = compute_wall_context_v3(
        clip.xy, clip.point_mask, clip.observation_mask, boxes_norm, clip_scale, frame_bounds_norm=(width / coord_scale, height / coord_scale)
    )
    vis_raw = extract_visual_motion_features(
        sample_dir / "clip.mp4", clip.raw_xy, clip.point_mask, clip.observation_mask, clip.boxes, clip.n_frames
    )
    pose_feats = extract_features_v3(
        clip.xy,
        clip.confidence,
        clip.point_mask,
        clip.observation_mask,
        boxes_norm,
        clip.timestamps,
        clip_scale=clip_scale,
        social_context=social_all,
        directed_raw=dir_raw,
        wall_context=wall_all,
        visual_raw=vis_raw,
        frame_bounds_norm=(width / coord_scale, height / coord_scale),
    )

    n_mice, t_total = clip.observation_mask.shape
    clip_scale_px = max(float(clip_scale) * coord_scale, 24.0)
    crop_side_px = max(32, int(round(4.6 * clip_scale_px)) // 2 * 2)
    half_px = 0.5 * float(crop_side_px)
    body_ok = clip.point_mask[..., 3] & clip.point_mask[..., 6] & clip.observation_mask
    box_c_px = 0.5 * (clip.boxes[..., :2] + clip.boxes[..., 2:])
    anc_c_px = 0.5 * (clip.raw_xy[..., 3, :] + clip.raw_xy[..., 6, :])
    center_px = np.where(body_ok[..., None], anc_c_px, box_c_px).astype(np.float32)
    crop_kp = np.where(clip.point_mask[..., None], np.clip((clip.raw_xy - center_px[..., None, :]) / half_px, -1.5, 1.5), 0.0).astype(np.float32)
    vec_body = clip.raw_xy[..., 3, :] - clip.raw_xy[..., 6, :]
    body_h_ok = body_ok & (np.linalg.norm(vec_body, axis=-1) > 1e-3)
    vec_nose = clip.raw_xy[..., 0, :] - box_c_px
    h_ok = body_h_ok | ((~body_h_ok) & clip.point_mask[..., 0] & clip.observation_mask & (np.linalg.norm(vec_nose, axis=-1) > 1e-3))
    raw_h = np.where(body_h_ok[..., None], vec_body, vec_nose)
    theta_all = np.where(h_ok, np.arctan2(raw_h[..., 1], raw_h[..., 0]), 0.0).astype(np.float32)
    for mi in range(n_mice):
        theta_all[mi] = smooth_heading_circular(theta_all[mi], h_ok[mi], window=5)

    # Load fold models grouped by fold so shared Stage-1 encoder computes visual features once per fold
    s1_root = Path(stage1_dir) if stage1_dir else (runs_root / "stage1")
    fold_bundles = []
    shared_dino_bb = None
    for fi in folds:
        ck_paths = [runs_root / f"fold_{fi}" / m / "best.pt" for m in models]
        ck_paths = [p for p in ck_paths if p.is_file()]
        if not ck_paths:
            continue
        t_mods = []
        vdim = 0
        for cp in ck_paths:
            ck = torch.load(cp, map_location=device, weights_only=False)
            vdim = int(ck["config"]["model"].get("vis_dim", 0))
            tm = make_model(ck["config"]).to(device).eval()
            tm.load_state_dict(ck["model_state"])
            if use_compile and hasattr(torch, "compile"):
                tm = torch.compile(tm)
            t_mods.append(tm)
        s1_net = None
        img_sz = 140
        if vdim > 0:
            s1_p = s1_root / f"stage1_{vis_candidate}_fold_{fi}.pt"
            if not s1_p.is_file():
                s1_p = runs_root.parent / f"stage1_{vis_candidate}_fold_{fi}.pt"
            if s1_p.is_file():
                s1_net, cand, img_sz = _load_stage1_encoder(s1_p, device, shared_dino_bb)
                if cand == "dinov2" and shared_dino_bb is None:
                    shared_dino_bb = s1_net.encoder.backbone
        fold_bundles.append({"fold": fi, "s1": s1_net, "img_sz": img_sz, "t_mods": t_mods, "vdim": vdim})

    assert fold_bundles, f"No V3 checkpoints found under {runs_root}"

    # Stream chunking with cosine overlap blending for multi-hour continuous videos
    step = max(1, chunk_frames - overlap_frames) if t_total > chunk_frames else t_total
    starts = list(range(0, max(1, t_total - overlap_frames), step)) if t_total > chunk_frames else [0]
    if starts[-1] + chunk_frames < t_total:
        starts.append(max(0, t_total - chunk_frames))

    prob_acc = np.zeros((n_mice, t_total, 2), dtype=np.float64)
    weight_acc = np.zeros((n_mice, t_total, 1), dtype=np.float64)
    mir_cfg = {"aug_prob": 1.0, "mirror_prob": 1.0, "speed_prob": 0.0, "scale_jitter_range": [1.0, 1.0], "noise_std": 0.0, "burst_drop_prob": 0.0}
    rng = np.random.default_rng(1)

    with torch.no_grad():
        for ch_idx, st_f in enumerate(starts):
            en_f = min(t_total, st_f + chunk_frames)
            c_len = en_f - st_f
            # Cosine blend window over overlapped chunk boundaries
            w_t = np.ones((c_len,), dtype=np.float64)
            if len(starts) > 1:
                ov = min(overlap_frames, c_len // 2)
                if st_f > 0 and ov > 0:
                    w_t[:ov] *= np.linspace(0.05, 1.0, ov)
                if en_f < t_total and ov > 0:
                    w_t[-ov:] *= np.linspace(1.0, 0.05, ov)

            need_vis = any(fb["s1"] is not None for fb in fold_bundles)
            gray_chunk = _decode_video_frames_gray(sample_dir / "clip.mp4", st_f, en_f) if need_vis else None

            p_chunk = torch.from_numpy(pose_feats[:, st_f:en_f]).unsqueeze(0).to(device)
            m_chunk = torch.from_numpy(clip.observation_mask[:, st_f:en_f]).unsqueeze(0).to(device)
            if use_mirror_tta:
                samp_tmp = {
                    "features": torch.from_numpy(pose_feats[:, st_f:en_f]),
                    "observation_mask": torch.from_numpy(clip.observation_mask[:, st_f:en_f]),
                    "time": torch.from_numpy(clip.timestamps[st_f:en_f].astype(np.float32)),
                    "frame_targets": torch.zeros((n_mice, c_len, 2), dtype=torch.float32),
                    "frame_known": torch.ones((n_mice, c_len, 2), dtype=torch.bool),
                }
                p_mir = augment_features_v3_fast(samp_tmp, rng, mir_cfg)["features"].unsqueeze(0).to(device)

            anchors = torch.from_numpy(np.arange(0, c_len, 2, dtype=np.int64)).to(device)
            chunk_prob_sum = np.zeros((n_mice, c_len, 2), dtype=np.float64)
            n_models_used = 0

            # Pre-crop per mouse ROI sequence once per chunk across folds
            roi_tensors = {}
            if need_vis and gray_chunk is not None and gray_chunk.shape[0] > 0:
                for mi in range(n_mice):
                    if not clip.observation_mask[mi, st_f:en_f].any():
                        continue
                    g_np = _crop_gray_chunk_np(gray_chunk, center_px[mi, st_f:en_f], clip.observation_mask[mi, st_f:en_f], crop_side_px, 160)
                    roi_tensors[mi] = torch.from_numpy(g_np).to(device=device, dtype=torch.float32) / 255.0

            for fb in fold_bundles:
                v_orig, v_mir = None, None
                if fb["s1"] is not None and roi_tensors:
                    v_orig = torch.zeros((1, n_mice, c_len, 128), device=device, dtype=torch.float32)
                    v_mir = torch.zeros_like(v_orig) if use_mirror_tta else None
                    for mi, g_t in roi_tensors.items():
                        kp_t = torch.from_numpy(crop_kp[mi, st_f:en_f]).to(device)
                        pm_t = torch.from_numpy(clip.point_mask[mi, st_f:en_f]).to(device)
                        th_t = torch.from_numpy(theta_all[mi, st_f:en_f]).to(device)
                        ob_t = torch.from_numpy(clip.observation_mask[mi, st_f:en_f]).to(device)
                        for mir_flag, target_v in ((False, v_orig), (True, v_mir)):
                            if target_v is None:
                                continue
                            r4 = build_anchor_roi_batch_gpu(g_t, kp_t, pm_t, th_t, ob_t, anchors, fov_scale_ratio=3.3 / 4.6, out_size=fb["img_sz"], mirror_lr=mir_flag)
                            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                                emb_a = fb["s1"].encoder(r4)
                                seq_a = fb["s1"].forward_clip_seq(emb_a[None], ob_t[anchors][None])["emb"]
                            if seq_a.shape[1] == c_len:
                                fs = seq_a
                            elif seq_a.shape[1] > 1:
                                fs = F.interpolate(seq_a.transpose(1, 2).float(), size=c_len, mode="linear", align_corners=True).transpose(1, 2)
                            else:
                                fs = seq_a.repeat(1, c_len, 1).float()
                            target_v[0, mi] = fs[0] * ob_t[:, None].to(fs.dtype)

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    for tm in fb["t_mods"]:
                        pr = tm(p_chunk, m_chunk, vis_features=v_orig).sigmoid()
                        if use_mirror_tta:
                            pm_pr = tm(p_mir, m_chunk, vis_features=v_mir).sigmoid()
                            pr = 0.5 * (pr + pm_pr)
                        chunk_prob_sum += pr[0].float().cpu().numpy()
                        n_models_used += 1

            chunk_mean = chunk_prob_sum / max(1, n_models_used)
            prob_acc[:, st_f:en_f] += chunk_mean * w_t[None, :, None]
            weight_acc[:, st_f:en_f] += w_t[None, :, None]

    probs = (prob_acc / np.maximum(weight_acc, 1e-6)).astype(np.float32)
    probs = np.stack(
        [
            smooth_probabilities(probs[..., 0:1], clip.observation_mask, smooth_windows[0])[..., 0],
            smooth_probabilities(probs[..., 1:2], clip.observation_mask, smooth_windows[1])[..., 0],
        ],
        axis=-1,
    )
    probs[~clip.observation_mask] = 0.0

    rows = []
    for i, tid in enumerate(clip.ids):
        for t in range(t_total):
            observed = bool(clip.observation_mask[i, t])
            rows.append(
                {
                    "mouse_id": tid,
                    "frame": t,
                    "time": float(clip.timestamps[t]),
                    "observed": observed,
                    "probabilities": {
                        name: float(probs[i, t, k]) if observed else None for k, name in enumerate(INDIVIDUAL_CLASSES)
                    },
                }
            )

    events = decode_hysteresis_events(
        probs,
        clip.observation_mask,
        clip.timestamps,
        fps,
        clip.ids,
        INDIVIDUAL_CLASSES,
        list(thresholds),
        list(thresholds),
        min_frames=5,
        max_gap=2,
    )

    elapsed_s = time.perf_counter() - t_wall0
    return {
        "task": "individual",
        "version": "v3_sota",
        "source": clip.metadata.get("source", {}),
        "local_track_ids": clip.ids,
        "frame_end_convention": "exclusive",
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "chunks_processed": len(starts),
        "mirror_tta": bool(use_mirror_tta),
        "smooth_windows": {"grooming": smooth_windows[0], "rear_climb": smooth_windows[1]},
        "thresholds": {"grooming": thresholds[0], "rear_climb": thresholds[1]},
        "elapsed_seconds": round(elapsed_s, 3),
        "frame_predictions": rows,
        "events": events,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A100 multi-hour & clip V3-SOTA inference")
    parser.add_argument("--sample", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--runs-root", default="runs/individual_total_2745_v3")
    parser.add_argument("--stage1-dir", default=None)
    parser.add_argument("--vis-candidate", default="dinov2", choices=("dinov2", "convnext"))
    parser.add_argument("--models", default="local_conformer_v3,mstcn2_v3,bigru_conv_v3")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--chunk-frames", type=int, default=1800)
    parser.add_argument("--overlap-frames", type=int, default=180)
    parser.add_argument("--thresholds", default="0.5,0.5")
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args(argv)

    thrs = tuple(float(x.strip()) for x in args.thresholds.split(",") if x.strip())
    if len(thrs) == 1:
        thrs = (thrs[0], thrs[0])
    res = predict_v3_clip_or_stream(
        args.sample,
        args.runs_root,
        models=tuple(x.strip() for x in args.models.split(",") if x.strip()),
        folds=tuple(int(x.strip()) for x in args.folds.split(",") if x.strip()),
        stage1_dir=args.stage1_dir,
        vis_candidate=args.vis_candidate,
        device_arg=args.device,
        chunk_frames=args.chunk_frames,
        overlap_frames=args.overlap_frames,
        thresholds=(thrs[0], thrs[1]),
        use_mirror_tta=not args.no_tta,
        use_compile=args.compile,
    )
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote V3 A100 prediction ({len(res['events'])} events, {res['elapsed_seconds']}s) -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
