"""NVIDIA A100 production inference CLI for V6 Pure-Individual 4-Way Context-MIL models.

Key V6 features:
  - Pure-Individual 4-way output: `("grooming", "rear_climb", "static", "moving")`.
  - `--route route1 | route2 | fusion`:
      * `route1`: Paired fold Stage-1 DINOv2+LoRA + BiGRUConvV4 / LocalConformerV4 (V6 FP16 checkpoints)
      * `route2`: Keypoint-free ConvNeXt-TSM with V6 multi-window sliding + adaptive span coverage
      * `fusion`: Calibrated alpha-blended fusion of Route 1 + Route 2 (with optional stacking summary)
  - `--calib <v6_calibration.json>`: applies temperature, logit bias, fusion alpha, and Context-MIL decoding params.
  - `--social-events <json>`: implements user's deployment priority rule — active social frames
    (`Approach`, `Dispersal`, `Snout-head_contact`, `Snout-rear_contact`, `Attack`, `Chasing`,
    `Group locomotion`, etc.) strictly suppress individual output for the involved mice!
  - `--compile`: optional `torch.compile` acceleration on A100 BF16 / T4 FP16.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mouse_behavior.data import load_clip
from mouse_behavior.features_v2 import extract_visual_motion_features
from mouse_behavior.features_v3 import (
    compute_clip_scale_and_social_v3,
    compute_wall_context_v3,
    smooth_heading_circular,
)
from mouse_behavior.features_v4 import (
    build_v4_dual_roi_batch_gpu,
    build_v4_video_tube_gpu,
    extract_features_v4,
)
from mouse_behavior.models.v4_multimodal import BiGRUConvV4, DINOv2DualViewEncoder, LocalConformerV4
from mouse_behavior.models.v4_vision_only import build_v4_vision_model
from mouse_behavior.v6_pure_individual import (
    CLASSES_4WAY_V6,
    INDIVIDUAL_TARGET_CLASSES_V6,
    aggregate_v6_window_probs,
    apply_social_priority_override,
    apply_v6_calibrated_decoding,
    blend_route_probabilities,
    build_v6_eval_windows,
    compute_v6_clip_scores,
    mirror_v5_features,
)


def _state_dict_to_fp32(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if torch.is_tensor(v) and torch.is_floating_point(v):
            out[k] = v.float()
        else:
            out[k] = v
    return out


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


def _decode_hysteresis_events_v6(
    probs_t: np.ndarray,
    valid_t: np.ndarray,
    timestamps: np.ndarray,
    mouse_id: int,
    thresholds: tuple[float, float, float] = (0.5, 0.5, 0.5),
    min_frames: int = 5,
    max_gap: int = 2,
    low_ratio: float = 0.7,
) -> list[dict[str, Any]]:
    """Decode individual hysteresis events strictly on non-suppressed observed frames (`valid_t`)."""
    events: list[dict[str, Any]] = []
    t_len = probs_t.shape[0]
    for ci, name in enumerate(INDIVIDUAL_TARGET_CLASSES_V6):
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


def _resolve_calibration_v6(
    calib_path: str | Path | None,
    route: str,
    r1_variant: str,
    calib_profile: str | None,
    decode_mode: str,
) -> tuple[dict[str, Any] | None, str | None]:
    if calib_path is None:
        return None, None
    data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
    if "profiles" in data and isinstance(data["profiles"], dict):
        profiles = data["profiles"]
        defaults = data.get("default_profiles") or {}
        if calib_profile is not None:
            if calib_profile not in profiles:
                raise KeyError(
                    f"Calibration profile '{calib_profile}' not found in {calib_path}; available={sorted(profiles)}"
                )
            return dict(profiles[calib_profile]), calib_profile

        suffix = "_mean" if decode_mode == "mean" else ""
        if route == "route2":
            base = defaults.get("route2", "route2")
        elif route == "route1":
            if r1_variant == "ens2" and f"route1_ens2{suffix}" in profiles:
                base = "route1_ens2"
            elif r1_variant == "kd" and f"route1_kd{suffix}" in profiles:
                base = "route1_kd"
            else:
                base = defaults.get("route1", "route1_kd" if "route1_kd" in profiles else "route1_ens2")
        else:
            if r1_variant == "ens2" and f"fusion_ens2{suffix}" in profiles:
                base = "fusion_ens2"
            elif r1_variant == "kd" and f"fusion_kd{suffix}" in profiles:
                base = "fusion_kd"
            else:
                base = defaults.get("fusion", "fusion_kd" if "fusion_kd" in profiles else "fusion_ens2")

        cand_key = f"{base}{suffix}" if f"{base}{suffix}" in profiles else base
        if cand_key in profiles:
            return dict(profiles[cand_key]), str(cand_key)
        raise KeyError(f"Could not auto-resolve calibration profile '{cand_key}' in {calib_path}")
    if "deploy_calib" in data and isinstance(data["deploy_calib"], dict):
        return dict(data["deploy_calib"]), "deploy_calib"
    return dict(data), "direct"


def _extract_calib_thresholds(calib: dict[str, Any] | None) -> tuple[float, float, float] | None:
    if not calib:
        return None
    for key in ("thresholds", "class_thresholds", "target_thresholds"):
        val = calib.get(key)
        if isinstance(val, dict):
            if all(c in val for c in INDIVIDUAL_TARGET_CLASSES_V6):
                return (float(val["grooming"]), float(val["rear_climb"]), float(val["static"]))
        elif isinstance(val, (list, tuple)) and len(val) >= 3:
            return (float(val[0]), float(val[1]), float(val[2]))
    return None


def _parse_fold_from_path(p: Path) -> int | None:
    m = re.search(r"fold[_-]?(\d+)", str(p))
    return int(m.group(1)) if m else None


def _load_route1_bundle_v6(
    r1_root: Path,
    device: torch.device,
    use_compile: bool,
    *,
    r1_variant: str = "auto",
    only_fold: int = -1,
) -> list[dict[str, Any]]:
    import timm  # noqa: PLC0415

    s1_dir = r1_root / "stage1"
    s1_files = sorted(s1_dir.glob("stage1_dinov2_v6_fold_*.pt"))
    if not s1_files:
        s1_files = sorted(s1_dir.glob("stage1_dinov2_v5_fold_*.pt"))
    if not s1_files:
        s1_files = sorted(s1_dir.glob("stage1_dinov2_v4_fold_*.pt"))
    if not s1_files:
        raise FileNotFoundError(f"No Route 1 Stage-1 checkpoints under {s1_dir}")

    s1_by_fold: dict[int, Path] = {}
    for p in s1_files:
        f_idx = _parse_fold_from_path(p)
        if f_idx is not None:
            s1_by_fold[f_idx] = p
    if not s1_by_fold:
        s1_by_fold[0] = s1_files[0]

    kd_root = r1_root / "kd_student"
    t_root = r1_root / "teachers"
    variant = r1_variant
    if variant == "auto":
        variant = "kd" if (kd_root.is_dir() and any(kd_root.rglob("best.pt"))) else "ens2"

    if variant == "kd":
        ck_paths = sorted(kd_root.rglob("best.pt")) if kd_root.is_dir() else []
    elif variant == "ens2":
        ck_paths = sorted(t_root.rglob("best.pt")) if t_root.is_dir() else []
    else:
        ck_paths = [p for p in sorted(r1_root.rglob("best.pt")) if "stage1" not in p.parts]

    if not ck_paths:
        ck_paths = [p for p in sorted(r1_root.rglob("best.pt")) if "stage1" not in p.parts]
    if not ck_paths:
        raise FileNotFoundError(f"No Route 1 temporal best.pt checkpoints under {r1_root} (variant={variant})")

    models_by_fold: dict[int, list[torch.nn.Module]] = {}
    for ck_p in ck_paths:
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        f_idx = int(ck.get("fold", _parse_fold_from_path(ck_p) or 0))
        if only_fold >= 0 and f_idx != only_fold:
            continue
        arch = ck.get("arch", "bigru_conv_v4")
        if arch == "local_conformer_v4":
            m: torch.nn.Module = LocalConformerV4(
                input_dim=132, vis_dim=192, num_classes=4, d_model=160, num_heads=4, num_layers=3, window_size=64
            )
        else:
            m = BiGRUConvV4(
                input_dim=132, vis_dim=192, num_classes=4, d_model=160, hidden_dim=128, num_layers=2
            )
        m.load_state_dict(_state_dict_to_fp32(ck["model_state"]))
        m.to(device).eval()
        if use_compile and hasattr(torch, "compile"):
            m = torch.compile(m)
        models_by_fold.setdefault(f_idx, []).append(m)

    if not models_by_fold:
        raise FileNotFoundError(f"No Route 1 temporal models matched fold={only_fold} under {r1_root}")

    fold_bundles: list[dict[str, Any]] = []
    for f_idx in sorted(models_by_fold.keys()):
        s1_path = s1_by_fold.get(f_idx, s1_files[0])
        backbone = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=126)
        vis_enc = DINOv2DualViewEncoder(
            dinov2_backbone=backbone, dino_dim=384, out_dim=192, lora_r=8, lora_last_n_blocks=2
        )
        ck_s1 = torch.load(s1_path, map_location="cpu", weights_only=False)
        vis_enc.load_state_dict(_state_dict_to_fp32(ck_s1["trainable_state"]), strict=False)
        vis_enc.to(device).eval()
        fold_bundles.append({"fold": f_idx, "vis_enc": vis_enc, "models": models_by_fold[f_idx]})

    return fold_bundles


def _load_route2_bundle_v6(
    r2_root: Path,
    device: torch.device,
    use_compile: bool,
    *,
    only_fold: int = -1,
) -> list[tuple[torch.nn.Module, int]]:
    models: list[tuple[torch.nn.Module, int]] = []
    for ck_p in sorted(r2_root.rglob("best.pt")):
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        arch = str(ck.get("arch", "convnext_tsm")).lower()
        if "swin" in arch:
            continue  # V6 Route 2 uses ConvNeXt-TSM ONLY
        f_idx = int(ck.get("fold", _parse_fold_from_path(ck_p) or 0))
        if only_fold >= 0 and f_idx != only_fold:
            continue
        nf = int(ck.get("num_frames", 32))
        m = build_v4_vision_model(arch, num_classes=4, num_frames=nf, pretrained=False)
        m.load_state_dict(_state_dict_to_fp32(ck["model_state"]))
        m.to(device).eval()
        if use_compile and hasattr(torch, "compile"):
            m = torch.compile(m)
        models.append((m, nf))
    if not models:
        raise FileNotFoundError(f"No V6 Route 2 ConvNeXt-TSM best.pt checkpoints under {r2_root} (fold={only_fold})")
    return models


def predict_v6(
    sample_dir: str | Path,
    *,
    route: str = "fusion",
    r1_root: str | Path | None = None,
    r1_variant: str = "auto",
    r2_root: str | Path | None = None,
    calib_path: str | Path | None = None,
    calib_profile: str | None = None,
    decode_mode: str = "auto",
    fusion_alpha_override: float | None = None,
    social_events_path: str | Path | None = None,
    only_fold: int = -1,
    device_arg: str = "auto",
    chunk_frames: int = 1800,
    overlap_frames: int = 180,
    thresholds_override: tuple[float, float, float] | None = None,
    use_tta: bool = True,
    use_compile: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_arg == "auto" else torch.device(device_arg)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    eff_decode_mode = "context_mil" if decode_mode == "auto" else decode_mode
    calib, resolved_profile = _resolve_calibration_v6(calib_path, route, r1_variant, calib_profile, eff_decode_mode)
    fusion_alpha = (
        float(fusion_alpha_override)
        if fusion_alpha_override is not None
        else float((calib or {}).get("fusion_alpha", 0.5))
    )
    thresholds = thresholds_override if thresholds_override is not None else (_extract_calib_thresholds(calib) or (0.5, 0.5, 0.5))

    social_payload = None
    if social_events_path is not None:
        sp = Path(social_events_path)
        if not sp.is_file():
            raise FileNotFoundError(f"Missing --social-events JSON file: {sp}")
        social_payload = json.loads(sp.read_text(encoding="utf-8"))

    sample_dir = Path(sample_dir)
    clip = load_clip(
        sample_dir, confidence_threshold=0.2, arena_box=None, feature_scale=0.05, max_mice=64, feature_version="v1"
    )
    box_det = clip.box_detected if clip.box_detected is not None else clip.observation_mask
    c_meta = clip.metadata["clip"]
    width, height = float(c_meta["width"]), float(c_meta["height"])
    coord_scale = max(width, height)
    boxes_norm = (clip.boxes / coord_scale).astype(np.float32)

    clip_scale, social, directed = compute_clip_scale_and_social_v3(
        clip.xy, clip.point_mask, clip.observation_mask, boxes_norm, clip.timestamps
    )
    clip_scale_px = max(float(clip_scale) * coord_scale, 24.0)

    r1_bundles = (
        _load_route1_bundle_v6(Path(r1_root), device, use_compile, r1_variant=r1_variant, only_fold=only_fold)
        if route in ("route1", "fusion")
        else None
    )
    r2_models = (
        _load_route2_bundle_v6(Path(r2_root), device, use_compile, only_fold=only_fold)
        if route in ("route2", "fusion")
        else None
    )

    feats_v4 = None
    if r1_bundles is not None:
        wall = compute_wall_context_v3(
            clip.xy,
            clip.point_mask,
            clip.observation_mask,
            boxes_norm,
            clip_scale,
            frame_bounds_norm=(width / coord_scale, height / coord_scale),
        )
        vis_raw = extract_visual_motion_features(
            sample_dir / "clip.mp4", clip.raw_xy, clip.point_mask, clip.observation_mask, clip.boxes, clip.n_frames
        )
        feats_v4 = extract_features_v4(
            clip.xy,
            clip.confidence,
            clip.point_mask,
            clip.observation_mask,
            boxes_norm,
            clip.timestamps,
            box_detected=box_det,
            clip_scale=clip_scale,
            social_context=social,
            directed_raw=directed,
            wall_context=wall,
            visual_raw=vis_raw,
            frame_bounds_norm=(width / coord_scale, height / coord_scale),
        )

    n_mice, t_total = box_det.shape
    prob_sum = np.zeros((n_mice, t_total, 4), dtype=np.float32)
    prob_wt = np.zeros((n_mice, t_total), dtype=np.float32)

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
                    clip.boxes[:, st_f:en_f],
                    clip.raw_xy[:, st_f:en_f],
                    clip.point_mask[:, st_f:en_f],
                    clip.observation_mask[:, st_f:en_f],
                    box_det[:, st_f:en_f],
                    mi,
                    clip_scale_px,
                )
                roi_u8 = _crop_gray_seq(gray_win, meta_mi["centers"], int(meta_mi["side_px"]), out_size=192)
                gray_t = torch.from_numpy(roi_u8).to(device=device, dtype=torch.float32) / 255.0
                tbox_t = torch.from_numpy(meta_mi["target_box_crop"]).to(device)
                nbox_t = torch.from_numpy(meta_mi["neighbor_boxes_crop"]).to(device)
                det_t = torch.from_numpy(det_mi).to(device)

                p_r1: np.ndarray | None = None
                p_r2: np.ndarray | None = None

                if r1_bundles is not None and feats_v4 is not None:
                    kp_t = torch.from_numpy(meta_mi["kp_in_crop"]).to(device)
                    km_t = torch.from_numpy(meta_mi["kp_mask"]).to(device)
                    th_t = torch.from_numpy(meta_mi["theta_rad"]).to(device)
                    anc = torch.arange(0, clen, 2, device=device, dtype=torch.long)
                    if anc[-1] != clen - 1:
                        anc = torch.cat([anc, torch.tensor([clen - 1], device=device)])

                    pf_t = torch.from_numpy(feats_v4[mi, st_f:en_f]).unsqueeze(0).to(device)
                    pf_m = mirror_v5_features(pf_t) if use_tta else None
                    m_t = det_t.unsqueeze(0)

                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        fr_n, wr_n = build_v4_dual_roi_batch_gpu(
                            gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, anc, out_size=126, mirror_lr=False
                        )
                        if use_tta:
                            fr_m, wr_m = build_v4_dual_roi_batch_gpu(
                                gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, anc, out_size=126, mirror_lr=True
                            )
                        else:
                            fr_m, wr_m = None, None

                    p_acc = torch.zeros((clen, 4), device=device, dtype=torch.float32)
                    n_models_total = 0
                    for bundle in r1_bundles:
                        vis_enc = bundle["vis_enc"]
                        vn_list, vm_list = [], []
                        for st_a in range(0, anc.numel(), 64):
                            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                                vn_list.append(vis_enc(fr_n[st_a : st_a + 64], wr_n[st_a : st_a + 64]).float())
                                if use_tta and fr_m is not None and wr_m is not None:
                                    vm_list.append(vis_enc(fr_m[st_a : st_a + 64], wr_m[st_a : st_a + 64]).float())
                        ve_n_anc = torch.cat(vn_list, dim=0)
                        ve_n = (
                            F.interpolate(
                                ve_n_anc.transpose(0, 1).unsqueeze(0), size=clen, mode="linear", align_corners=False
                            )
                            .squeeze(0)
                            .transpose(0, 1)
                            .unsqueeze(0)
                        )
                        ve_m = None
                        if use_tta and vm_list:
                            ve_m_anc = torch.cat(vm_list, dim=0)
                            ve_m = (
                                F.interpolate(
                                    ve_m_anc.transpose(0, 1).unsqueeze(0), size=clen, mode="linear", align_corners=False
                                )
                                .squeeze(0)
                                .transpose(0, 1)
                                .unsqueeze(0)
                            )

                        for tm in bundle["models"]:
                            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                                pn = F.softmax(tm(pf_t, ve_n, m_t)["logits"][0].float(), dim=-1)
                                if use_tta and pf_m is not None and ve_m is not None:
                                    pm = F.softmax(tm(pf_m, ve_m, m_t)["logits"][0].float(), dim=-1)
                                    p_acc += 0.5 * (pn + pm)
                                else:
                                    p_acc += pn
                            n_models_total += 1
                    p_r1 = (p_acc / max(n_models_total, 1)).cpu().numpy()

                if r2_models is not None:
                    p_acc2 = np.zeros((clen, 4), dtype=np.float32)
                    for m2, nf2 in r2_models:
                        stride = 2
                        span = (nf2 - 1) * stride + 1
                        if clen <= 360:
                            # Short/medium clip: use V6 multi-window (adaptive full-span + up to 3 local windows)
                            win_plan = build_v6_eval_windows(
                                clen, num_frames=nf2, base_stride=stride, max_local_windows=3
                            )
                            idx_list, prob_list = [], []
                            for idx_arr, _wname in win_plan:
                                idx_t = torch.from_numpy(idx_arr).to(device=device, dtype=torch.long)
                                tube, _ = build_v4_video_tube_gpu(
                                    gray_t[idx_t],
                                    tbox_t[idx_t],
                                    nbox_t[idx_t],
                                    det_t[idx_t],
                                    num_frames=nf2,
                                    stride=1,
                                    out_size=160,
                                    start_frame=0,
                                )
                                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                                    p_t = F.softmax(m2(tube.unsqueeze(0))["logits"][0].float(), dim=-1)
                                    if use_tta:
                                        p_t = 0.5 * (
                                            p_t + F.softmax(m2(torch.flip(tube, dims=(-1,)).unsqueeze(0))["logits"][0].float(), dim=-1)
                                        )
                                idx_list.append(idx_arr)
                                prob_list.append(p_t.cpu().numpy())
                            p_m2 = aggregate_v6_window_probs(clen, idx_list, prob_list, det_mask_roi=None)
                        else:
                            # Long continuous stream: 50%-overlapping sliding windows
                            w_step = max(stride, span // 2)
                            w_starts = list(range(0, max(1, clen - span + 1), w_step))
                            if not w_starts or w_starts[-1] + span < clen:
                                w_starts.append(max(0, clen - span))
                            idx_list, prob_list = [], []
                            for ws in w_starts:
                                tube, s_idx = build_v4_video_tube_gpu(
                                    gray_t,
                                    tbox_t,
                                    nbox_t,
                                    det_t,
                                    num_frames=nf2,
                                    stride=stride,
                                    out_size=160,
                                    start_frame=ws,
                                )
                                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                                    p_t = F.softmax(m2(tube.unsqueeze(0))["logits"][0].float(), dim=-1)
                                    if use_tta:
                                        p_t = 0.5 * (
                                            p_t + F.softmax(m2(torch.flip(tube, dims=(-1,)).unsqueeze(0))["logits"][0].float(), dim=-1)
                                        )
                                idx_list.append(s_idx.cpu().numpy())
                                prob_list.append(p_t.cpu().numpy())
                            p_m2 = aggregate_v6_window_probs(clen, idx_list, prob_list, det_mask_roi=None)
                        p_acc2 += p_m2
                    p_r2 = p_acc2 / len(r2_models)

                if p_r1 is not None and p_r2 is not None:
                    p_chunk = blend_route_probabilities(p_r1, p_r2, fusion_alpha).astype(np.float32)
                elif p_r1 is not None:
                    p_chunk = p_r1
                elif p_r2 is not None:
                    p_chunk = p_r2
                else:
                    raise RuntimeError("Neither Route 1 nor Route 2 produced predictions.")

                w_eff = win_w * det_mi.astype(np.float32)
                prob_sum[mi, st_f:en_f] += p_chunk * w_eff[:, None]
                prob_wt[mi, st_f:en_f] += w_eff

    probs = np.zeros_like(prob_sum)
    valid = prob_wt > 1e-6
    probs[valid] = prob_sum[valid] / prob_wt[valid, None]

    # Calibrated frame decoding on observed frames
    cal_probs = probs.copy()
    if calib is not None:
        for mi in range(n_mice):
            obs_idx = np.flatnonzero(box_det[mi])
            if obs_idx.size > 0:
                cp_obs, _ = apply_v6_calibrated_decoding(probs[mi, obs_idx], calib)
                cal_probs[mi, obs_idx] = cp_obs.astype(np.float32)

    # Apply user-confirmed deployment priority rule: active social frames suppress individual output!
    social_override = apply_social_priority_override(
        cal_probs, box_det, clip.timestamps, [int(x) for x in clip.ids], social_payload
    )
    eff_probs = social_override["effective_probs"]
    eff_valid_mask = social_override["effective_valid_mask"]
    social_active_mask = social_override["social_active_mask"]
    active_social_labels = social_override["active_social_labels"]

    frame_preds = []
    events = []
    per_mouse_summary = []
    for mi, mid in enumerate(clip.ids):
        events.extend(
            _decode_hysteresis_events_v6(
                eff_probs[mi], eff_valid_mask[mi], clip.timestamps, mid, thresholds=thresholds
            )
        )
        eff_obs = np.flatnonzero(eff_valid_mask[mi])
        if eff_obs.size > 0:
            p_mean = compute_v6_clip_scores(probs[mi, eff_obs], None)
            p_mil = compute_v6_clip_scores(
                probs[mi, eff_obs],
                calib if (calib is not None and "mil_beta" in calib) else {"mil_beta": 0.45, "peak_frac": 0.35},
            )
            p_mean_cal, _ = apply_v6_calibrated_decoding(p_mean[None, :], calib)
            p_mil_cal, _ = apply_v6_calibrated_decoding(p_mil[None, :], calib)
            chosen_p = p_mil_cal[0] if eff_decode_mode == "context_mil" else p_mean_cal[0]
            per_mouse_summary.append(
                {
                    "mouse_id": int(mid),
                    "active_individual_frames": int(eff_obs.size),
                    "suppressed_by_social_frames": int((box_det[mi] & social_active_mask[mi]).sum()),
                    "predicted_class": CLASSES_4WAY_V6[int(np.argmax(chosen_p))],
                    "clip_mean_probabilities": {CLASSES_4WAY_V6[c]: round(float(p_mean_cal[0, c]), 5) for c in range(4)},
                    "context_mil_probabilities": {CLASSES_4WAY_V6[c]: round(float(p_mil_cal[0, c]), 5) for c in range(4)},
                }
            )

        for ti in range(t_total):
            det_ok = bool(box_det[mi, ti])
            soc_sup = bool(social_active_mask[mi, ti])
            soc_list = active_social_labels.get((mi, ti), [])
            if det_ok and not soc_sup:
                probs_dict = {name: round(float(eff_probs[mi, ti, ci]), 6) for ci, name in enumerate(CLASSES_4WAY_V6)}
                eff_beh = CLASSES_4WAY_V6[int(np.argmax(eff_probs[mi, ti]))]
            elif soc_sup:
                probs_dict = None
                eff_beh = soc_list[0] if soc_list else "Social"
            else:
                probs_dict = None
                eff_beh = None
            frame_preds.append(
                {
                    "mouse_id": int(mid),
                    "frame": int(ti),
                    "time": float(clip.timestamps[ti]),
                    "observed": det_ok,
                    "suppressed_by_social": soc_sup,
                    "active_social_behaviors": soc_list,
                    "effective_behavior": eff_beh,
                    "probabilities": probs_dict,
                }
            )

    return {
        "schema": "mouse_behavior_v6_prediction_v1",
        "route": route,
        "r1_variant": r1_variant if route in ("route1", "fusion") else None,
        "decode_mode": eff_decode_mode,
        "calibration_applied": calib is not None,
        "calibration_profile": resolved_profile,
        "fusion_alpha": round(fusion_alpha, 4) if route == "fusion" else None,
        "thresholds": [round(float(x), 4) for x in thresholds],
        "social_override_summary": {
            "social_events_supplied": social_events_path is not None,
            "social_events_parsed": social_override["social_events_parsed"],
            "suppressed_individual_frames_total": social_override["suppressed_frames_total"],
        },
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "chunks_processed": len(starts),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "classes": list(CLASSES_4WAY_V6),
        "per_mouse_summary": per_mouse_summary,
        "events": events,
        "frame_predictions": frame_preds,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NVIDIA A100 V6 Pure-Individual 4-Way Context-MIL inference (with optional --social-events override)"
    )
    parser.add_argument("--route", default="fusion", choices=("route1", "route2", "fusion"))
    parser.add_argument("--sample", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--r1-root", default="runs/v6_pure_individual/route1_multimodal")
    parser.add_argument("--r1-variant", default="auto", choices=("auto", "kd", "ens2", "all"))
    parser.add_argument("--r2-root", default="runs/v6_pure_individual/route2_vision")
    parser.add_argument("--calib", default=None, help="Path to v6_calibration.json (optional)")
    parser.add_argument("--calib-profile", default=None, help="Explicit profile inside v6_calibration.json")
    parser.add_argument("--decode-mode", default="auto", choices=("auto", "mean", "context_mil"))
    parser.add_argument("--fusion-alpha", type=float, default=None, help="Override Route 1 fusion weight in [0, 1]")
    parser.add_argument(
        "--social-events",
        default=None,
        help="Optional social/group events JSON; active social frames strictly suppress individual outputs!",
    )
    parser.add_argument("--fold", type=int, default=-1, help="Run a single fold (0/1/2) or -1 for all folds")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--chunk-frames", type=int, default=1800)
    parser.add_argument("--overlap-frames", type=int, default=180)
    parser.add_argument("--thresholds", default=None, help="Comma-separated G,R,S thresholds (overrides --calib)")
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args(argv)

    thrs_override: tuple[float, float, float] | None = None
    if args.thresholds is not None:
        thrs = tuple(float(x.strip()) for x in args.thresholds.split(",") if x.strip())
        if len(thrs) == 1:
            thrs_override = (thrs[0], thrs[0], thrs[0])
        elif len(thrs) >= 3:
            thrs_override = (thrs[0], thrs[1], thrs[2])
        else:
            raise ValueError(f"Expected 1 or 3 comma-separated thresholds, got: {args.thresholds}")

    res = predict_v6(
        args.sample,
        route=args.route,
        r1_root=args.r1_root,
        r1_variant=args.r1_variant,
        r2_root=args.r2_root,
        calib_path=args.calib,
        calib_profile=args.calib_profile,
        decode_mode=args.decode_mode,
        fusion_alpha_override=args.fusion_alpha,
        social_events_path=args.social_events,
        only_fold=args.fold,
        device_arg=args.device,
        chunk_frames=args.chunk_frames,
        overlap_frames=args.overlap_frames,
        thresholds_override=thrs_override,
        use_tta=not args.no_tta,
        use_compile=args.compile,
    )
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"Wrote V6 A100 ({args.route}, decode={res['decode_mode']}, calib={res['calibration_applied']}, "
        f"social_suppressed_frames={res['social_override_summary']['suppressed_individual_frames_total']}) "
        f"({len(res['events'])} events, {res['elapsed_seconds']}s) -> {out_p}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
