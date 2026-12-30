"""Colab Route 1: Train & evaluate V4 Multimodal (TOTAL -> zero-leakage Val-OOD-Clean & OOF Val-Total-OOD).

Pipeline:
  1. Stage-1 (3 balanced session-disjoint folds): Train DINOv2DualViewEncoder (DINOv2-Small-Reg4 + LoRA on
     last 2 blocks + Spatial Cross-Attention + Dual 5-ch Fine/Wide Motion Stems) with strong bright/dark
     domain randomization & 2.5x hard-case weighting (cage-edge rearing / static head-turn).
  2. Export 192d dual-view anchor embeddings (normal + LR mirror) per fold.
  3. Stage-2 (3 folds x 2 architectures): BiGRUConvV4 + LocalConformerV4 with 132-dim features_v4 +
     4-class joint head [grooming, rear_climb, static, other] + SupCon.
  4. Speed-gated online 4-way KL KD -> student_v4_r1_kd (BiGRUConvV4) if ensemble overhead >= 15%.
  5. Full zero-leakage eval on Val-OOD-Clean (3,066 unseen 20261203 bright/dark clips) + strict OOF eval on
     Val-Total-OOD (1,469 clips) with dedicated cage-edge & static head-turn diagnostics.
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
RUN_ROOT = WORK / "runs" / "v4_route1_multimodal"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mouse_behavior.eval_v4 import evaluate_v4_predictions
from mouse_behavior.features_v3 import _V3_KP_SWAP, _V3_MIRROR_NEG_IDX
from mouse_behavior.features_v4 import build_v4_dual_roi_batch_gpu
from mouse_behavior.models.v4_multimodal import (
    BiGRUConvV4,
    DINOv2DualViewEncoder,
    LocalConformerV4,
    v4_joint_loss,
)

STATUS_PATH = RUN_ROOT / "progress.json"


def _mirror_v4_tensor(f: torch.Tensor) -> torch.Tensor:
    """Exact horizontal mirror on [T, 132] or [B, T, 132] V4 features matching LR-flipped visual embeddings."""
    out = f.clone()
    swap = _V3_KP_SWAP.tolist()
    neg = _V3_MIRROR_NEG_IDX.tolist()
    has_b = out.ndim == 3
    if not has_b:
        out = out.unsqueeze(0)
    b, t, _ = out.shape
    el = out[:, :, 0:14].view(b, t, 7, 2)[:, :, swap, :].reshape(b, t, 14)
    out[:, :, 0:14] = el
    out[:, :, 14:21] = out[:, :, 14:21][:, :, swap]
    out[:, :, 21:28] = out[:, :, 21:28][:, :, swap]
    ed = out[:, :, 28:42].view(b, t, 7, 2)[:, :, swap, :].reshape(b, t, 14)
    out[:, :, 28:42] = ed
    out[:, :, 42:49] = out[:, :, 42:49][:, :, swap]
    out[:, :, neg] *= -1.0
    out[:, :, 119] *= -1.0  # heading_radial_sin
    return out if has_b else out.squeeze(0)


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


def _sample_weights(recs: list[dict[str, Any]]) -> list[float]:
    cnt = [0, 0, 0, 0]
    for r in recs:
        if r["static_known"]:
            cnt[r["label_4way"]] += 1
    inv = [1.0 / max(c, 1) ** 0.5 for c in cnt]
    ws = []
    for r in recs:
        w = inv[r["label_4way"]] if r["static_known"] else inv[3] * 0.6
        if r["tags"].get("is_hard_case"):
            w *= 1.8
        ws.append(float(w))
    return ws


def _train_stage1_fold(
    fold: int,
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    all_needed_recs: list[dict[str, Any]],
    roi_cache: dict[str, np.ndarray],
    device: torch.device,
    amp_dtype: torch.dtype,
    epochs: int,
    emb_dir: Path,
) -> dict[str, Any]:
    import timm

    st1_dir = RUN_ROOT / "stage1"
    st1_dir.mkdir(parents=True, exist_ok=True)
    ck_path = st1_dir / f"stage1_dinov2_v4_fold_{fold}.pt"
    emb_path = emb_dir / f"vis_emb_v4_fold_{fold}.pt"
    if ck_path.exists() and emb_path.exists():
        print(f"[R1 Stage1 fold {fold}] cached, skipping", flush=True)
        return {"skipped": True}

    _set_seed(100 + fold)
    backbone = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=126)
    enc = DINOv2DualViewEncoder(dinov2_backbone=backbone, dino_dim=384, out_dim=192, lora_r=8, lora_last_n_blocks=2)
    head = nn.Linear(192, 4)
    enc.to(device)
    head.to(device)

    trainable_params = [p for p in enc.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(trainable_params, lr=2.5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=2e-5)

    # Balanced class weights in CE
    cnt = [max(1, sum(1 for r in train_recs if r["static_known"] and r["label_4way"] == c)) for c in range(4)]
    cw = torch.tensor([(sum(cnt) / (4.0 * c)) ** 0.5 for c in cnt], device=device, dtype=torch.float32)

    rng = np.random.default_rng(1000 + fold)
    best_val = -1.0
    best_state = None
    best_head = None
    t_fold = time.perf_counter()

    # Keep ~1600 balanced steps/epoch -> fast, stable LoRA fine-tuning
    sample_probs = np.array(_sample_weights(train_recs), dtype=np.float64)
    sample_probs /= sample_probs.sum()
    steps_per_ep = min(len(train_recs), 1200)
    k_anchors = 12  # continuous anchor frames per clip per step

    for ep in range(1, epochs + 1):
        enc.train()
        head.train()
        idxs = rng.choice(len(train_recs), size=steps_per_ep, replace=True, p=sample_probs)
        loss_sum = 0.0
        opt.zero_grad(set_to_none=True)
        accum = 4

        for si, ri in enumerate(idxs):
            r = train_recs[int(ri)]
            gray_u8 = roi_cache[r["roi_key"]]
            stride = int(r.get("roi_stride", 1))
            t_len = int(r["n_frames"])
            t_roi = min(len(gray_u8), (t_len + stride - 1) // stride)
            gray_t = torch.from_numpy(gray_u8[:t_roi]).to(device=device, dtype=torch.float32) / 255.0
            pre = bool(r.get("roi_meta_prestrided", False))
            kp_t = (r["kp_in_crop"][:t_roi] if pre else r["kp_in_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
            km_t = (r["kp_mask"][:t_roi] if pre else r["kp_mask"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.bool)
            th_t = (r["theta_rad"][:t_roi] if pre else r["theta_rad"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
            det_t = r["box_detected"][:t_len:stride][:t_roi].to(device=device, dtype=torch.bool)
            tbox_t = (r["target_box_crop"][:t_roi] if pre else r["target_box_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
            nbox_t = (r["neighbor_boxes_crop"][:t_roi] if pre else r["neighbor_boxes_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)

            det_idx = np.flatnonzero(det_t.cpu().numpy())
            if det_idx.size == 0:
                continue
            if det_idx.size > k_anchors:
                sel = np.linspace(0, det_idx.size - 1, k_anchors).round().astype(np.int64)
                anc = torch.from_numpy(det_idx[sel]).to(device=device, dtype=torch.long)
            else:
                anc = torch.from_numpy(det_idx).to(device=device, dtype=torch.long)

            mir = bool(rng.random() < 0.5)
            gam = float(rng.uniform(0.55, 1.75)) if rng.random() < 0.7 else 1.0
            bsh = float(rng.uniform(-0.14, 0.14)) if rng.random() < 0.7 else 0.0
            csc = float(rng.uniform(0.75, 1.30)) if rng.random() < 0.6 else 1.0
            blr = float(rng.uniform(0.55, 0.90)) if rng.random() < 0.3 else None
            ns = float(rng.uniform(0.0, 0.03)) if rng.random() < 0.4 else 0.0

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                fr, wr = build_v4_dual_roi_batch_gpu(
                    gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, anc,
                    out_size=126, gamma_val=gam, brightness_shift=bsh,
                    contrast_scale=csc, blur_downscale=blr, noise_std=ns, mirror_lr=mir,
                )
                emb = enc(fr, wr)  # [K, 192]
                lg = head(emb.mean(dim=0, keepdim=True))  # [1, 4]
                y = torch.tensor([r["label_4way"]], device=device, dtype=torch.long)
                sw = 2.5 if r["tags"].get("is_hard_case") else 1.0
                if r["static_known"]:
                    loss = F.cross_entropy(lg, y, weight=cw, label_smoothing=0.04) * sw
                else:
                    # group-state negative: penalize G/R only
                    loss = F.binary_cross_entropy_with_logits(lg[:, :2], torch.zeros((1, 2), device=device, dtype=lg.dtype)) * 0.6
                (loss / accum).backward()
            loss_sum += float(loss.detach().item())
            if (si + 1) % accum == 0 or (si + 1) == len(idxs):
                torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()

        # Quick validation macro-F1 on fold val set
        enc.eval()
        head.eval()
        val_preds, val_ys = [], []
        with torch.no_grad():
            for r in val_recs:
                if not r["static_known"]:
                    continue
                gray_u8 = roi_cache[r["roi_key"]]
                stride = int(r.get("roi_stride", 1))
                t_len = int(r["n_frames"])
                t_roi = min(len(gray_u8), (t_len + stride - 1) // stride)
                gray_t = torch.from_numpy(gray_u8[:t_roi]).to(device=device, dtype=torch.float32) / 255.0
                pre = bool(r.get("roi_meta_prestrided", False))
                kp_t = (r["kp_in_crop"][:t_roi] if pre else r["kp_in_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
                km_t = (r["kp_mask"][:t_roi] if pre else r["kp_mask"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.bool)
                th_t = (r["theta_rad"][:t_roi] if pre else r["theta_rad"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
                det_t = r["box_detected"][:t_len:stride][:t_roi].to(device=device, dtype=torch.bool)
                tbox_t = (r["target_box_crop"][:t_roi] if pre else r["target_box_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
                nbox_t = (r["neighbor_boxes_crop"][:t_roi] if pre else r["neighbor_boxes_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
                det_idx = np.flatnonzero(det_t.cpu().numpy())
                if det_idx.size == 0:
                    continue
                sel = np.linspace(0, det_idx.size - 1, min(10, det_idx.size)).round().astype(np.int64)
                anc = torch.from_numpy(det_idx[sel]).to(device=device, dtype=torch.long)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    fr, wr = build_v4_dual_roi_batch_gpu(gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, anc, out_size=126)
                    emb = enc(fr, wr)
                    lg = head(emb.mean(dim=0, keepdim=True))
                val_preds.append(int(lg.argmax(dim=-1).item()))
                val_ys.append(int(r["label_4way"]))
        f1s = []
        vp, vy = np.array(val_preds), np.array(val_ys)
        for c in range(3):
            tp = int(((vy == c) & (vp == c)).sum())
            fp = int(((vy != c) & (vp == c)).sum())
            fn = int(((vy == c) & (vp != c)).sum())
            f1s.append((2 * tp) / max(2 * tp + fp + fn, 1))
        m_f1 = float(np.mean(f1s))
        print(f"[R1 Stage1 f{fold}] ep {ep}/{epochs} loss={loss_sum/max(len(idxs),1):.4f} val_3t_F1={m_f1:.4f} (G={f1s[0]:.3f} R={f1s[1]:.3f} S={f1s[2]:.3f}) t={time.perf_counter()-t_fold:.1f}s", flush=True)
        if m_f1 >= best_val:
            best_val = m_f1
            best_state = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items() if "lora_" in k or not k.startswith("backbone.")}
            best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    torch.save({"trainable_state": best_state, "head_state": best_head, "best_val_f1": best_val, "fold": fold}, ck_path)
    enc.load_state_dict(best_state, strict=False)
    enc.eval()

    # Export dense-interpolated 192d dual-view embeddings (normal + mirror) for all needed clips
    emb_dir.mkdir(parents=True, exist_ok=True)
    emb_map: dict[str, dict[str, torch.Tensor]] = {}
    t_exp = time.perf_counter()
    with torch.no_grad():
        for i, r in enumerate(all_needed_recs):
            gray_u8 = roi_cache[r["roi_key"]]
            stride = int(r.get("roi_stride", 1))
            t_len = int(r["n_frames"])
            t_roi = min(len(gray_u8), (t_len + stride - 1) // stride)
            gray_t = torch.from_numpy(gray_u8[:t_roi]).to(device=device, dtype=torch.float32) / 255.0
            pre = bool(r.get("roi_meta_prestrided", False))
            kp_t = (r["kp_in_crop"][:t_roi] if pre else r["kp_in_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
            km_t = (r["kp_mask"][:t_roi] if pre else r["kp_mask"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.bool)
            th_t = (r["theta_rad"][:t_roi] if pre else r["theta_rad"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
            det_t = r["box_detected"][:t_len:stride][:t_roi].to(device=device, dtype=torch.bool)
            tbox_t = (r["target_box_crop"][:t_roi] if pre else r["target_box_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
            nbox_t = (r["neighbor_boxes_crop"][:t_roi] if pre else r["neighbor_boxes_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
            anc = torch.arange(0, t_roi, device=device, dtype=torch.long)
            # Chunk anchor batch to cap VRAM
            e_n_list, e_m_list = [], []
            for st_a in range(0, anc.numel(), 32):
                sub_a = anc[st_a : st_a + 32]
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    fr_n, wr_n = build_v4_dual_roi_batch_gpu(gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, sub_a, out_size=126, mirror_lr=False)
                    fr_m, wr_m = build_v4_dual_roi_batch_gpu(gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, sub_a, out_size=126, mirror_lr=True)
                    en = enc(fr_n, wr_n).float()
                    em = enc(fr_m, wr_m).float()
                e_n_list.append(en)
                e_m_list.append(em)
            en_anc = torch.cat(e_n_list, dim=0)
            em_anc = torch.cat(e_m_list, dim=0)
            en_full = F.interpolate(en_anc.transpose(0, 1).unsqueeze(0), size=t_len, mode="linear", align_corners=False).squeeze(0).transpose(0, 1).half().cpu()
            em_full = F.interpolate(em_anc.transpose(0, 1).unsqueeze(0), size=t_len, mode="linear", align_corners=False).squeeze(0).transpose(0, 1).half().cpu()
            emb_map[r["sample_uid"]] = {"n": en_full, "m": em_full}
    torch.save(emb_map, emb_path)
    print(f"[R1 Stage1 f{fold}] best_val_3t_F1={best_val:.4f}, exported {len(emb_map)} clips in {time.perf_counter()-t_exp:.1f}s", flush=True)
    del enc, backbone, head
    torch.cuda.empty_cache()
    return {"fold": fold, "best_val_3t_f1": round(best_val, 4), "wall_s": round(time.perf_counter() - t_fold, 1)}


def _collate_temporal(batch_recs: list[dict[str, Any]], emb_map: dict[str, dict[str, torch.Tensor]], rng: np.random.Generator | None, is_train: bool, max_t: int = 256):
    feats_l, vis_l, mask_l, y_l, sw_l, sk_l = [], [], [], [], [], []
    lens = []
    for r in batch_recs:
        f = r["features_v4"].float().clone()
        e_pair = emb_map[r["sample_uid"]]
        mir = bool(is_train and rng is not None and rng.random() < 0.5)
        v = (e_pair["m"] if mir else e_pair["n"]).float().clone()
        m = r["box_detected"].bool().clone()
        t_len = min(f.shape[0], v.shape[0], m.shape[0])
        if is_train and rng is not None and t_len > max_t:
            st = int(rng.integers(0, t_len - max_t + 1))
            en = st + max_t
            f, v, m = f[st:en], v[st:en], m[st:en]
            t_len = max_t
        else:
            f, v, m = f[:t_len], v[:t_len], m[:t_len]
        if mir:
            f = _mirror_v4_tensor(f)
        if is_train and rng is not None and rng.random() < 0.65:
            f = f + torch.from_numpy(rng.normal(0.0, 0.01, size=f.shape).astype(np.float32)) * m.unsqueeze(-1).float()
        f[~m] = 0.0
        v[~m] = 0.0
        feats_l.append(f)
        vis_l.append(v)
        mask_l.append(m)
        y_l.append(int(r["label_4way"]))
        sw_l.append(2.5 if r["tags"].get("is_hard_case") else 1.0)
        sk_l.append(bool(r["static_known"]))
        lens.append(t_len)
    t_pad = max(lens)
    bsz = len(batch_recs)
    fp = torch.zeros((bsz, t_pad, 132), dtype=torch.float32)
    vp = torch.zeros((bsz, t_pad, 192), dtype=torch.float32)
    mp = torch.zeros((bsz, t_pad), dtype=torch.bool)
    for i, tl in enumerate(lens):
        fp[i, :tl] = feats_l[i]
        vp[i, :tl] = vis_l[i]
        mp[i, :tl] = mask_l[i]
    return fp, vp, mp, torch.tensor(y_l, dtype=torch.long), torch.tensor(sw_l, dtype=torch.float32), torch.tensor(sk_l, dtype=torch.bool), lens


def _build_temporal_arch(arch: str) -> nn.Module:
    if arch == "local_conformer_v4":
        return LocalConformerV4(input_dim=132, vis_dim=192, num_classes=4, d_model=160, num_heads=4, num_layers=3, window_size=64, dropout=0.25)
    return BiGRUConvV4(input_dim=132, vis_dim=192, num_classes=4, d_model=160, hidden_dim=128, num_layers=2, dropout=0.25)


def _eval_temporal(models: list[nn.Module], recs: list[dict[str, Any]], emb_maps: list[dict[str, dict[str, torch.Tensor]]], device: torch.device, amp_dtype: torch.dtype) -> list[dict[str, Any]]:
    out = []
    with torch.no_grad():
        for r in recs:
            if not r["static_known"]:
                continue
            f = r["features_v4"].float()
            m = r["box_detected"].bool()
            t_len = min(f.shape[0], m.shape[0], emb_maps[0][r["sample_uid"]]["n"].shape[0])
            f_t = f[:t_len].unsqueeze(0).to(device)
            m_t = m[:t_len].unsqueeze(0).to(device)
            p_acc = torch.zeros((t_len, 4), device=device, dtype=torch.float32)
            for mod, em in zip(models, emb_maps):
                ep = em[r["sample_uid"]]
                vn = ep["n"][:t_len].float().unsqueeze(0).to(device)
                vm = ep["m"][:t_len].float().unsqueeze(0).to(device)
                fm = _mirror_v4_tensor(f_t)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    pn = F.softmax(mod(f_t, vn, m_t)["logits"][0].float(), dim=-1)
                    pm = F.softmax(mod(fm, vm, m_t)["logits"][0].float(), dim=-1)
                p_acc += 0.5 * (pn + pm)
            p_np = (p_acc / len(models)).cpu().numpy()
            valid = m[:t_len].numpy()
            out.append(
                {
                    "sample_uid": r["sample_uid"],
                    "label_4way": int(r["label_4way"]),
                    "lighting": r["lighting"],
                    "tags": r["tags"],
                    "probs_frame": p_np[valid] if valid.any() else p_np[:1],
                }
            )
    return out


def _train_stage2_model(
    arch: str,
    fold: int,
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    emb_map: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype,
    epochs: int,
    out_dir: Path,
    *,
    teachers: list[nn.Module] | None = None,
    kd_weight: float = 0.0,
    seed_offset: int = 0,
) -> tuple[nn.Module, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_p = out_dir / "best.pt"
    if ck_p.exists():
        m = _build_temporal_arch(arch).to(device)
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model_state"])
        m.eval()
        return m, {"skipped": True, "best_val_3t_f1": ck.get("best_val_3t_f1")}

    _set_seed(2000 + fold * 17 + seed_offset)
    model = _build_temporal_arch(arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=2e-5)

    cnt = [max(1, sum(1 for r in train_recs if r["static_known"] and r["label_4way"] == c)) for c in range(4)]
    cw = torch.tensor([(sum(cnt) / (4.0 * c)) ** 0.45 for c in cnt], device=device, dtype=torch.float32)

    ws = np.array(_sample_weights(train_recs), dtype=np.float64)
    ws /= ws.sum()
    rng = np.random.default_rng(3000 + fold * 31 + seed_offset)
    bsz = 16
    best_f1 = -1.0
    best_state = None
    best_ep = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.choice(len(train_recs), size=len(train_recs), replace=True, p=ws)
        loss_sum, nb = 0.0, 0
        for st in range(0, len(order), bsz):
            b_recs = [train_recs[int(i)] for i in order[st : st + bsz]]
            fp, vp, mp, y, sw, sk, _ = _collate_temporal(b_recs, emb_map, rng, True)
            fp, vp, mp, y, sw, sk = fp.to(device), vp.to(device), mp.to(device), y.to(device), sw.to(device), sk.to(device)

            t_probs = None
            if teachers is not None and kd_weight > 0.0:
                with torch.no_grad():
                    tp_acc = torch.zeros((*mp.shape, 4), device=device, dtype=torch.float32)
                    for tc in teachers:
                        tc.eval()
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                            tp_acc += F.softmax(tc(fp, vp, mp)["logits"].float(), dim=-1)
                    t_probs = tp_acc / len(teachers)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(fp, vp, mp)
                loss = v4_joint_loss(
                    out["logits"], out["embed"], y, mp, sw,
                    class_weights=cw, static_known=sk,
                    teacher_probs=t_probs, kd_weight=kd_weight, kd_temp=2.0,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.detach().item())
            nb += 1
        sched.step()

        if ep % 3 == 0 or ep == epochs:
            model.eval()
            ev = evaluate_v4_predictions(_eval_temporal([model], val_recs, [emb_map], device, amp_dtype))
            mf1 = float(ev["frame_level"]["macro_3target"]["f1"] or 0.0)
            if mf1 >= best_f1:
                best_f1 = mf1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_ep = ep

    torch.save({"arch": arch, "fold": fold, "model_state": best_state, "best_val_3t_f1": best_f1, "best_epoch": best_ep}, ck_p)
    model.load_state_dict(best_state)
    model.eval()
    tag = "KD" if teachers is not None else arch
    print(f"[R1 Stage2 {tag} f{fold}] best_ep={best_ep}/{epochs} val_3t_F1={best_f1:.4f} t={time.perf_counter()-t0:.1f}s", flush=True)
    return model, {"arch": arch, "fold": fold, "best_epoch": best_ep, "best_val_3t_f1": round(best_f1, 4), "wall_s": round(time.perf_counter() - t0, 1)}


def main() -> None:
    t_all = time.perf_counter()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    emb_dir = RUN_ROOT / "vis_embs"
    s1_epochs = int(os.environ.get("R1_STAGE1_EPOCHS", "6"))
    s2_epochs = int(os.environ.get("R1_STAGE2_EPOCHS", "32"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"=== V4 Route 1 Multimodal Training on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ({amp_dtype}) ===", flush=True)

    meta_xz = WORK / "corpus_v4_meta_compact.pt.xz"
    meta_p = meta_xz if meta_xz.exists() else (WORK / "corpus_v4_meta.pt.gz")
    opener = lzma.open if str(meta_p).endswith(".xz") else gzip.open
    with opener(meta_p, "rb") as gf:
        records = torch.load(gf, map_location="cpu", weights_only=False)

    r1_all = [r for r in records if r["in_r1_train"]]
    val_ood_clean = [r for r in records if r["in_r1_val_ood"] and r["static_known"]]
    all_needed = r1_all + val_ood_clean

    # Preload unique ROIs into RAM once (fast ~3-5s on Colab NVMe, zero repeated disk I/O!)
    unique_keys = sorted({r["roi_key"] for r in all_needed})
    roi_cache = {k: _read_gray_mp4(ROI_DIR / f"{k}.mp4") for k in unique_keys}
    print(f"Preloaded {len(roi_cache)} ROIs into RAM in {time.perf_counter()-t_all:.1f}s", flush=True)

    s1_meta = []
    s2_meta = []
    emb_maps = []
    teacher_models_by_fold: list[list[nn.Module]] = []
    student_models: list[nn.Module] = []

    for f in range(3):
        tr = [r for r in r1_all if r["r1_fold"] != f]
        va = [r for r in r1_all if r["r1_fold"] == f]
        _write_status({"stage": f"r1_stage1_fold_{f}", "done": False})
        s1_meta.append(_train_stage1_fold(f, tr, va, all_needed, roi_cache, device, amp_dtype, s1_epochs, emb_dir))
        em = torch.load(emb_dir / f"vis_emb_v4_fold_{f}.pt", map_location="cpu", weights_only=False)
        emb_maps.append(em)

        _write_status({"stage": f"r1_stage2_fold_{f}", "done": False})
        m_gru, info_g = _train_stage2_model("bigru_conv_v4", f, tr, va, em, device, amp_dtype, s2_epochs, RUN_ROOT / "teachers" / f"fold_{f}" / "bigru_conv_v4")
        m_conf, info_c = _train_stage2_model("local_conformer_v4", f, tr, va, em, device, amp_dtype, s2_epochs, RUN_ROOT / "teachers" / f"fold_{f}" / "local_conformer_v4")
        s2_meta.extend([info_g, info_c])
        teacher_models_by_fold.append([m_gru, m_conf])

    # Benchmark GPU latency: single BiGRUConvV4 vs 2-arch ensemble
    with torch.no_grad():
        df_b = torch.randn((1, 100, 132), device=device)
        dv_b = torch.randn((1, 100, 192), device=device)
        dm_b = torch.ones((1, 100), device=device, dtype=torch.bool)
        for _ in range(10):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _ = teacher_models_by_fold[0][0](df_b, dv_b, dm_b)
                _ = teacher_models_by_fold[0][1](df_b, dv_b, dm_b)
        torch.cuda.synchronize()
        t_s = time.perf_counter()
        for _ in range(100):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _ = teacher_models_by_fold[0][0](df_b, dv_b, dm_b)
        torch.cuda.synchronize()
        single_ms = (time.perf_counter() - t_s) * 10.0
        t_e = time.perf_counter()
        for _ in range(100):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _ = teacher_models_by_fold[0][0](df_b, dv_b, dm_b)
                _ = teacher_models_by_fold[0][1](df_b, dv_b, dm_b)
        torch.cuda.synchronize()
        ens_ms = (time.perf_counter() - t_e) * 10.0
    overhead_pct = round(100.0 * (ens_ms - single_ms) / max(single_ms, 1e-4), 2)
    do_kd = overhead_pct >= 15.0

    kd_meta = []
    if do_kd:
        for f in range(3):
            tr = [r for r in r1_all if r["r1_fold"] != f]
            va = [r for r in r1_all if r["r1_fold"] == f]
            _write_status({"stage": f"r1_kd_fold_{f}", "done": False})
            ms, info_k = _train_stage2_model(
                "bigru_conv_v4", f, tr, va, emb_maps[f], device, amp_dtype, s2_epochs,
                RUN_ROOT / "kd_student" / f"fold_{f}" / "bigru_conv_v4",
                teachers=teacher_models_by_fold[f], kd_weight=0.35, seed_offset=777,
            )
            student_models.append(ms)
            kd_meta.append(info_k)

    # Evaluations:
    # 1. Zero-leakage Val-OOD-Clean (3,066 unseen 20261203 Hikrobot bright/dark clips)
    all_teachers_flat = [m for pair in teacher_models_by_fold for m in pair]
    all_t_embs_flat = [em for em in emb_maps for _ in range(2)]
    ev_ood_ens = evaluate_v4_predictions(_eval_temporal(all_teachers_flat, val_ood_clean, all_t_embs_flat, device, amp_dtype))
    ev_ood_gru = evaluate_v4_predictions(_eval_temporal([p[0] for p in teacher_models_by_fold], val_ood_clean, emb_maps, device, amp_dtype))
    ev_ood_conf = evaluate_v4_predictions(_eval_temporal([p[1] for p in teacher_models_by_fold], val_ood_clean, emb_maps, device, amp_dtype))
    ev_ood_kd = evaluate_v4_predictions(_eval_temporal(student_models, val_ood_clean, emb_maps, device, amp_dtype)) if student_models else None

    # 2. Strict Out-Of-Fold eval on Val-Total-OOD (head-to-head comparison vs Route 2!)
    val_total_ood = [r for r in records if r["in_r2_val_ood"] and r["static_known"]]
    oof_ens_recs, oof_kd_recs = [], []
    for f in range(3):
        sub = [r for r in val_total_ood if r["r1_fold"] == f]
        oof_ens_recs.extend(_eval_temporal(teacher_models_by_fold[f], sub, [emb_maps[f], emb_maps[f]], device, amp_dtype))
        if student_models:
            oof_kd_recs.extend(_eval_temporal([student_models[f]], sub, [emb_maps[f]], device, amp_dtype))
    ev_tot_ens = evaluate_v4_predictions(oof_ens_recs)
    ev_tot_kd = evaluate_v4_predictions(oof_kd_recs) if oof_kd_recs else None

    summary = {
        "route": "route1_multimodal",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "amp_dtype": str(amp_dtype),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "stage1": s1_meta,
        "stage2": s2_meta,
        "kd": kd_meta,
        "latency": {
            "single_bigru_ms_per_100f": round(single_ms, 3),
            "ens2_ms_per_100f": round(ens_ms, 3),
            "ens2_overhead_pct": overhead_pct,
            "distillation_triggered": do_kd,
        },
        "val_ood_clean": {
            "bigru_conv_v4": ev_ood_gru,
            "local_conformer_v4": ev_ood_conf,
            "ens2_v4": ev_ood_ens,
            "student_kd_v4": ev_ood_kd,
        },
        "val_total_ood_strict_oof": {
            "ens2_v4": ev_tot_ens,
            "student_kd_v4": ev_tot_kd,
        },
    }
    (RUN_ROOT / "summary_v4_route1.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_status({"stage": "complete", "done": True, "error": None, "summary_path": str(RUN_ROOT / "summary_v4_route1.json")})
    print("ROUTE1_COMPLETE", json.dumps(summary["val_ood_clean"]["ens2_v4"]["clip_level"]["macro_3target"]), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        _write_status({"stage": "error", "done": True, "error": f"{type(exc).__name__}: {exc}"})
        raise
