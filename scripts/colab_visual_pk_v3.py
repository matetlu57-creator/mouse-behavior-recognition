"""Resumable Colab GPU Stage-1 visual feature PK (DINOv2-Small-Reg4+Diff vs ConvNeXt-LoRA) & extractor."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

WORK_DIR = Path("/content/work")
REPO_DIR = WORK_DIR / "repo"
ROI_DIR = WORK_DIR / "roi_mp4"
CACHE_PATH = WORK_DIR / "dataset_cache_v3_all2410.pt"
FOLDS_PATH = REPO_DIR / "configs" / "experiments_total_2745_v3" / "folds_5group.json"
DINO_POOL_CACHE = WORK_DIR / "dino_pooled_all2410.pt"


def _read_gray_video(path: Path, expected_t: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
            frames.append(g)
    finally:
        cap.release()
    if not frames:
        return np.zeros((expected_t, 160, 160), dtype=np.uint8)
    arr = np.stack(frames, axis=0)
    if arr.shape[0] < expected_t:
        pad = np.repeat(arr[-1:], expected_t - arr.shape[0], axis=0)
        arr = np.concatenate([arr, pad], axis=0)
    return arr[:expected_t]


def _load_dinov2_backbone(device: torch.device) -> tuple[nn.Module, str]:
    try:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", trust_repo=True)
        return model.to(device).eval(), "hub"
    except Exception:
        import timm

        model = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=140)
        return model.to(device).eval(), "timm"


@torch.no_grad()
def _extract_dino_features_for_backbone(
    backbone: nn.Module, kind: str, img_1ch: Tensor
) -> tuple[Tensor, Tensor]:
    img3 = (img_1ch.clamp(-3.0, 3.0) * 0.22 + 0.45).clamp(0.0, 1.0).repeat(1, 3, 1, 1)
    mean = img3.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = img3.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    inp = (img3 - mean) / std
    if kind == "hub":
        out = backbone.forward_features(inp)
        return out["x_norm_clstoken"], out["x_norm_patchtokens"]
    tokens = backbone.forward_features(inp)
    cls_tok = tokens[:, 0]
    patch_tok = tokens[:, 5:]  # skip cls + 4 reg tokens in timm dinov2-reg4
    return cls_tok, patch_tok


def _ensure_dino_pooled_cache(samples: list[dict], device: torch.device, t0: float, max_s: float) -> bool:
    """Incrementally cache frozen DINOv2 zone tokens for all 2,410 clips (orig & mirror)."""
    from mouse_behavior.features_v3 import build_anchor_roi_batch_gpu
    from mouse_behavior.models.v3 import pool_dinov2_zone_tokens

    if DINO_POOL_CACHE.is_file():
        return True
    part_path = WORK_DIR / "dino_pooled_partial.pt"
    done_map: dict[str, dict[str, Tensor]] = torch.load(part_path, weights_only=False) if part_path.is_file() else {}
    if len(done_map) >= len(samples):
        torch.save(done_map, DINO_POOL_CACHE)
        part_path.unlink(missing_ok=True)
        return True

    backbone, kind = _load_dinov2_backbone(device)
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
        else torch.float16
    )

    for idx, s in enumerate(samples):
        sid = s["sample_id"]
        if sid in done_map:
            continue
        t_len = int(s["features"].shape[1])
        anchors_np = np.arange(0, t_len, 2, dtype=np.int64)
        anchors_t = torch.from_numpy(anchors_np).to(device)
        gray_np = _read_gray_video(ROI_DIR / s["roi_relpaths"][0], t_len)
        gray_t = torch.from_numpy(gray_np).to(device=device, dtype=torch.float32) / 255.0
        kp_t = s["crop_kp"][0].to(device=device, dtype=torch.float32)
        pm_t = s["crop_pm"][0].to(device=device, dtype=torch.bool)
        th_t = s["crop_theta"][0].to(device=device, dtype=torch.float32)
        ob_t = s["observation_mask"][0].to(device=device, dtype=torch.bool)

        rec_out = {}
        for view_key, mir in (("orig", False), ("mirror", True)):
            roi = build_anchor_roi_batch_gpu(
                gray_t, kp_t, pm_t, th_t, ob_t, anchors_t, fov_scale_ratio=3.3 / 4.6, out_size=140, mirror_lr=mir
            )
            pooled_chunks = []
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                for st in range(0, roi.shape[0], 128):
                    sub = roi[st : st + 128]
                    cls_tok, patch_tok = _extract_dino_features_for_backbone(backbone, kind, sub[:, 0:1])
                    pooled_chunks.append(pool_dinov2_zone_tokens(patch_tok, cls_tok, sub[:, 3:4]).to(torch.float16).cpu())
            rec_out[view_key] = torch.cat(pooled_chunks, dim=0) if pooled_chunks else torch.zeros((0, 1536), dtype=torch.float16)
        done_map[sid] = rec_out

        if (len(done_map) % 400 == 0) or ((time.perf_counter() - t0) >= max_s and len(done_map) < len(samples)):
            torch.save(done_map, part_path)
            print(f"[dino_cache] cached {len(done_map)}/{len(samples)} clips ({time.perf_counter()-t0:.1f}s)", flush=True)
            if (time.perf_counter() - t0) >= max_s:
                return False

    torch.save(done_map, DINO_POOL_CACHE)
    part_path.unlink(missing_ok=True)
    print(f"[dino_cache] completed all {len(done_map)} clips ({time.perf_counter()-t0:.1f}s)", flush=True)
    return True


class _Stage1VisualHead(nn.Module):
    def __init__(self, encoder: nn.Module, cand: str, out_dim: int = 128) -> None:
        super().__init__()
        self.encoder = encoder
        self.cand = cand
        self.temporal_mix = nn.Conv1d(out_dim, out_dim, kernel_size=5, padding=2, groups=4)
        self.norm = nn.LayerNorm(out_dim)
        self.head_bin = nn.Linear(out_dim, 2)
        self.head_aux10 = nn.Linear(out_dim, 10)

    def encode_seq(self, roi_or_cached: Tensor, diff_mask: Tensor | None = None) -> Tensor:
        """``[K, ...]`` -> ``[K, 128]``."""
        if self.cand == "dinov2":
            assert diff_mask is not None
            return self.encoder.encode_from_cached(roi_or_cached, diff_mask)
        return self.encoder(roi_or_cached)

    def forward_clip_seq(self, seq_emb: Tensor, obs_anchor: Tensor) -> dict[str, Tensor]:
        """``seq_emb``: ``[1, K, 128]``, ``obs_anchor``: ``[1, K]``."""
        mf = obs_anchor.unsqueeze(-1).to(seq_emb.dtype)
        h = self.norm(seq_emb + F.gelu(self.temporal_mix(seq_emb.transpose(1, 2)).transpose(1, 2))) * mf
        return {"emb": h, "logits": self.head_bin(h) * mf, "aux10": self.head_aux10(h) * mf}


def main() -> None:
    cand = os.environ.get("VIS_CANDIDATE", "dinov2").strip().lower()
    fold_id = int(os.environ.get("FOLD_ID", "0"))
    max_epochs = int(os.environ.get("STAGE1_EPOCHS", "10"))
    slice_max_s = float(os.environ.get("SLICE_MAX_SECONDS", "105"))
    t0 = time.perf_counter()

    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    from mouse_behavior.data import read_json
    from mouse_behavior.features_v3 import build_anchor_roi_batch_gpu, compute_train_overlap_weights
    from mouse_behavior.losses_v3 import masked_asl_bce_loss, masked_aux_10class_loss, masked_soft_dice_loss
    from mouse_behavior.models.v3 import ConvNeXtLoRAEncoder, DINOv2MaskDiffEncoder

    assert cand in {"dinov2", "convnext"}, f"Unsupported VIS_CANDIDATE={cand}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42 + fold_id)
    random.seed(42 + fold_id)
    np.random.seed(42 + fold_id)

    cache = torch.load(CACHE_PATH, weights_only=False)
    all_samples = cache["all_samples"]
    folds = read_json(FOLDS_PATH)
    fold_key = f"fold_{fold_id}"
    val_sessions = set(folds[fold_key])

    if cand == "dinov2":
        ready = _ensure_dino_pooled_cache(all_samples, device, t0, slice_max_s)
        if not ready:
            print(json.dumps({"status": "continue", "phase": "dino_cache", "candidate": cand, "fold": fold_id}), flush=True)
            return
        dino_map = torch.load(DINO_POOL_CACHE, weights_only=False)
        img_sz = 140
        enc = DINOv2MaskDiffEncoder(dinov2_backbone=None, dino_dim=384, diff_out_dim=64, out_dim=128, dropout=0.25)
    else:
        dino_map = None
        img_sz = 128
        enc = ConvNeXtLoRAEncoder(out_dim=128, lora_r=8, pretrained=True, dropout=0.25)

    out_emb_path = WORK_DIR / f"vis_emb_{cand}_{fold_key}.pt"
    ckpt_path = WORK_DIR / f"stage1_{cand}_{fold_key}.pt"
    resume_path = WORK_DIR / f"resume_stage1_{cand}_{fold_key}.pt"
    if out_emb_path.is_file() and ckpt_path.is_file():
        print(json.dumps({"status": "done", "skipped": True, "candidate": cand, "fold": fold_id, "vis_path": str(out_emb_path)}), flush=True)
        return

    train_samples = [dict(s) for s in all_samples if s["session_id"] not in val_sessions]
    val_samples = [dict(s) for s in all_samples if s["session_id"] in val_sessions]
    assert not ({s["session_id"] for s in train_samples} & {s["session_id"] for s in val_samples})
    compute_train_overlap_weights(train_samples)

    net = _Stage1VisualHead(enc, cand=cand, out_dim=128).to(device)
    trainable = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=4e-4 if cand == "convnext" else 1e-3, weight_decay=5e-4)
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    start_ep = 0
    best_val_loss = float("inf")
    if resume_path.is_file():
        st = torch.load(resume_path, map_location=device, weights_only=False)
        net.load_state_dict(st["model"])
        optimizer.load_state_dict(st["opt"])
        start_ep = int(st["epoch"])
        best_val_loss = float(st["best_val_loss"])
        print(f"[stage1/{cand}/{fold_key}] resumed ep {start_ep}/{max_epochs}", flush=True)

    # Multi-frame sub-clip training on stride-2 anchors (zero leakage: train_samples ONLY)
    for ep in range(start_ep, max_epochs):
        ep_t0 = time.perf_counter()
        net.train(True)
        order = list(range(len(train_samples)))
        random.shuffle(order)

        # Accumulate ~12 clips per optimizer step (sub-clips up to 16 anchors = 32 frames)
        accum_steps = 12
        optimizer.zero_grad(set_to_none=True)
        ep_loss, ep_cnt = 0.0, 0
        for step_i, idx_s in enumerate(order):
            s = train_samples[idx_s]
            t_len = int(s["features"].shape[1])
            anchors_all = np.arange(0, t_len, 2, dtype=np.int64)
            if anchors_all.size > 16:
                st_a = int(random.randint(0, int(anchors_all.size) - 16))
                anchors_sub = anchors_all[st_a : st_a + 16]
                a_slice = slice(st_a, st_a + 16)
            else:
                anchors_sub = anchors_all
                a_slice = slice(0, int(anchors_all.size))

            mir = random.random() < 0.5
            blur_ds = random.uniform(0.55, 0.85) if random.random() < 0.35 else None
            noise_v = 0.025 if random.random() < 0.4 else 0.0

            gray_np = _read_gray_video(ROI_DIR / s["roi_relpaths"][0], t_len)
            gray_t = torch.from_numpy(gray_np).to(device=device, dtype=torch.float32) / 255.0
            kp_t = s["crop_kp"][0].to(device=device, dtype=torch.float32)
            pm_t = s["crop_pm"][0].to(device=device, dtype=torch.bool)
            th_t = s["crop_theta"][0].to(device=device, dtype=torch.float32)
            ob_t = s["observation_mask"][0].to(device=device, dtype=torch.bool)
            anch_t = torch.from_numpy(anchors_sub).to(device)

            roi_4ch = build_anchor_roi_batch_gpu(
                gray_t,
                kp_t,
                pm_t,
                th_t,
                ob_t,
                anch_t,
                fov_scale_ratio=3.3 / 4.6,
                out_size=img_sz,
                blur_downscale=blur_ds,
                noise_std=noise_v,
                mirror_lr=mir,
            )
            # Mild background dimming outside target_mask (blocks cage-bedding memorization)
            if random.random() < 0.5:
                bg_scale = random.uniform(0.35, 0.70)
                mask_w = roi_4ch[:, 3:4]
                roi_4ch[:, 0:1] = roi_4ch[:, 0:1] * (bg_scale + (1.0 - bg_scale) * mask_w)

            ft_a = s["frame_targets"][0, anchors_sub].to(device)[None]  # [1, K, 2]
            fk_a = s["frame_known"][0, anchors_sub].to(device)[None]
            fw_a = s["frame_weight"][0, anchors_sub].to(device)[None]
            ob_a = ob_t[anchors_sub][None]
            sb_id = int(s.get("source_behavior_idx", -1))
            aux10_y = torch.where(ob_a, sb_id, -1).long()

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                if cand == "dinov2":
                    view_k = "mirror" if mir else "orig"
                    cached_dino = dino_map[s["sample_id"]][view_k][a_slice].to(device=device, dtype=torch.float32)
                    emb = net.encode_seq(cached_dino, roi_4ch[:, 1:4])
                else:
                    emb = net.encode_seq(roi_4ch)
                out = net.forward_clip_seq(emb[None], ob_a)
                l_bce, w_c = masked_asl_bce_loss(out["logits"], ft_a, fk_a, sample_weight=fw_a, gamma_neg=1.5, clip=0.03)
                l_dice = masked_soft_dice_loss(out["logits"], ft_a, fk_a, sample_weight=fw_a)
                l_aux = masked_aux_10class_loss(out["aux10"], aux10_y, ob_a) if sb_id >= 0 else l_bce * 0.0
                loss = (l_bce + 0.25 * l_dice + 0.30 * l_aux) / accum_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            ep_loss += float(loss.detach()) * accum_steps
            ep_cnt += 1

            if ((step_i + 1) % accum_steps == 0) or (step_i + 1 == len(order)):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        # Quick val check
        net.eval()
        val_l, val_n = 0.0, 0
        with torch.no_grad():
            for vs in val_samples[::2]:
                t_len = int(vs["features"].shape[1])
                anchors_sub = np.arange(0, t_len, 2, dtype=np.int64)
                gray_np = _read_gray_video(ROI_DIR / vs["roi_relpaths"][0], t_len)
                gray_t = torch.from_numpy(gray_np).to(device=device, dtype=torch.float32) / 255.0
                kp_t = vs["crop_kp"][0].to(device=device, dtype=torch.float32)
                pm_t = vs["crop_pm"][0].to(device=device, dtype=torch.bool)
                th_t = vs["crop_theta"][0].to(device=device, dtype=torch.float32)
                ob_t = vs["observation_mask"][0].to(device=device, dtype=torch.bool)
                anch_t = torch.from_numpy(anchors_sub).to(device)
                roi_4ch = build_anchor_roi_batch_gpu(gray_t, kp_t, pm_t, th_t, ob_t, anch_t, fov_scale_ratio=3.3 / 4.6, out_size=img_sz, mirror_lr=False)
                ft_a = vs["frame_targets"][0, anchors_sub].to(device)[None]
                fk_a = vs["frame_known"][0, anchors_sub].to(device)[None]
                ob_a = ob_t[anchors_sub][None]
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    if cand == "dinov2":
                        cached_dino = dino_map[vs["sample_id"]]["orig"].to(device=device, dtype=torch.float32)
                        emb = net.encode_seq(cached_dino, roi_4ch[:, 1:4])
                    else:
                        emb = net.encode_seq(roi_4ch)
                    out = net.forward_clip_seq(emb[None], ob_a)
                    vl, _ = masked_asl_bce_loss(out["logits"], ft_a, fk_a, gamma_neg=1.5, clip=0.03)
                val_l += float(vl)
                val_n += 1
        mean_vl = val_l / max(1, val_n)
        if mean_vl < best_val_loss:
            best_val_loss = mean_vl
            torch.save({"model": net.state_dict(), "candidate": cand, "fold": fold_key, "epoch": ep + 1, "val_loss": mean_vl}, ckpt_path)
        torch.save({"model": net.state_dict(), "opt": optimizer.state_dict(), "epoch": ep + 1, "best_val_loss": best_val_loss}, resume_path)
        print(f"[stage1/{cand}/{fold_key}] ep={ep+1}/{max_epochs} tr={ep_loss/max(1,ep_cnt):.4f} val={mean_vl:.4f} ({time.perf_counter()-ep_t0:.1f}s)", flush=True)
        if (time.perf_counter() - t0) >= slice_max_s:
            print(json.dumps({"status": "continue", "phase": "stage1_train", "candidate": cand, "fold": fold_id, "epoch": ep + 1}), flush=True)
            return

    # Extract full-dataset 30-FPS interpolated [1, T, 128] visual embeddings from best Stage-1 checkpoint
    best_st = torch.load(ckpt_path, map_location=device, weights_only=False)
    if best_val_loss == float("inf"):
        best_val_loss = float(best_st.get("val_loss", 0.0))
    net.load_state_dict(best_st["model"])
    net.eval()
    vis_export = {}
    with torch.no_grad():
        for s in all_samples:
            t_len = int(s["features"].shape[1])
            anchors_all = np.arange(0, t_len, 2, dtype=np.int64)
            gray_np = _read_gray_video(ROI_DIR / s["roi_relpaths"][0], t_len)
            gray_t = torch.from_numpy(gray_np).to(device=device, dtype=torch.float32) / 255.0
            kp_t = s["crop_kp"][0].to(device=device, dtype=torch.float32)
            pm_t = s["crop_pm"][0].to(device=device, dtype=torch.bool)
            th_t = s["crop_theta"][0].to(device=device, dtype=torch.float32)
            ob_t = s["observation_mask"][0].to(device=device, dtype=torch.bool)
            anch_t = torch.from_numpy(anchors_all).to(device)
            pair = {}
            for key_name, mir in (("emb", False), ("emb_mirror", True)):
                roi_4ch = build_anchor_roi_batch_gpu(gray_t, kp_t, pm_t, th_t, ob_t, anch_t, fov_scale_ratio=3.3 / 4.6, out_size=img_sz, mirror_lr=mir)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    if cand == "dinov2":
                        view_k = "mirror" if mir else "orig"
                        cached_dino = dino_map[s["sample_id"]][view_k].to(device=device, dtype=torch.float32)
                        emb_a = net.encode_seq(cached_dino, roi_4ch[:, 1:4])
                    else:
                        emb_a = net.encode_seq(roi_4ch)
                    seq_a = net.forward_clip_seq(emb_a[None], ob_t[anchors_all][None])["emb"]  # [1, K, 128]
                # Interpolate stride-2 anchors smoothly back to full 30-FPS [1, T, 128]
                if seq_a.shape[1] == t_len:
                    full_seq = seq_a
                elif seq_a.shape[1] > 1:
                    full_seq = F.interpolate(
                        seq_a.transpose(1, 2).float(), size=t_len, mode="linear", align_corners=True
                    ).transpose(1, 2)
                else:
                    full_seq = seq_a.repeat(1, t_len, 1).float()
                full_seq = full_seq * ob_t[None, :, None].to(full_seq.dtype)
                pair[key_name] = full_seq.to(torch.float16).cpu()
            vis_export[s["sample_id"]] = pair

    torch.save(vis_export, out_emb_path)
    resume_path.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "status": "done",
                "candidate": cand,
                "fold": fold_id,
                "vis_path": str(out_emb_path),
                "clips": len(vis_export),
                "best_val_loss": round(best_val_loss, 5),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
