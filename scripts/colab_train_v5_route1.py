"""Colab V5 Route 1: Unified Multimodal Training with Strict Zero-Leakage Isolation & Nested-OOF Calibration.

Pipeline:
  1. Deduplicate TOTAL + HEUR2 (`deduplicate_unified_records`), enrich V5 hard-case tags (`enrich_v5_hard_case_tags`),
     assign strict session-disjoint 3-fold splits (`assign_v5_isolated_splits`), and assert zero leakage (`verify_zero_leakage`).
  2. For each fold f in {0, 1, 2}:
     - Partition strictly via `get_v5_fold_partitions(records, f, use_inner_es_val=True)` into:
       * `train`: strictly folds != f excluding inner ES sessions
       * `es_val`: 2-3 inner sessions carved from folds != f for early stopping ONLY
       * `test`: sealed outer fold f (NEVER touched by training, photometric stats, oversampling, early stopping, or calibration!)
     - Fit photometric stats (`fit_train_domain_photometric_stats`) strictly on `train` ONLY.
     - Stage 1: Train `DINOv2DualViewEncoder` (LoRA r=8, last 2 blocks) on `train` with `compute_v5_hard_case_weights`
       and calibrated `sample_v5_photometric_params` (strong Bright->Dark IR synthesis on bright hard cases, cross-camera rand).
     - Stage 1 Embedding Export:
       * `es_val` & `test`: export ONLY clean un-augmented normal ("n") + clean LR mirror ("m", for deterministic TTA).
       * `train`: export "n" + "m", PLUS domain-transferred `dark_synth` views ("ds" + "dsm") for scarce hard-case clips
         (`cage_edge_rearing`, `static_head_turn`, `wall_hug_non_rearing`, `slow_other`) strictly inside `train`!
     - Stage 2: Train `BiGRUConvV4` + `LocalConformerV4` -> 4-way KL KD `student_kd_v5` on `train` using
       `apply_consistent_v5_multimodal_aug` (temporal speed warp + exact mirror + dark_synth view mixing) + hard-case loss weights + SupCon.
     - Predict strictly on sealed outer `test` fold (`v5_fold == f`) using clean "n" + "m" TTA; cache per-fold OOF fp16 `.pt`.
  3. Stitch outer OOF predictions across all folds, fit strictly nested-OOF calibration (`fit_nested_oof_calibration`),
     report raw & calibrated metrics across Unified-All, V4 Val-OOD-Clean (`20261203` bright/dark), and V4 Val-Total-OOD,
     save fp16 OOF predictions for `colab_eval_v5_fusion.py`, cast deploy checkpoints to FP16, and pack deploy zip.
"""
from __future__ import annotations

import argparse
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


def _extract_photometric_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "gamma_val": float(params.get("gamma_val", 1.0)),
        "brightness_shift": float(params.get("brightness_shift", 0.0)),
        "contrast_scale": float(params.get("contrast_scale", 1.0)),
        "blur_downscale": params.get("blur_downscale", None),
        "noise_std": float(params.get("noise_std", 0.0)),
    }


def _is_scarce_hard_case(rec: dict[str, Any]) -> bool:
    tags = rec.get("tags") or {}
    return bool(
        tags.get("is_cage_edge_rearing")
        or tags.get("is_static_head_turn")
        or tags.get("is_wall_hug_non_rearing")
        or tags.get("is_slow_other")
    )


def _slice_roi_tensors(
    rec: dict[str, Any],
    gray_u8: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    stride = int(rec.get("roi_stride", 1))
    t_len = int(rec["n_frames"])
    t_roi = min(len(gray_u8), (t_len + stride - 1) // stride)
    gray_t = torch.from_numpy(gray_u8[:t_roi]).to(device=device, dtype=torch.float32) / 255.0
    pre = bool(rec.get("roi_meta_prestrided", False))
    kp_t = (rec["kp_in_crop"][:t_roi] if pre else rec["kp_in_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
    km_t = (rec["kp_mask"][:t_roi] if pre else rec["kp_mask"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.bool)
    th_t = (rec["theta_rad"][:t_roi] if pre else rec["theta_rad"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
    det_t = rec["box_detected"][:t_len:stride][:t_roi].to(device=device, dtype=torch.bool)
    tbox_t = (rec["target_box_crop"][:t_roi] if pre else rec["target_box_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
    nbox_t = (rec["neighbor_boxes_crop"][:t_roi] if pre else rec["neighbor_boxes_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
    return gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, t_len, t_roi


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


def _train_stage1_fold(
    fold: int,
    train_recs: list[dict[str, Any]],
    es_val_recs: list[dict[str, Any]],
    test_recs: list[dict[str, Any]],
    roi_cache: dict[str, np.ndarray],
    train_stats: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype,
    epochs: int,
    steps_per_ep: int,
    run_root: Path,
    emb_dir: Path,
) -> dict[str, Any]:
    import timm
    from mouse_behavior.features_v4 import build_v4_dual_roi_batch_gpu
    from mouse_behavior.models.v4_multimodal import DINOv2DualViewEncoder
    from mouse_behavior.v5_splits_and_aug import (
        compute_v5_hard_case_weights,
        sample_v5_photometric_params,
    )

    st1_dir = run_root / "stage1"
    st1_dir.mkdir(parents=True, exist_ok=True)
    ck_path = st1_dir / f"stage1_dinov2_v5_fold_{fold}.pt"
    emb_path = emb_dir / f"vis_emb_v5_fold_{fold}.pt"

    if ck_path.exists() and emb_path.exists():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        print(f"[V5 R1 Stage1 fold {fold}] cached, skipping", flush=True)
        return {"fold": fold, "skipped": True, "best_es_val_3t_f1": ck.get("best_es_val_3t_f1")}

    _set_seed(1100 + fold)
    backbone = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=126)
    enc = DINOv2DualViewEncoder(
        dinov2_backbone=backbone, dino_dim=384, out_dim=192, lora_r=8, lora_last_n_blocks=2
    )
    head = nn.Linear(192, 4)
    enc.to(device)
    head.to(device)

    trainable_params = [p for p in enc.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(trainable_params, lr=2.5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=2e-5)

    # Class weights & hard-case sampling strictly from train_recs ONLY
    cnt = [max(1, sum(1 for r in train_recs if r["static_known"] and r["label_4way"] == c)) for c in range(4)]
    cw = torch.tensor([(sum(cnt) / (4.0 * c)) ** 0.5 for c in cnt], device=device, dtype=torch.float32)
    sample_probs, loss_weights = compute_v5_hard_case_weights(train_recs)

    rng = np.random.default_rng(2100 + fold)
    best_val = -1.0
    best_state = None
    best_head = None
    t_fold = time.perf_counter()

    eff_steps = min(len(train_recs), max(1, steps_per_ep))
    k_anchors = 12
    accum = 4

    for ep in range(1, epochs + 1):
        enc.train()
        head.train()
        idxs = rng.choice(len(train_recs), size=eff_steps, replace=True, p=sample_probs)
        loss_sum = 0.0
        opt.zero_grad(set_to_none=True)

        for si, ri in enumerate(idxs):
            r = train_recs[int(ri)]
            gray_u8 = roi_cache[r["roi_key"]]
            gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, _, _ = _slice_roi_tensors(r, gray_u8, device)
            det_idx = np.flatnonzero(det_t.cpu().numpy())
            if det_idx.size == 0:
                continue
            if det_idx.size > k_anchors:
                sel = np.linspace(0, det_idx.size - 1, k_anchors).round().astype(np.int64)
                anc = torch.from_numpy(det_idx[sel]).to(device=device, dtype=torch.long)
            else:
                anc = torch.from_numpy(det_idx).to(device=device, dtype=torch.long)

            mir = bool(rng.random() < 0.5)
            p_aug = sample_v5_photometric_params(r, train_stats, rng)
            p_kw = _extract_photometric_kwargs(p_aug)
            sw = float(loss_weights[int(ri)])

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                fr, wr = build_v4_dual_roi_batch_gpu(
                    gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, anc,
                    out_size=126, mirror_lr=mir, **p_kw,
                )
                emb = enc(fr, wr)
                lg = head(emb.mean(dim=0, keepdim=True))
                y = torch.tensor([int(r["label_4way"])], device=device, dtype=torch.long)
                if r["static_known"]:
                    loss = F.cross_entropy(lg, y, weight=cw, label_smoothing=0.04) * sw
                else:
                    loss = (
                        F.binary_cross_entropy_with_logits(
                            lg[:, :2], torch.zeros((1, 2), device=device, dtype=lg.dtype)
                        )
                        * 0.6
                    )
                (loss / accum).backward()

            loss_sum += float(loss.detach().item())
            if (si + 1) % accum == 0 or (si + 1) == len(idxs):
                torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()

        # Early-stopping validation strictly on CLEAN inner es_val_recs (NEVER touches outer test_recs!)
        enc.eval()
        head.eval()
        val_preds, val_ys = [], []
        with torch.no_grad():
            for r in es_val_recs:
                if not r["static_known"]:
                    continue
                gray_u8 = roi_cache[r["roi_key"]]
                gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, _, _ = _slice_roi_tensors(r, gray_u8, device)
                det_idx = np.flatnonzero(det_t.cpu().numpy())
                if det_idx.size == 0:
                    continue
                sel = np.linspace(0, det_idx.size - 1, min(10, det_idx.size)).round().astype(np.int64)
                anc = torch.from_numpy(det_idx[sel]).to(device=device, dtype=torch.long)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    fr, wr = build_v4_dual_roi_batch_gpu(
                        gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, anc, out_size=126
                    )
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
        print(
            f"[V5 R1 Stage1 f{fold}] ep {ep}/{epochs} loss={loss_sum/max(len(idxs),1):.4f} "
            f"es_val_3t_F1={m_f1:.4f} (G={f1s[0]:.3f} R={f1s[1]:.3f} S={f1s[2]:.3f}) "
            f"t={time.perf_counter()-t_fold:.1f}s",
            flush=True,
        )
        if m_f1 >= best_val:
            best_val = m_f1
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in enc.state_dict().items()
                if "lora_" in k or not k.startswith("backbone.")
            }
            best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    torch.save(
        {
            "trainable_state": best_state,
            "head_state": best_head,
            "best_es_val_3t_f1": round(best_val, 4),
            "fold": fold,
            "has_empirical_dark": bool(train_stats.get("has_empirical_dark", False)),
            "train_sessions": list(train_stats.get("train_sessions", [])),
        },
        ck_path,
    )
    enc.load_state_dict(best_state, strict=False)
    enc.eval()

    # Export dense-interpolated 192d dual-view embeddings:
    #   - es_val_recs & test_recs: ONLY clean "n" + clean LR mirror "m" (ZERO synthetic aug!)
    #   - train_recs: "n" + "m", PLUS "ds" / "dsm" domain-shifted hard-case views ONLY for scarce hard cases!
    train_uid_set = {r["sample_uid"] for r in train_recs}
    eval_uid_set = {r["sample_uid"] for r in (es_val_recs + test_recs)}
    if not train_uid_set.isdisjoint(eval_uid_set):
        raise AssertionError(f"Fold {fold}: train and eval sample_uid overlap detected before embedding export!")

    all_fold_recs = train_recs + es_val_recs + test_recs
    emb_dir.mkdir(parents=True, exist_ok=True)
    emb_map: dict[str, dict[str, torch.Tensor]] = {}
    exp_rng = np.random.default_rng(7100 + fold)
    n_dark_synth_exported = 0
    t_exp = time.perf_counter()

    def _encode_view(
        gray_t: torch.Tensor,
        kp_t: torch.Tensor,
        km_t: torch.Tensor,
        th_t: torch.Tensor,
        det_t: torch.Tensor,
        tbox_t: torch.Tensor,
        nbox_t: torch.Tensor,
        anc: torch.Tensor,
        t_len: int,
        p_kw: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kw = p_kw or {}
        e_n_list, e_m_list = [], []
        for st_a in range(0, anc.numel(), 32):
            sub_a = anc[st_a : st_a + 32]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                fr_n, wr_n = build_v4_dual_roi_batch_gpu(
                    gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, sub_a, out_size=126, mirror_lr=False, **kw
                )
                fr_m, wr_m = build_v4_dual_roi_batch_gpu(
                    gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, sub_a, out_size=126, mirror_lr=True, **kw
                )
                en = enc(fr_n, wr_n).float()
                em = enc(fr_m, wr_m).float()
            e_n_list.append(en)
            e_m_list.append(em)
        en_anc = torch.cat(e_n_list, dim=0)
        em_anc = torch.cat(e_m_list, dim=0)
        en_full = (
            F.interpolate(en_anc.transpose(0, 1).unsqueeze(0), size=t_len, mode="linear", align_corners=False)
            .squeeze(0)
            .transpose(0, 1)
            .half()
            .cpu()
        )
        em_full = (
            F.interpolate(em_anc.transpose(0, 1).unsqueeze(0), size=t_len, mode="linear", align_corners=False)
            .squeeze(0)
            .transpose(0, 1)
            .half()
            .cpu()
        )
        return en_full, em_full

    with torch.no_grad():
        for r in all_fold_recs:
            uid = r["sample_uid"]
            gray_u8 = roi_cache[r["roi_key"]]
            gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, t_len, t_roi = _slice_roi_tensors(r, gray_u8, device)
            anc = torch.arange(0, t_roi, device=device, dtype=torch.long)

            en_full, em_full = _encode_view(gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, anc, t_len, p_kw=None)
            entry: dict[str, torch.Tensor] = {"n": en_full, "m": em_full}

            # STRICT ISOLATION: dark_synth / domain-transferred view ONLY for scarce hard cases in train_recs!
            if uid in train_uid_set and _is_scarce_hard_case(r):
                force_mode = (
                    "bright_to_dark_ir"
                    if str(r.get("lighting", "unknown")).lower() != "dark"
                    else "dark_to_bright"
                )
                p_ds = sample_v5_photometric_params(r, train_stats, exp_rng, force_mode=force_mode)
                ds_n, ds_m = _encode_view(
                    gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, anc, t_len,
                    p_kw=_extract_photometric_kwargs(p_ds),
                )
                entry["ds"] = ds_n
                entry["dsm"] = ds_m
                n_dark_synth_exported += 1

            emb_map[uid] = entry

    # Hard runtime verification: zero synthetic views in es_val or test clips
    for uid in eval_uid_set:
        if "ds" in emb_map[uid] or "dsm" in emb_map[uid]:
            raise AssertionError(f"Leakage error: synthetic embedding exported for eval/test clip {uid}")

    torch.save(emb_map, emb_path)
    print(
        f"[V5 R1 Stage1 f{fold}] best_es_val_3t_F1={best_val:.4f}, exported {len(emb_map)} clips "
        f"({n_dark_synth_exported} train-only dark_synth hard-case views) in {time.perf_counter()-t_exp:.1f}s",
        flush=True,
    )
    del enc, backbone, head
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "fold": fold,
        "best_es_val_3t_f1": round(best_val, 4),
        "n_dark_synth_train_views": n_dark_synth_exported,
        "has_empirical_dark": bool(train_stats.get("has_empirical_dark", False)),
        "wall_s": round(time.perf_counter() - t_fold, 1),
    }


def _collate_temporal_v5(
    batch_recs: list[dict[str, Any]],
    batch_loss_weights: list[float],
    emb_map: dict[str, dict[str, torch.Tensor]],
    rng: np.random.Generator,
    max_t: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from mouse_behavior.v5_splits_and_aug import apply_consistent_v5_multimodal_aug

    feats_l, vis_l, mask_l, y_l, sw_l, sk_l = [], [], [], [], [], []
    lens = []
    for r, lw in zip(batch_recs, batch_loss_weights):
        e_pair = emb_map[r["sample_uid"]]
        aug = apply_consistent_v5_multimodal_aug(
            r["features_v4"].float(),
            e_pair["n"].float(),
            e_pair["m"].float(),
            r["box_detected"].bool(),
            rng,
            vis_emb_dark_synth=(e_pair["ds"].float() if "ds" in e_pair else None),
            vis_emb_dark_synth_mirror=(e_pair["dsm"].float() if "dsm" in e_pair else None),
            mirror_prob=0.5,
            speed_prob=0.5,
            speed_range=(0.8, 1.25),
            dark_synth_prob=0.35,
            noise_std=0.01,
            max_t=max_t,
        )
        f_aug = aug["features"].float()
        v_aug = aug["vis_emb"].float()
        m_aug = aug["mask"].bool()
        t_len = int(m_aug.shape[0])
        feats_l.append(f_aug)
        vis_l.append(v_aug)
        mask_l.append(m_aug)
        y_l.append(int(r["label_4way"]))
        sw_l.append(float(lw))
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
    return (
        fp,
        vp,
        mp,
        torch.tensor(y_l, dtype=torch.long),
        torch.tensor(sw_l, dtype=torch.float32),
        torch.tensor(sk_l, dtype=torch.bool),
    )


def _build_temporal_arch(arch: str) -> nn.Module:
    from mouse_behavior.models.v4_multimodal import BiGRUConvV4, LocalConformerV4

    if arch == "local_conformer_v4":
        return LocalConformerV4(
            input_dim=132, vis_dim=192, num_classes=4, d_model=160, num_heads=4, num_layers=3, window_size=64, dropout=0.25
        )
    return BiGRUConvV4(
        input_dim=132, vis_dim=192, num_classes=4, d_model=160, hidden_dim=128, num_layers=2, dropout=0.25
    )


def _eval_temporal_clean(
    models: list[nn.Module],
    recs: list[dict[str, Any]],
    emb_map: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    use_tta: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate strictly on clean un-augmented embeddings ('n' + optional deterministic 'm' TTA)."""
    from mouse_behavior.v5_splits_and_aug import mirror_v5_features

    out: list[dict[str, Any]] = []
    with torch.no_grad():
        for r in recs:
            if not r["static_known"]:
                continue
            ep = emb_map[r["sample_uid"]]
            f = r["features_v4"].float()
            m = r["box_detected"].bool()
            t_len = min(f.shape[0], m.shape[0], ep["n"].shape[0])
            f_t = f[:t_len].unsqueeze(0).to(device)
            m_t = m[:t_len].unsqueeze(0).to(device)
            vn = ep["n"][:t_len].float().unsqueeze(0).to(device)
            vm = ep["m"][:t_len].float().unsqueeze(0).to(device) if use_tta else None
            fm = mirror_v5_features(f_t) if use_tta else None

            p_acc = torch.zeros((t_len, 4), device=device, dtype=torch.float32)
            for mod in models:
                mod.eval()
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    pn = F.softmax(mod(f_t, vn, m_t)["logits"][0].float(), dim=-1)
                    if use_tta and vm is not None and fm is not None:
                        pm = F.softmax(mod(fm, vm, m_t)["logits"][0].float(), dim=-1)
                        p_acc += 0.5 * (pn + pm)
                    else:
                        p_acc += pn
            p_np = (p_acc / len(models)).cpu().numpy()
            valid = m[:t_len].numpy()
            pf = p_np[valid] if valid.any() else p_np[:1]
            out.append(_pack_oof_record(r, pf))
    return out


def _train_stage2_model(
    arch: str,
    fold: int,
    train_recs: list[dict[str, Any]],
    es_val_recs: list[dict[str, Any]],
    emb_map: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype,
    epochs: int,
    bsz: int,
    out_dir: Path,
    *,
    teachers: list[nn.Module] | None = None,
    kd_weight: float = 0.0,
    seed_offset: int = 0,
) -> tuple[nn.Module, dict[str, Any]]:
    from mouse_behavior.models.v4_multimodal import v4_joint_loss
    from mouse_behavior.v5_splits_and_aug import (
        compute_v5_hard_case_weights,
        evaluate_v5_predictions,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ck_p = out_dir / "best.pt"
    if ck_p.exists():
        m = _build_temporal_arch(arch).to(device)
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        m.load_state_dict(_state_dict_to_fp32(ck["model_state"]))
        m.eval()
        tag = "KD" if teachers is not None else arch
        print(f"[V5 R1 Stage2 {tag} f{fold}] cached, skipping", flush=True)
        return m, {"arch": arch, "fold": fold, "skipped": True, "best_es_val_3t_f1": ck.get("best_es_val_3t_f1")}

    _set_seed(3000 + fold * 19 + seed_offset)
    model = _build_temporal_arch(arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=2e-5)

    cnt = [max(1, sum(1 for r in train_recs if r["static_known"] and r["label_4way"] == c)) for c in range(4)]
    cw = torch.tensor([(sum(cnt) / (4.0 * c)) ** 0.45 for c in cnt], device=device, dtype=torch.float32)
    sample_probs, loss_weights = compute_v5_hard_case_weights(train_recs)

    rng = np.random.default_rng(4000 + fold * 37 + seed_offset)
    best_f1 = -1.0
    best_state = None
    best_ep = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.choice(len(train_recs), size=len(train_recs), replace=True, p=sample_probs)
        loss_sum, nb = 0.0, 0
        for st in range(0, len(order), bsz):
            sub_idx = order[st : st + bsz]
            b_recs = [train_recs[int(i)] for i in sub_idx]
            b_lws = [float(loss_weights[int(i)]) for i in sub_idx]
            fp, vp, mp, y, sw, sk = _collate_temporal_v5(b_recs, b_lws, emb_map, rng, max_t=256)
            fp = fp.to(device)
            vp = vp.to(device)
            mp = mp.to(device)
            y = y.to(device)
            sw = sw.to(device)
            sk = sk.to(device)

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
                    out["logits"],
                    out["embed"],
                    y,
                    mp,
                    sw,
                    class_weights=cw,
                    static_known=sk,
                    teacher_probs=t_probs,
                    kd_weight=kd_weight,
                    kd_temp=2.0,
                    supcon_weight=0.10,
                    tmse_weight=0.08,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.detach().item())
            nb += 1
        sched.step()

        # Early-stop strictly on inner es_val_recs (NEVER touches outer test_recs!)
        if ep % 3 == 0 or ep >= epochs - 2:
            model.eval()
            ev_recs = _oof_to_numpy_records(_eval_temporal_clean([model], es_val_recs, emb_map, device, amp_dtype, use_tta=True))
            ev = evaluate_v5_predictions(ev_recs)
            mf1 = float((ev.get("raw") or {}).get("frame_level", {}).get("macro_3target", {}).get("f1") or 0.0)
            if mf1 >= best_f1:
                best_f1 = mf1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_ep = ep

    torch.save(
        {
            "arch": arch,
            "fold": fold,
            "model_state": best_state,
            "best_es_val_3t_f1": round(best_f1, 4),
            "best_epoch": best_ep,
            "is_kd_student": bool(teachers is not None),
        },
        ck_p,
    )
    model.load_state_dict(best_state)
    model.eval()
    tag = "KD" if teachers is not None else arch
    print(
        f"[V5 R1 Stage2 {tag} f{fold}] best_ep={best_ep}/{epochs} es_val_3t_F1={best_f1:.4f} t={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return model, {
        "arch": arch,
        "fold": fold,
        "best_epoch": best_ep,
        "best_es_val_3t_f1": round(best_f1, 4),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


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
    """Cast Stage-1 & Stage-2 deploy checkpoints to FP16 and pack compact deploy zip."""
    deploy_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = deploy_zip.with_suffix(".tmp.zip")
    files_added: list[str] = []

    def _write_pt_fp16(zf: zipfile.ZipFile, src: Path, arcname: str, state_keys: tuple[str, ...]) -> None:
        if not src.is_file():
            return
        ck = torch.load(src, map_location="cpu", weights_only=False)
        ck_fp16 = dict(ck)
        for sk in state_keys:
            if sk in ck_fp16 and isinstance(ck_fp16[sk], dict):
                ck_fp16[sk] = _state_dict_to_fp16(ck_fp16[sk])
        ck_fp16["weights_dtype"] = "float16"
        buf = io.BytesIO()
        torch.save(ck_fp16, buf)
        zf.writestr(arcname, buf.getvalue())
        files_added.append(arcname)

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in folds:
            _write_pt_fp16(
                zf,
                run_root / "stage1" / f"stage1_dinov2_v5_fold_{f}.pt",
                f"stage1/stage1_dinov2_v5_fold_{f}.pt",
                ("trainable_state", "head_state"),
            )
            for rel in (
                f"teachers/fold_{f}/bigru_conv_v5/best.pt",
                f"teachers/fold_{f}/local_conformer_v5/best.pt",
                f"kd_student/fold_{f}/bigru_conv_v5/best.pt",
            ):
                _write_pt_fp16(zf, run_root / rel, rel, ("model_state",))

        for extra_rel in (
            "summary_v5_route1.json",
            "v5_route1_calib.json",
            "oof_predictions/oof_ens2_v5.pt",
            "oof_predictions/oof_student_kd_v5.pt",
        ):
            p = run_root / extra_rel
            if p.is_file():
                zf.write(p, arcname=extra_rel)
                files_added.append(extra_rel)

    tmp_zip.replace(deploy_zip)
    return {"zip_path": str(deploy_zip), "bytes": deploy_zip.stat().st_size, "files": files_added}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colab V5 Route 1 Unified Multimodal Training")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--roi-dir", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--s1-epochs", type=int, default=int(os.environ.get("V5_R1_STAGE1_EPOCHS", "6")))
    parser.add_argument("--s1-steps-per-ep", type=int, default=int(os.environ.get("V5_R1_STAGE1_STEPS", "1400")))
    parser.add_argument("--s2-epochs", type=int, default=int(os.environ.get("V5_R1_STAGE2_EPOCHS", "36")))
    parser.add_argument("--s2-batch-size", type=int, default=int(os.environ.get("V5_R1_STAGE2_BSZ", "16")))
    parser.add_argument("--folds", type=str, default="0,1,2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-force-kd", action="store_true", help="Only train KD student if ensemble overhead >= 15%%")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t_all = time.perf_counter()
    args = parse_args(argv)
    work_dir: Path = args.work_dir
    _bootstrap_repo(work_dir, args.repo_dir)
    roi_dir = args.roi_dir if args.roi_dir is not None else (work_dir / "roi_v4")
    run_root = args.run_root if args.run_root is not None else (work_dir / "runs" / "v5_route1_multimodal")
    emb_dir = run_root / "vis_embs"
    oof_dir = run_root / "oof_predictions"
    run_root.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _run_route1(args, work_dir, roi_dir, run_root, emb_dir, oof_dir, t_all)
    except Exception as exc:
        _write_status(run_root, {"stage": "error", "done": True, "error": f"{type(exc).__name__}: {exc}"})
        raise


def _run_route1(
    args: argparse.Namespace,
    work_dir: Path,
    roi_dir: Path,
    run_root: Path,
    emb_dir: Path,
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
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"=== V5 Route 1 Unified Multimodal on {gpu_name} ({amp_dtype}) "
        f"s1_ep={args.s1_epochs} s2_ep={args.s2_epochs} folds={folds} ===",
        flush=True,
    )

    meta_xz = work_dir / "corpus_v4_meta_compact.pt.xz"
    meta_p = meta_xz if meta_xz.exists() else (work_dir / "corpus_v4_meta.pt.gz")
    opener = lzma.open if str(meta_p).endswith(".xz") else gzip.open
    with opener(meta_p, "rb") as gf:
        raw_records = torch.load(gf, map_location="cpu", weights_only=False)

    # Strict V5 Unified deduplication -> per-clip hard-case tagging -> session-disjoint split -> leakage verification
    records, dedup_report = deduplicate_unified_records(
        raw_records, require_features_v4=True, drop_label_conflicts=True, return_report=True
    )
    records = enrich_v5_hard_case_tags(records)
    records = assign_v5_isolated_splits(records, n_folds=3, seed=args.seed, fold_key="v5_fold")
    global_leak_report = verify_zero_leakage(records, fold_key="v5_fold")
    print(
        f"[V5 R1] Unified corpus: {len(raw_records)} raw -> {len(records)} deduplicated & zero-leakage verified",
        flush=True,
    )

    # Preload unique ROIs once into RAM
    unique_keys = sorted({r["roi_key"] for r in records})
    roi_cache = {k: _read_gray_mp4(roi_dir / f"{k}.mp4") for k in unique_keys}
    print(f"[V5 R1] Preloaded {len(roi_cache)} unique ROIs in {time.perf_counter()-t_all:.1f}s", flush=True)

    s1_meta: list[dict[str, Any]] = []
    s2_meta: list[dict[str, Any]] = []
    kd_meta: list[dict[str, Any]] = []
    teacher_models_by_fold: dict[int, list[nn.Module]] = {}
    oof_gru: list[dict[str, Any]] = []
    oof_conf: list[dict[str, Any]] = []
    oof_ens2: list[dict[str, Any]] = []
    oof_kd: list[dict[str, Any]] = []

    single_ms = 0.0
    ens_ms = 0.0
    overhead_pct = 0.0
    do_kd = not args.no_force_kd

    for f in folds:
        parts = get_v5_fold_partitions(records, f, fold_key="v5_fold", use_inner_es_val=True)
        tr = parts["train"]
        es_va = parts["es_val"]
        te = parts["test"]

        # Runtime zero-leakage gate per fold
        verify_zero_leakage(records, fold_key="v5_fold", train_recs=tr, eval_recs=es_va)
        verify_zero_leakage(records, fold_key="v5_fold", train_recs=tr + es_va, eval_recs=te)

        # Photometric stats fitted STRICTLY on tr ONLY
        train_stats = fit_train_domain_photometric_stats(tr, roi_cache, seed=1000 + f)

        _write_status(run_root, {"stage": f"v5_r1_stage1_fold_{f}", "fold": f, "done": False})
        s1_info = _train_stage1_fold(
            f, tr, es_va, te, roi_cache, train_stats, device, amp_dtype,
            args.s1_epochs, args.s1_steps_per_ep, run_root, emb_dir,
        )
        s1_meta.append(s1_info)

        em = torch.load(emb_dir / f"vis_emb_v5_fold_{f}.pt", map_location="cpu", weights_only=False)

        _write_status(run_root, {"stage": f"v5_r1_stage2_teachers_fold_{f}", "fold": f, "done": False})
        m_gru, info_g = _train_stage2_model(
            "bigru_conv_v4", f, tr, es_va, em, device, amp_dtype, args.s2_epochs, args.s2_batch_size,
            run_root / "teachers" / f"fold_{f}" / "bigru_conv_v5",
        )
        m_conf, info_c = _train_stage2_model(
            "local_conformer_v4", f, tr, es_va, em, device, amp_dtype, args.s2_epochs, args.s2_batch_size,
            run_root / "teachers" / f"fold_{f}" / "local_conformer_v5",
        )
        s2_meta.extend([info_g, info_c])
        teacher_models_by_fold[f] = [m_gru, m_conf]

        # Benchmark GPU latency once on first fold
        if f == folds[0]:
            with torch.no_grad():
                df_b = torch.randn((1, 100, 132), device=device)
                dv_b = torch.randn((1, 100, 192), device=device)
                dm_b = torch.ones((1, 100), device=device, dtype=torch.bool)
                for _ in range(10):
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        _ = m_gru(df_b, dv_b, dm_b)
                        _ = m_conf(df_b, dv_b, dm_b)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_s = time.perf_counter()
                for _ in range(100):
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        _ = m_gru(df_b, dv_b, dm_b)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                single_ms = (time.perf_counter() - t_s) * 10.0
                t_e = time.perf_counter()
                for _ in range(100):
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        _ = m_gru(df_b, dv_b, dm_b)
                        _ = m_conf(df_b, dv_b, dm_b)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                ens_ms = (time.perf_counter() - t_e) * 10.0
            overhead_pct = round(100.0 * (ens_ms - single_ms) / max(single_ms, 1e-4), 2)
            if args.no_force_kd:
                do_kd = overhead_pct >= 15.0

        m_kd = None
        if do_kd:
            _write_status(run_root, {"stage": f"v5_r1_kd_fold_{f}", "fold": f, "done": False})
            m_kd, info_k = _train_stage2_model(
                "bigru_conv_v4", f, tr, es_va, em, device, amp_dtype, args.s2_epochs, args.s2_batch_size,
                run_root / "kd_student" / f"fold_{f}" / "bigru_conv_v5",
                teachers=[m_gru, m_conf], kd_weight=0.35, seed_offset=777,
            )
            kd_meta.append(info_k)

        # Evaluate sealed outer test fold `te` strictly on CLEAN embeddings ("n" + "m" TTA)
        fold_oof_path = oof_dir / f"fold_{f}_r1_oof.pt"
        _write_status(run_root, {"stage": f"v5_r1_eval_oof_fold_{f}", "fold": f, "done": False})
        f_gru = _eval_temporal_clean([m_gru], te, em, device, amp_dtype, use_tta=True)
        f_conf = _eval_temporal_clean([m_conf], te, em, device, amp_dtype, use_tta=True)
        f_ens2 = _eval_temporal_clean([m_gru, m_conf], te, em, device, amp_dtype, use_tta=True)
        f_kd = _eval_temporal_clean([m_kd], te, em, device, amp_dtype, use_tta=True) if m_kd is not None else []
        torch.save(
            {"fold": f, "bigru_conv_v5": f_gru, "local_conformer_v5": f_conf, "ens2_v5": f_ens2, "student_kd_v5": f_kd},
            fold_oof_path,
        )
        oof_gru.extend(f_gru)
        oof_conf.extend(f_conf)
        oof_ens2.extend(f_ens2)
        oof_kd.extend(f_kd)

        # Free per-fold embedding map RAM before next fold
        del em
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save stitched fp16 OOF predictions for colab_eval_v5_fusion.py
    torch.save(oof_gru, oof_dir / "oof_bigru_conv_v5.pt")
    torch.save(oof_conf, oof_dir / "oof_local_conformer_v5.pt")
    torch.save(oof_ens2, oof_dir / "oof_ens2_v5.pt")
    if oof_kd:
        torch.save(oof_kd, oof_dir / "oof_student_kd_v5.pt")

    # Leakage-free nested-OOF calibration & full subset breakdown
    _write_status(run_root, {"stage": "v5_r1_nested_calibration_and_eval", "done": False})
    eval_gru, cal_gru = _evaluate_model_subsets(oof_gru)
    eval_conf, cal_conf = _evaluate_model_subsets(oof_conf)
    eval_ens2, cal_ens2 = _evaluate_model_subsets(oof_ens2)
    eval_kd, cal_kd = _evaluate_model_subsets(oof_kd) if oof_kd else (None, None)

    calib_out = {
        "schema": "v5_route1_calib_v1",
        "bigru_conv_v5": cal_gru,
        "local_conformer_v5": cal_conf,
        "ens2_v5": cal_ens2,
        "student_kd_v5": cal_kd,
    }
    (run_root / "v5_route1_calib.json").write_text(json.dumps(calib_out, indent=2), encoding="utf-8")

    summary = {
        "schema": "v5_route1_summary_v1",
        "route": "v5_route1_multimodal",
        "gpu": gpu_name,
        "amp_dtype": str(amp_dtype),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "dedup_report": dedup_report,
        "zero_leakage_report": global_leak_report,
        "stage1": s1_meta,
        "stage2": s2_meta,
        "kd": kd_meta,
        "latency": {
            "single_bigru_ms_per_100f": round(single_ms, 3),
            "ens2_ms_per_100f": round(ens_ms, 3),
            "ens2_overhead_pct": overhead_pct,
            "distillation_triggered": do_kd,
        },
        "oof_predictions_dir": str(oof_dir),
        "metrics_nested_oof": {
            "bigru_conv_v5": eval_gru,
            "local_conformer_v5": eval_conf,
            "ens2_v5": eval_ens2,
            "student_kd_v5": eval_kd,
        },
    }
    summary_path = run_root / "summary_v5_route1.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copy2(summary_path, work_dir / "summary_v5_route1.json")

    deploy_zip = work_dir / "v5_route1_multimodal_deploy.zip"
    zip_info = _pack_fp16_deploy_zip(run_root, deploy_zip, folds)
    summary["deploy_zip"] = zip_info
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copy2(summary_path, work_dir / "summary_v5_route1.json")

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
    ens_uni = eval_ens2["unified_all"]
    print(
        "V5_ROUTE1_COMPLETE",
        json.dumps(
            {
                "ens2_raw_3t_clip": ens_uni["raw"]["clip_level"]["macro_3target"],
                "ens2_cal_3t_clip": ens_uni["calibrated"]["clip_level"]["macro_3target"] if ens_uni.get("calibrated") else None,
                "deploy_zip_mb": round(zip_info["bytes"] / 1e6, 2),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
