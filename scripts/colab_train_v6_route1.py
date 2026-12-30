"""Colab V6 Route 1: Pure-Individual 4-Way Context-MIL Multimodal Training (ZERO Social Negatives).

Pipeline:
  1. Prepare Pure-Individual 4-way corpus (`prepare_v6_pure_individual_corpus`):
     - Deduplicate TOTAL + HEUR2
     - Apply 185-clip human audit overrides (`reviews/v5_audit_206/v6_audit_overrides.json`:
       relabels + drop 15 `discard` + drop 3 `other_unclassified`) BEFORE splitting
     - Exclude ALL 7 social classes completely -> 4 mutually exclusive classes
       (`0: grooming`, `1: rear_climb`, `2: static`, `3: moving`)
     - Recompute per-clip hard-case tags with updated `label_4way`
     - Assign strict session-disjoint 3-fold splits (`v6_fold`, `seed=42`, `use_inner_es_val=True`)
     - Assert zero social records and zero leakage (`verify_v6_zero_leakage`)
  2. For each fold f in {0, 1, 2}:
     - Partition strictly via `get_v6_fold_partitions(records, f, use_inner_es_val=True)` into
       `(train, es_val, test)`.
     - Fit photometric stats (`fit_train_domain_photometric_stats`) & V6 hard-case weights
       (`compute_v6_hard_case_weights`) strictly on `train` ONLY.
     - Stage 1: Train `DINOv2DualViewEncoder` (LoRA r=8, last 2 blocks) on `train` with
       dual-scale context/core anchor sampling + calibrated Bright<->Dark IR photometrics.
     - Stage 1 Embedding Export:
       * `es_val` & `test`: ONLY clean `"n"` + `"m"` (ZERO synthetic views!).
       * `train`: `"n"` + `"m"`, PLUS `"ds"` / `"dsm"` domain-transferred views on scarce hard cases.
     - Stage 2: Train `BiGRUConvV4` + `LocalConformerV4` -> 4-way KL KD `student_kd_v6` on `train`
       using `apply_consistent_v6_multimodal_aug` (Dual-Scale Context/Core Crop + mirror +
       temporal speed warp + `dark_synth` train-only views) and `v6_context_mil_loss`
       (Edge-Relaxed + Self-Guided Frame CE + MIL Clip-Level Soft Top-K/LogSumExp CE +
       weighted Soft-Dice + TMSE + MIL-weighted SupCon + hard-case weighting + optional KD).
     - Predict strictly on sealed outer `test` fold (`v6_fold == f`) using clean `"n"` + `"m"` TTA;
       pack compact fp16 OOF predictions with `n_frames` & `kp_coverage` for `colab_eval_v6_fusion.py`.
  3. Stitch outer OOF predictions across all folds, evaluate BOTH standard clip-mean AND
     nested-OOF Context-MIL clip decoding across `pure_individual_all`, `v4_val_ood_clean`, and
     `v4_val_total_ood`, save outputs under `/content/work_v6/runs/v6_pure_individual/`, and
     pack FP16 deploy zip `v6_route1_multimodal_deploy.zip`.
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


def _extract_photometric_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "gamma_val": float(params.get("gamma_val", 1.0)),
        "brightness_shift": float(params.get("brightness_shift", 0.0)),
        "contrast_scale": float(params.get("contrast_scale", 1.0)),
        "blur_downscale": params.get("blur_downscale", None),
        "noise_std": float(params.get("noise_std", 0.0)),
    }


def _is_scarce_hard_case_v6(rec: dict[str, Any]) -> bool:
    tags = rec.get("tags") or {}
    return bool(
        tags.get("is_cage_edge_rearing")
        or tags.get("is_static_head_turn")
        or tags.get("is_wall_hug_non_rearing")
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


def _select_stage1_anchors_v6(
    det_idx: np.ndarray,
    label_4way: int,
    k_anchors: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Dual-scale Stage-1 anchor sampling: full-clip span (p=0.55) vs center-core (p=0.45) on episodic G/R."""
    n_det = int(det_idx.size)
    if n_det <= k_anchors:
        return det_idx
    if label_4way in (0, 1) and n_det >= 16 and float(rng.random()) < 0.45:
        lo = int(round(0.18 * (n_det - 1)))
        hi = max(lo + 1, int(round(0.82 * (n_det - 1))))
        sub = det_idx[lo : hi + 1]
        if sub.size > k_anchors:
            sel = np.linspace(0, sub.size - 1, k_anchors).round().astype(np.int64)
            return sub[sel]
        return sub
    sel = np.linspace(0, n_det - 1, k_anchors).round().astype(np.int64)
    return det_idx[sel]


def _train_stage1_fold_v6(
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
    from mouse_behavior.v6_pure_individual import (
        compute_v6_hard_case_weights,
        compute_v6_mil_clip_logits,
        sample_v5_photometric_params,
    )

    st1_dir = run_root / "stage1"
    st1_dir.mkdir(parents=True, exist_ok=True)
    ck_path = st1_dir / f"stage1_dinov2_v6_fold_{fold}.pt"
    emb_path = emb_dir / f"vis_emb_v6_fold_{fold}.pt"

    if ck_path.exists() and emb_path.exists():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        print(f"[V6 R1 Stage1 fold {fold}] cached, skipping", flush=True)
        return {"fold": fold, "skipped": True, "best_es_val_3t_f1": ck.get("best_es_val_3t_f1")}

    _set_seed(1600 + fold)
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

    cnt = [max(1, sum(1 for r in train_recs if int(r["label_4way"]) == c)) for c in range(4)]
    cw = torch.tensor([(sum(cnt) / (4.0 * c)) ** 0.5 for c in cnt], device=device, dtype=torch.float32)
    sample_probs, loss_weights = compute_v6_hard_case_weights(train_recs)

    rng = np.random.default_rng(2600 + fold)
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
            anc_np = _select_stage1_anchors_v6(det_idx, int(r["label_4way"]), k_anchors, rng)
            anc = torch.from_numpy(anc_np).to(device=device, dtype=torch.long)

            mir = bool(rng.random() < 0.5)
            p_aug = sample_v5_photometric_params(r, train_stats, rng)
            p_kw = _extract_photometric_kwargs(p_aug)
            sw = float(loss_weights[int(ri)])

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                fr, wr = build_v4_dual_roi_batch_gpu(
                    gray_t, kp_t, km_t, th_t, det_t, tbox_t, nbox_t, anc,
                    out_size=126, mirror_lr=mir, **p_kw,
                )
                emb = enc(fr, wr)  # [K, 192]
                lg_seq = head(emb).unsqueeze(0)  # [1, K, 4]
                m_seq = torch.ones((1, lg_seq.shape[1]), device=device, dtype=torch.bool)
                lg_mil = compute_v6_mil_clip_logits(lg_seq, m_seq, mil_topk_frac=0.45, mil_topk_min=3, mil_tau=1.0)
                lg_mean = lg_seq.float().mean(dim=1)
                y = torch.tensor([int(r["label_4way"])], device=device, dtype=torch.long)
                loss = (
                    0.55 * F.cross_entropy(lg_mil, y, weight=cw, label_smoothing=0.04)
                    + 0.45 * F.cross_entropy(lg_mean, y, weight=cw, label_smoothing=0.04)
                ) * sw
                (loss / accum).backward()

            loss_sum += float(loss.detach().item())
            if (si + 1) % accum == 0 or (si + 1) == len(idxs):
                torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()

        # Early-stopping strictly on clean inner es_val_recs (NEVER touches outer test_recs!)
        enc.eval()
        head.eval()
        val_preds, val_ys = [], []
        with torch.no_grad():
            for r in es_val_recs:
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
                    lg_seq = head(emb).unsqueeze(0)
                    m_seq = torch.ones((1, lg_seq.shape[1]), device=device, dtype=torch.bool)
                    lg = compute_v6_mil_clip_logits(lg_seq, m_seq, mil_topk_frac=0.45, mil_topk_min=3)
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
            f"[V6 R1 Stage1 f{fold}] ep {ep}/{epochs} loss={loss_sum/max(len(idxs),1):.4f} "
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
            "schema": "v6_stage1_dinov2_v1",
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

    train_uid_set = {r["sample_uid"] for r in train_recs}
    eval_uid_set = {r["sample_uid"] for r in (es_val_recs + test_recs)}
    if not train_uid_set.isdisjoint(eval_uid_set):
        raise AssertionError(f"Fold {fold}: train and eval sample_uid overlap before embedding export!")

    all_fold_recs = train_recs + es_val_recs + test_recs
    emb_dir.mkdir(parents=True, exist_ok=True)
    emb_map: dict[str, dict[str, torch.Tensor]] = {}
    exp_rng = np.random.default_rng(7600 + fold)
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
            if uid in train_uid_set and _is_scarce_hard_case_v6(r):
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

    for uid in eval_uid_set:
        if "ds" in emb_map[uid] or "dsm" in emb_map[uid]:
            raise AssertionError(f"Leakage error: synthetic embedding exported for eval/test clip {uid}")

    torch.save(emb_map, emb_path)
    print(
        f"[V6 R1 Stage1 f{fold}] best_es_val_3t_F1={best_val:.4f}, exported {len(emb_map)} clips "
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


def _collate_temporal_v6(
    batch_recs: list[dict[str, Any]],
    batch_loss_weights: list[float],
    emb_map: dict[str, dict[str, torch.Tensor]],
    rng: np.random.Generator,
    max_t: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from mouse_behavior.v6_pure_individual import apply_consistent_v6_multimodal_aug

    feats_l, vis_l, mask_l, y_l, sw_l = [], [], [], [], []
    lens = []
    for r, lw in zip(batch_recs, batch_loss_weights):
        e_pair = emb_map[r["sample_uid"]]
        aug = apply_consistent_v6_multimodal_aug(
            r["features_v4"].float(),
            e_pair["n"].float(),
            e_pair["m"].float(),
            r["box_detected"].bool(),
            rng,
            vis_emb_dark_synth=(e_pair["ds"].float() if "ds" in e_pair else None),
            vis_emb_dark_synth_mirror=(e_pair["dsm"].float() if "dsm" in e_pair else None),
            mirror_prob=0.5,
            speed_prob=0.5,
            speed_range=(0.80, 1.25),
            dark_synth_prob=0.35,
            full_context_prob=0.55,
            center_core_prob=0.35,
            core_frac_range=(0.45, 0.75),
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


def _eval_temporal_clean_v6(
    models: list[nn.Module],
    recs: list[dict[str, Any]],
    emb_map: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    use_tta: bool = True,
) -> list[dict[str, Any]]:
    from mouse_behavior.v6_pure_individual import mirror_v5_features

    out: list[dict[str, Any]] = []
    with torch.no_grad():
        for r in recs:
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
            out.append(_pack_oof_record_v6(r, pf))
    return out


def _train_stage2_model_v6(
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
    warmup_epochs: int = 4,
    teachers: list[nn.Module] | None = None,
    kd_weight: float = 0.0,
    seed_offset: int = 0,
) -> tuple[nn.Module, dict[str, Any]]:
    from mouse_behavior.v6_pure_individual import (
        compute_v6_hard_case_weights,
        evaluate_v6_predictions,
        v6_context_mil_loss,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ck_p = out_dir / "best.pt"
    if ck_p.exists():
        m = _build_temporal_arch(arch).to(device)
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        m.load_state_dict(_state_dict_to_fp32(ck["model_state"]))
        m.eval()
        tag = "KD" if teachers is not None else arch
        print(f"[V6 R1 Stage2 {tag} f{fold}] cached, skipping", flush=True)
        return m, {"arch": arch, "fold": fold, "skipped": True, "best_es_val_3t_f1": ck.get("best_es_val_3t_f1")}

    _set_seed(3600 + fold * 19 + seed_offset)
    model = _build_temporal_arch(arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=2e-5)

    cnt = [max(1, sum(1 for r in train_recs if int(r["label_4way"]) == c)) for c in range(4)]
    cw = torch.tensor([(sum(cnt) / (4.0 * c)) ** 0.45 for c in cnt], device=device, dtype=torch.float32)
    sample_probs, loss_weights = compute_v6_hard_case_weights(train_recs)

    rng = np.random.default_rng(4600 + fold * 37 + seed_offset)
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
            fp, vp, mp, y, sw = _collate_temporal_v6(b_recs, b_lws, emb_map, rng, max_t=256)
            fp = fp.to(device)
            vp = vp.to(device)
            mp = mp.to(device)
            y = y.to(device)
            sw = sw.to(device)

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
                loss = v6_context_mil_loss(
                    out["logits"],
                    out["embed"],
                    y,
                    mp,
                    sw,
                    class_weights=cw,
                    epoch=ep,
                    warmup_epochs=warmup_epochs,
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

        # Early-stop strictly on CLEAN inner es_val_recs (NEVER touches outer test_recs!)
        if ep % 3 == 0 or ep >= epochs - 2:
            model.eval()
            ev_recs = _oof_to_numpy_records(
                _eval_temporal_clean_v6([model], es_val_recs, emb_map, device, amp_dtype, use_tta=True)
            )
            ev_mil = evaluate_v6_predictions(ev_recs, decoding_mode="context_mil")
            ev_mean = evaluate_v6_predictions(ev_recs, decoding_mode="mean")
            mf1_mil = float((ev_mil.get("raw") or {}).get("clip_level", {}).get("macro_3target", {}).get("f1") or 0.0)
            mf1_mean = float((ev_mean.get("raw") or {}).get("clip_level", {}).get("macro_3target", {}).get("f1") or 0.0)
            score = 0.6 * mf1_mil + 0.4 * mf1_mean
            if score >= best_f1:
                best_f1 = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_ep = ep

    torch.save(
        {
            "schema": "v6_stage2_temporal_v1",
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
        f"[V6 R1 Stage2 {tag} f{fold}] best_ep={best_ep}/{epochs} es_val_3t_score={best_f1:.4f} t={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return model, {
        "arch": arch,
        "fold": fold,
        "best_epoch": best_ep,
        "best_es_val_3t_f1": round(best_f1, 4),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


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
                run_root / "stage1" / f"stage1_dinov2_v6_fold_{f}.pt",
                f"stage1/stage1_dinov2_v6_fold_{f}.pt",
                ("trainable_state", "head_state"),
            )
            for rel in (
                f"teachers/fold_{f}/bigru_conv_v6/best.pt",
                f"teachers/fold_{f}/local_conformer_v6/best.pt",
                f"kd_student/fold_{f}/bigru_conv_v6/best.pt",
            ):
                _write_pt_fp16(zf, run_root / rel, rel, ("model_state",))

        for extra_rel in (
            "summary_v6_route1.json",
            "v6_route1_calib.json",
            "oof_predictions/oof_ens2_v6.pt",
            "oof_predictions/oof_student_kd_v6.pt",
        ):
            p = run_root / extra_rel
            if p.is_file():
                zf.write(p, arcname=extra_rel)
                files_added.append(extra_rel)

    tmp_zip.replace(deploy_zip)
    return {"zip_path": str(deploy_zip), "bytes": deploy_zip.stat().st_size, "files": files_added}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colab V6 Route 1 Pure-Individual Context-MIL Multimodal Training")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--roi-dir", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--overrides-json", type=Path, default=None)
    parser.add_argument("--s1-epochs", type=int, default=int(os.environ.get("V6_R1_STAGE1_EPOCHS", "6")))
    parser.add_argument("--s1-steps-per-ep", type=int, default=int(os.environ.get("V6_R1_STAGE1_STEPS", "1400")))
    parser.add_argument("--s2-epochs", type=int, default=int(os.environ.get("V6_R1_STAGE2_EPOCHS", "36")))
    parser.add_argument("--s2-batch-size", type=int, default=int(os.environ.get("V6_R1_STAGE2_BSZ", "16")))
    parser.add_argument("--warmup-epochs", type=int, default=int(os.environ.get("V6_R1_WARMUP_EPOCHS", "4")))
    parser.add_argument("--folds", type=str, default="0,1,2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-force-kd", action="store_true", help="Only train KD student if ensemble overhead >= 15%%")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t_all = time.perf_counter()
    args = parse_args(argv)
    work_dir: Path = args.work_dir
    repo_dir = _bootstrap_repo(work_dir, args.repo_dir)
    roi_dir = args.roi_dir if args.roi_dir is not None else (work_dir / "roi_v4")
    v6_base = work_dir / "runs" / "v6_pure_individual"
    run_root = args.run_root if args.run_root is not None else (v6_base / "route1_multimodal")
    emb_dir = run_root / "vis_embs"
    oof_dir = run_root / "oof_predictions"
    run_root.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _run_route1_v6(args, work_dir, repo_dir, roi_dir, v6_base, run_root, emb_dir, oof_dir, t_all)
    except Exception as exc:
        _write_status(run_root, {"stage": "error", "done": True, "error": f"{type(exc).__name__}: {exc}"})
        raise


def _run_route1_v6(
    args: argparse.Namespace,
    work_dir: Path,
    repo_dir: Path,
    roi_dir: Path,
    v6_base: Path,
    run_root: Path,
    emb_dir: Path,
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
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"=== V6 Route 1 Pure-Individual Context-MIL on {gpu_name} ({amp_dtype}) "
        f"s1_ep={args.s1_epochs} s2_ep={args.s2_epochs} warmup={args.warmup_epochs} folds={folds} ===",
        flush=True,
    )

    overrides_path = args.overrides_json if args.overrides_json is not None else (repo_dir / DEFAULT_V6_OVERRIDES_RELPATH)
    meta_xz = work_dir / "corpus_v4_meta_compact.pt.xz"
    meta_p = meta_xz if meta_xz.exists() else (work_dir / "corpus_v4_meta.pt.gz")
    opener = lzma.open if str(meta_p).endswith(".xz") else gzip.open
    with opener(meta_p, "rb") as gf:
        raw_records = torch.load(gf, map_location="cpu", weights_only=False)

    records, corpus_report = prepare_v6_pure_individual_corpus(
        raw_records,
        overrides_path=overrides_path,
        n_folds=3,
        seed=args.seed,
        fold_key="v6_fold",
        require_features_v4=True,
    )
    print(
        f"[V6 R1] Pure-Individual corpus: {len(raw_records)} raw -> {len(records)} pure records "
        f"(0 social, {corpus_report['override_report']['relabels_applied']} relabels, "
        f"{corpus_report['override_report']['dropped_quarantined_total']} quarantined dropped, "
        f"{corpus_report['n_unique_sessions']} sessions)",
        flush=True,
    )

    unique_keys = sorted({r["roi_key"] for r in records})
    roi_cache = {k: _read_gray_mp4(roi_dir / f"{k}.mp4") for k in unique_keys}
    print(f"[V6 R1] Preloaded {len(roi_cache)} unique ROIs in {time.perf_counter()-t_all:.1f}s", flush=True)

    s1_meta: list[dict[str, Any]] = []
    s2_meta: list[dict[str, Any]] = []
    kd_meta: list[dict[str, Any]] = []
    oof_gru: list[dict[str, Any]] = []
    oof_conf: list[dict[str, Any]] = []
    oof_ens2: list[dict[str, Any]] = []
    oof_kd: list[dict[str, Any]] = []

    single_ms = 0.0
    ens_ms = 0.0
    overhead_pct = 0.0
    do_kd = not args.no_force_kd

    for f in folds:
        parts = get_v6_fold_partitions(records, f, fold_key="v6_fold", use_inner_es_val=True)
        tr = parts["train"]
        es_va = parts["es_val"]
        te = parts["test"]

        verify_v6_zero_leakage(records, fold_key="v6_fold", train_recs=tr, eval_recs=es_va)
        verify_v6_zero_leakage(records, fold_key="v6_fold", train_recs=tr + es_va, eval_recs=te)

        train_stats = fit_train_domain_photometric_stats(tr, roi_cache, seed=1600 + f)

        _write_status(run_root, {"stage": f"v6_r1_stage1_fold_{f}", "fold": f, "done": False})
        s1_info = _train_stage1_fold_v6(
            f, tr, es_va, te, roi_cache, train_stats, device, amp_dtype,
            args.s1_epochs, args.s1_steps_per_ep, run_root, emb_dir,
        )
        s1_meta.append(s1_info)

        em = torch.load(emb_dir / f"vis_emb_v6_fold_{f}.pt", map_location="cpu", weights_only=False)

        _write_status(run_root, {"stage": f"v6_r1_stage2_teachers_fold_{f}", "fold": f, "done": False})
        m_gru, info_g = _train_stage2_model_v6(
            "bigru_conv_v4", f, tr, es_va, em, device, amp_dtype, args.s2_epochs, args.s2_batch_size,
            run_root / "teachers" / f"fold_{f}" / "bigru_conv_v6",
            warmup_epochs=args.warmup_epochs,
        )
        m_conf, info_c = _train_stage2_model_v6(
            "local_conformer_v4", f, tr, es_va, em, device, amp_dtype, args.s2_epochs, args.s2_batch_size,
            run_root / "teachers" / f"fold_{f}" / "local_conformer_v6",
            warmup_epochs=args.warmup_epochs,
        )
        s2_meta.extend([info_g, info_c])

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
            _write_status(run_root, {"stage": f"v6_r1_kd_fold_{f}", "fold": f, "done": False})
            m_kd, info_k = _train_stage2_model_v6(
                "bigru_conv_v4", f, tr, es_va, em, device, amp_dtype, args.s2_epochs, args.s2_batch_size,
                run_root / "kd_student" / f"fold_{f}" / "bigru_conv_v6",
                warmup_epochs=args.warmup_epochs,
                teachers=[m_gru, m_conf],
                kd_weight=0.35,
                seed_offset=777,
            )
            kd_meta.append(info_k)

        _write_status(run_root, {"stage": f"v6_r1_eval_oof_fold_{f}", "fold": f, "done": False})
        f_gru = _eval_temporal_clean_v6([m_gru], te, em, device, amp_dtype, use_tta=True)
        f_conf = _eval_temporal_clean_v6([m_conf], te, em, device, amp_dtype, use_tta=True)
        f_ens2 = _eval_temporal_clean_v6([m_gru, m_conf], te, em, device, amp_dtype, use_tta=True)
        f_kd = _eval_temporal_clean_v6([m_kd], te, em, device, amp_dtype, use_tta=True) if m_kd is not None else []
        torch.save(
            {"fold": f, "bigru_conv_v6": f_gru, "local_conformer_v6": f_conf, "ens2_v6": f_ens2, "student_kd_v6": f_kd},
            oof_dir / f"fold_{f}_r1_oof.pt",
        )
        oof_gru.extend(f_gru)
        oof_conf.extend(f_conf)
        oof_ens2.extend(f_ens2)
        oof_kd.extend(f_kd)

        del em, m_gru, m_conf, m_kd
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    torch.save(oof_gru, oof_dir / "oof_bigru_conv_v6.pt")
    torch.save(oof_conf, oof_dir / "oof_local_conformer_v6.pt")
    torch.save(oof_ens2, oof_dir / "oof_ens2_v6.pt")
    if oof_kd:
        torch.save(oof_kd, oof_dir / "oof_student_kd_v6.pt")

    _write_status(run_root, {"stage": "v6_r1_nested_calibration_and_eval", "done": False})
    eval_gru, cal_gru = _evaluate_model_subsets_v6(oof_gru)
    eval_conf, cal_conf = _evaluate_model_subsets_v6(oof_conf)
    eval_ens2, cal_ens2 = _evaluate_model_subsets_v6(oof_ens2)
    eval_kd, cal_kd = _evaluate_model_subsets_v6(oof_kd) if oof_kd else (None, None)

    calib_out = {
        "schema": "v6_route1_calib_v1",
        "bigru_conv_v6": cal_gru,
        "local_conformer_v6": cal_conf,
        "ens2_v6": cal_ens2,
        "student_kd_v6": cal_kd,
    }
    (run_root / "v6_route1_calib.json").write_text(json.dumps(calib_out, indent=2), encoding="utf-8")

    summary = {
        "schema": "v6_route1_summary_v1",
        "route": "v6_route1_multimodal",
        "gpu": gpu_name,
        "amp_dtype": str(amp_dtype),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "corpus_report": corpus_report,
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
            "bigru_conv_v6": eval_gru,
            "local_conformer_v6": eval_conf,
            "ens2_v6": eval_ens2,
            "student_kd_v6": eval_kd,
        },
    }
    summary_path = run_root / "summary_v6_route1.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    v6_base.mkdir(parents=True, exist_ok=True)
    shutil.copy2(summary_path, v6_base / "summary_v6_route1.json")

    deploy_zip = v6_base / "v6_route1_multimodal_deploy.zip"
    zip_info = _pack_fp16_deploy_zip_v6(run_root, deploy_zip, folds)
    if work_dir.is_dir() and deploy_zip.resolve() != (work_dir / deploy_zip.name).resolve():
        shutil.copy2(deploy_zip, work_dir / deploy_zip.name)
    summary["deploy_zip"] = zip_info
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copy2(summary_path, v6_base / "summary_v6_route1.json")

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
    ens_mean = eval_ens2["clip_mean"]["pure_individual_all"]
    ens_mil = eval_ens2["context_mil"]["pure_individual_all"]
    print(
        "V6_ROUTE1_COMPLETE",
        json.dumps(
            {
                "ens2_mean_cal_3t": ens_mean["calibrated"]["clip_level"]["macro_3target"] if ens_mean.get("calibrated") else None,
                "ens2_mil_cal_3t": ens_mil["calibrated"]["clip_level"]["macro_3target"] if ens_mil.get("calibrated") else None,
                "deploy_zip_mb": round(zip_info["bytes"] / 1e6, 2),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
