"""Colab Step 0: Evaluate existing V3-KD baseline (5-fold student) on zero-leakage V4 Val-OOD-Clean.

Strictly compares old V3-KD [G, R] predictions on the unseen 20261203 Hikrobot bright/dark sessions
(plus cage-edge rearing FN rate, wall-hug non-rearing FP rate, static head-turn FP rate, and Static -> G/R FP).
"""
from __future__ import annotations

import gzip
import json
import lzma
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

WORK = Path("/content/work_v4")
REPO = WORK / "repo"
ROI_DIR = WORK / "roi_v4"
V3_DIR = Path("/content/v3_baseline")
OUT_JSON = WORK / "runs" / "baseline_v3_on_val_ood_clean.json"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mouse_behavior.features_v3 import build_anchor_roi_batch_gpu
from mouse_behavior.models.v3 import BiGRUConvV3, DINOv2MaskDiffEncoder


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


def main() -> None:
    import timm

    t0 = time.perf_counter()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    meta_xz = WORK / "corpus_v4_meta_compact.pt.xz"
    meta_p = meta_xz if meta_xz.exists() else (WORK / "corpus_v4_meta.pt.gz")
    opener = lzma.open if str(meta_p).endswith(".xz") else gzip.open
    with opener(meta_p, "rb") as gf:
        records = torch.load(gf, map_location="cpu", weights_only=False)
    val_recs = [r for r in records if r.get("in_r1_val_ood") and r.get("static_known")]
    print(f"Loaded {len(val_recs)} Val-OOD-Clean active clips for V3-KD baseline eval on {device} ({amp_dtype})", flush=True)

    backbone = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=126)
    backbone.to(device).eval()

    # Load 5 folds of Stage-1 DINOv2 adapter + KD student BiGRUConvV3
    s1_heads = []
    students = []
    for fi in range(5):
        enc = DINOv2MaskDiffEncoder(dinov2_backbone=backbone, dino_dim=384, diff_out_dim=64, out_dim=128)
        s1_ck = torch.load(V3_DIR / "stage1" / f"stage1_dinov2_fold_{fi}.pt", map_location="cpu", weights_only=False)
        enc.load_state_dict(s1_ck.get("encoder_state", s1_ck.get("model_state", s1_ck)), strict=False)
        tmix = torch.nn.Conv1d(128, 128, kernel_size=5, padding=2, groups=4)
        tnorm = torch.nn.LayerNorm(128)
        if "temporal_mix" in s1_ck:
            tmix.load_state_dict(s1_ck["temporal_mix"])
            tnorm.load_state_dict(s1_ck["norm"])
        enc.to(device).eval()
        tmix.to(device).eval()
        tnorm.to(device).eval()
        s1_heads.append((enc, tmix, tnorm))

        st = BiGRUConvV3(input_dim=117, num_classes=2, vis_dim=128, d_model=128, hidden_dim=96, num_layers=2, dropout=0.25)
        st_ck = torch.load(V3_DIR / "kd_student" / f"fold_{fi}" / "bigru_conv_v3" / "best.pt", map_location="cpu", weights_only=False)
        st.load_state_dict(st_ck["model_state"])
        st.to(device).eval()
        students.append(st)

    # Evaluate using fold-0..4 average (same as production deployment)
    # Note: binary V3 predicts [P_G, P_R]; compute exact binary metrics + Static -> G/R FP + hard-case rates
    results = []
    with torch.no_grad():
        for i, rec in enumerate(val_recs):
            roi_p = ROI_DIR / rec["roi_relpath"]
            gray_u8 = _read_gray_mp4(roi_p)
            stride = int(rec.get("roi_stride", 1))
            t_len = int(rec["n_frames"])
            t_roi = min(len(gray_u8), (t_len + stride - 1) // stride)
            gray_t = torch.from_numpy(gray_u8[:t_roi]).to(device=device, dtype=torch.float32) / 255.0
            pre = bool(rec.get("roi_meta_prestrided", False))
            kp_t = (rec["kp_in_crop"][:t_roi] if pre else rec["kp_in_crop"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
            km_t = (rec["kp_mask"][:t_roi] if pre else rec["kp_mask"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.bool)
            th_t = (rec["theta_rad"][:t_roi] if pre else rec["theta_rad"][:t_len:stride][:t_roi]).to(device=device, dtype=torch.float32)
            obs_t = rec["observation_mask"][:t_len].to(device=device, dtype=torch.bool)
            obs_roi = obs_t[::stride][:t_roi]
            det_t = rec["box_detected"][:t_len].to(device=device, dtype=torch.bool)
            f3 = rec["features_v4"][:t_len, :117].to(device=device, dtype=torch.float32).unsqueeze(0)
            m_t = obs_t.unsqueeze(0)

            anc = torch.arange(0, t_roi, device=device, dtype=torch.long)
            obs_anc = obs_roi.unsqueeze(0)

            p_gr_acc = torch.zeros((t_len, 2), device=device, dtype=torch.float32)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                roi4 = build_anchor_roi_batch_gpu(gray_t, kp_t, km_t, th_t, obs_roi, anc, out_size=126)
                dino_pooled = s1_heads[0][0].extract_dino_pooled(roi4[:, 0:1], roi4[:, 3:4])
                for (enc, tmix, tnorm), st in zip(s1_heads, students):
                    seq_e = enc.encode_from_cached(dino_pooled, roi4[:, 1:4]).unsqueeze(0)
                    mf = obs_anc.unsqueeze(-1).to(seq_e.dtype)
                    h_e = tnorm(seq_e + F.gelu(tmix(seq_e.transpose(1, 2)).transpose(1, 2))) * mf
                    ve_full = F.interpolate(
                        h_e.float().transpose(1, 2), size=t_len, mode="linear", align_corners=False
                    ).transpose(1, 2)
                    out = st(f3, m_t, ve_full)
                    lg = out["logits"] if isinstance(out, dict) else out
                    p_gr_acc += torch.sigmoid(lg[0].float())

            p_gr = (p_gr_acc / 5.0).cpu().numpy()
            valid_np = obs_t.cpu().numpy() if obs_t.any() else det_t.cpu().numpy()
            p_mean = p_gr[valid_np].mean(axis=0) if valid_np.any() else np.zeros(2)
            results.append(
                {
                    "label_4way": int(rec["label_4way"]),
                    "lighting": rec["lighting"],
                    "tags": rec["tags"],
                    "p_g": float(p_mean[0]),
                    "p_r": float(p_mean[1]),
                    "p_gr_valid": p_gr[valid_np] if valid_np.any() else np.zeros((1, 2)),
                }
            )
            if (i + 1) % 500 == 0 or (i + 1) == len(val_recs):
                print(f"  baseline eval {i+1}/{len(val_recs)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    from sklearn.metrics import average_precision_score, roc_auc_score

    def _bin(ys, ps):
        ys = np.asarray(ys, dtype=np.int64)
        ps = np.asarray(ps, dtype=np.float64)
        pr = (ps >= 0.5).astype(np.int64)
        tp = int(((ys == 1) & (pr == 1)).sum())
        fp = int(((ys == 0) & (pr == 1)).sum())
        fn = int(((ys == 1) & (pr == 0)).sum())
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-12)
        return {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "pr_auc": round(float(average_precision_score(ys, ps)), 4) if 0 < ys.sum() < len(ys) else None,
            "roc_auc": round(float(roc_auc_score(ys, ps)), 4) if 0 < ys.sum() < len(ys) else None,
            "tp": tp, "fp": fp, "fn": fn,
        }

    def _sub(recs):
        if not recs:
            return {"clips": 0}
        yg = [1 if r["label_4way"] == 0 else 0 for r in recs]
        yr = [1 if r["label_4way"] == 1 else 0 for r in recs]
        pg = [r["p_g"] for r in recs]
        pr = [r["p_r"] for r in recs]
        mg = _bin(yg, pg)
        mr = _bin(yr, pr)
        f_yg = np.concatenate([np.full(len(r["p_gr_valid"]), 1 if r["label_4way"] == 0 else 0) for r in recs])
        f_yr = np.concatenate([np.full(len(r["p_gr_valid"]), 1 if r["label_4way"] == 1 else 0) for r in recs])
        f_pg = np.concatenate([r["p_gr_valid"][:, 0] for r in recs])
        f_pr = np.concatenate([r["p_gr_valid"][:, 1] for r in recs])
        fmg = _bin(f_yg, f_pg)
        fmr = _bin(f_yr, f_pr)

        ce_r = [r for r in recs if r["tags"].get("is_cage_edge_rearing")]
        wh_nr = [r for r in recs if r["tags"].get("is_wall_hug_non_rearing")]
        st_ht = [r for r in recs if r["tags"].get("is_static_head_turn")]
        st_all = [r for r in recs if r["label_4way"] == 2]
        return {
            "clips": len(recs),
            "clip_grooming": mg,
            "clip_rear_climb": mr,
            "clip_macro_gr_f1": round(0.5 * (mg["f1"] + mr["f1"]), 4),
            "frame_grooming": fmg,
            "frame_rear_climb": fmr,
            "frame_macro_gr_f1": round(0.5 * (fmg["f1"] + fmr["f1"]), 4),
            "hard_case_diagnostics": {
                "cage_edge_rearing_fn_rate": {
                    "clips": len(ce_r),
                    "clip_rate": round(sum(1 for r in ce_r if r["p_r"] < 0.5) / max(len(ce_r), 1), 4),
                },
                "wall_hug_non_rearing_to_rearing_fp_rate": {
                    "clips": len(wh_nr),
                    "clip_rate": round(sum(1 for r in wh_nr if r["p_r"] >= 0.5) / max(len(wh_nr), 1), 4),
                },
                "static_head_turn_to_rearing_fp_rate": {
                    "clips": len(st_ht),
                    "clip_rate": round(sum(1 for r in st_ht if r["p_r"] >= 0.5) / max(len(st_ht), 1), 4),
                },
                "static_to_grooming_fp_rate": {
                    "clips": len(st_all),
                    "clip_rate": round(sum(1 for r in st_all if r["p_g"] >= 0.5) / max(len(st_all), 1), 4),
                },
                "static_to_rearing_fp_rate": {
                    "clips": len(st_all),
                    "clip_rate": round(sum(1 for r in st_all if r["p_r"] >= 0.5) / max(len(st_all), 1), 4),
                },
            },
        }

    summary = {
        "model": "v3_kd_student_baseline",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "val_ood_clean": _sub(results),
        "bright": _sub([r for r in results if r["lighting"] == "bright"]),
        "dark": _sub([r for r in results if r["lighting"] == "dark"]),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
