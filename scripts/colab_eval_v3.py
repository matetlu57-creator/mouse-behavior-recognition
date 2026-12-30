"""Comprehensive V3-SOTA evaluation on Colab GPU: 4-rung Fold-0, 5-fold Nested-OOF + 2x Mirror TTA, & throughput benchmark."""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch

WORK_DIR = Path("/content/work")
REPO_DIR = WORK_DIR / "repo"
CACHE_PATH = WORK_DIR / "dataset_cache_v3_all2410.pt"
FOLDS_PATH = REPO_DIR / "configs" / "experiments_total_2745_v3" / "folds_5group.json"
RUNS_ROOT = WORK_DIR / "runs"

V3_MODELS = ("local_conformer_v3", "mstcn2_v3", "bigru_conv_v3")


def _binary_metrics_from_pred(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None, thr: float = 0.5) -> dict:
    y_true = y_true.astype(np.int32)
    y_pred = y_pred.astype(np.int32)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    pr_auc, roc_auc = None, None
    if y_prob is not None and y_true.size > 0 and np.any(y_true == 1) and np.any(y_true == 0):
        order = np.argsort(-y_prob, kind="mergesort")
        ys = y_true[order]
        tps = np.cumsum(ys)
        fps = np.cumsum(1 - ys)
        prec = tps / np.maximum(1, tps + fps)
        rec = tps / max(1, int((y_true == 1).sum()))
        pr_auc = float((tps[ys == 1] / np.arange(1, ys.size + 1)[ys == 1]).sum() / int((y_true == 1).sum()))
        trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        roc_auc = float(trapz_fn(np.concatenate([[0.0], rec]), np.concatenate([[0.0], fps / max(1, int((y_true == 0).sum()))])))
    return {
        "threshold": float(thr),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "support_pos": int((y_true == 1).sum()),
        "support_neg": int((y_true == 0).sum()),
        "known_count": int(y_true.size),
    }


def _best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.25, 0.75, 101):
        pred = (y_prob >= thr).astype(np.int32)
        tp = int(((y_true == 1) & (pred == 1)).sum())
        fp = int(((y_true == 0) & (pred == 1)).sum())
        fn = int(((y_true == 1) & (pred == 0)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(thr)
    return round(best_t, 3)


def _infer_v3_records(
    ckpt_path: Path,
    samples: list[dict],
    device: torch.device,
    vis_dict: dict | None = None,
    use_mirror_tta: bool = True,
) -> list[dict]:
    import mouse_behavior.engine as engine
    from mouse_behavior.data import collate_clips
    from mouse_behavior.features_v3 import augment_features_v3_fast

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt["config"]
    model = engine.make_model(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    mir_cfg = {"aug_prob": 1.0, "mirror_prob": 1.0, "speed_prob": 0.0, "scale_jitter_range": [1.0, 1.0], "noise_std": 0.0, "burst_drop_prob": 0.0}
    rng = np.random.default_rng(1)
    records = []

    with torch.no_grad():
        for st in range(0, len(samples), 16):
            chunk = []
            for s in samples[st : st + 16]:
                sc = dict(s)
                if vis_dict is not None:
                    vd = vis_dict[sc["sample_id"]]
                    emb = vd["emb"].float()
                    emb_m = vd["emb_mirror"].float()
                    ni = int(sc["features"].shape[0])
                    if emb.shape[0] < ni:
                        pad_shape = (ni - emb.shape[0], emb.shape[1], emb.shape[2])
                        emb = torch.cat([emb, torch.zeros(pad_shape, dtype=emb.dtype)], dim=0)
                        emb_m = torch.cat([emb_m, torch.zeros(pad_shape, dtype=emb_m.dtype)], dim=0)
                    sc["vis_features"] = emb[:ni]
                    sc["vis_features_mirror"] = emb_m[:ni]
                chunk.append(sc)

            orig_items = [dict(c) for c in chunk]
            for o in orig_items:
                o.pop("vis_features_mirror", None)
            batch_o = engine.move_batch(collate_clips(orig_items), device)
            probs_o = model(batch_o["features"], batch_o["observation_mask"], vis_features=batch_o.get("vis_features")).sigmoid()

            if use_mirror_tta:
                mir_items = [augment_features_v3_fast(c, rng, mir_cfg) for c in chunk]
                batch_m = engine.move_batch(collate_clips(mir_items), device)
                probs_m = model(batch_m["features"], batch_m["observation_mask"], vis_features=batch_m.get("vis_features")).sigmoid()
                probs_tta = 0.5 * (probs_o + probs_m)
            else:
                probs_tta = probs_o

            po_np = probs_o.cpu().numpy()
            pt_np = probs_tta.cpu().numpy()
            for bi, s in enumerate(chunk):
                ni, ti = s["features"].shape[:2]
                records.append(
                    {
                        "sample_id": s["sample_id"],
                        "session_id": s["session_id"],
                        "source_behavior": str(s.get("source_behavior") or ""),
                        "resolution": str(s.get("resolution") or ""),
                        "obs": s["observation_mask"].numpy().copy(),
                        "ft": s["frame_targets"].numpy().copy(),
                        "fk": s["frame_known"].numpy().copy(),
                        "probs_raw": po_np[bi, :ni, :ti].copy(),
                        "probs_tta": pt_np[bi, :ni, :ti].copy(),
                    }
                )
    return records


def _blend_records(rec_lists: list[list[dict]]) -> list[dict]:
    out = []
    for i in range(len(rec_lists[0])):
        r0 = dict(rec_lists[0][i])
        r0["probs_raw"] = np.mean([rl[i]["probs_raw"] for rl in rec_lists], axis=0)
        r0["probs_tta"] = np.mean([rl[i]["probs_tta"] for rl in rec_lists], axis=0)
        out.append(r0)
    return out


def _eval_records(
    records: list[dict],
    *,
    prob_key: str = "probs_tta",
    smooth_windows: tuple[int, int] = (11, 7),
    thresholds: tuple[float, float] = (0.5, 0.5),
    fold_thresholds: dict[str, tuple[float, float]] | None = None,
) -> dict:
    from mouse_behavior.data import INDIVIDUAL_CLASSES
    from mouse_behavior.features_v2 import smooth_probabilities

    yt_f, yp_f, ypr_f = [[], []], [[], []], [[], []]
    yt_cm, yp_cm, ypr_cm = [[], []], [[], []], [[], []]
    for r in records:
        pr = r[prob_key]
        ob = r["obs"]
        if smooth_windows[0] > 1 or smooth_windows[1] > 1:
            sm = np.stack(
                [
                    smooth_probabilities(pr[..., 0:1], ob, int(smooth_windows[0]))[..., 0] if smooth_windows[0] > 1 else pr[..., 0],
                    smooth_probabilities(pr[..., 1:2], ob, int(smooth_windows[1]))[..., 0] if smooth_windows[1] > 1 else pr[..., 1],
                ],
                axis=-1,
            )
        else:
            sm = pr
        thrs = fold_thresholds[r.get("fold", "")] if (fold_thresholds and r.get("fold", "") in fold_thresholds) else thresholds
        for mi in range(sm.shape[0]):
            for c in range(2):
                m = r["fk"][mi, :, c] & ob[mi]
                if not m.any():
                    continue
                yc = (r["ft"][mi, m, c] > 0.5).astype(np.int32)
                sc = sm[mi, m, c]
                yt_f[c].append(yc)
                ypr_f[c].append(sc)
                yp_f[c].append((sc >= thrs[c]).astype(np.int32))
                yt_cm[c].append(int(yc.any()))
                mc = float(sc.mean())
                ypr_cm[c].append(mc)
                yp_cm[c].append(int(mc >= thrs[c]))

    def _agg(yt, yp, ypr):
        cls = {}
        for c, cname in enumerate(INDIVIDUAL_CLASSES):
            cls[cname] = _binary_metrics_from_pred(
                np.concatenate(yt[c]) if isinstance(yt[c][0], np.ndarray) else np.asarray(yt[c]),
                np.concatenate(yp[c]) if isinstance(yp[c][0], np.ndarray) else np.asarray(yp[c]),
                np.concatenate(ypr[c]) if isinstance(ypr[c][0], np.ndarray) else np.asarray(ypr[c]),
                thr=thresholds[c],
            )
        mac = {k: float(np.mean([cls[c][k] for c in INDIVIDUAL_CLASSES if cls[c][k] is not None])) for k in ("precision", "recall", "f1", "pr_auc", "roc_auc")}
        return {"classes": cls, "macro": mac}

    return {"frame": _agg(yt_f, yp_f, ypr_f), "clip_mean_prob": _agg(yt_cm, yp_cm, ypr_cm)}


def _neg_fp_and_session(
    records: list[dict],
    *,
    prob_key: str = "probs_tta",
    smooth_windows: tuple[int, int] = (11, 7),
    thresholds: tuple[float, float] = (0.5, 0.5),
) -> tuple[dict, dict]:
    from mouse_behavior.data import INDIVIDUAL_CLASSES
    from mouse_behavior.features_v2 import smooth_probabilities

    by_beh: dict[str, dict] = defaultdict(lambda: {"g": [0, 0], "r": [0, 0]})
    by_sess: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_sess[r["session_id"]].append(r)
        sm = np.stack(
            [
                smooth_probabilities(r[prob_key][..., 0:1], r["obs"], smooth_windows[0])[..., 0],
                smooth_probabilities(r[prob_key][..., 1:2], r["obs"], smooth_windows[1])[..., 0],
            ],
            axis=-1,
        )
        sb = r["source_behavior"]
        for mi in range(sm.shape[0]):
            for c, ck in ((0, "g"), (1, "r")):
                m = r["fk"][mi, :, c] & r["obs"][mi] & (r["ft"][mi, :, c] <= 0.5)
                if m.any():
                    by_beh[sb][ck][0] += int((sm[mi, m, c] >= thresholds[c]).sum())
                    by_beh[sb][ck][1] += int(m.sum())

    neg_fp = {}
    for sb, d in sorted(by_beh.items()):
        neg_fp[sb] = {
            "grooming_fp_rate": round(d["g"][0] / max(1, d["g"][1]), 4) if d["g"][1] else None,
            "grooming_fp_cnt": d["g"],
            "rear_fp_rate": round(d["r"][0] / max(1, d["r"][1]), 4) if d["r"][1] else None,
            "rear_fp_cnt": d["r"],
        }

    sess_out = {}
    for sess, srecs in sorted(by_sess.items()):
        ev = _eval_records(srecs, prob_key=prob_key, smooth_windows=smooth_windows, thresholds=thresholds)
        sess_out[sess] = {
            "clips": len(srecs),
            "resolution": srecs[0]["resolution"],
            "macro_f1": round(ev["frame"]["macro"]["f1"], 4),
            "macro_p": round(ev["frame"]["macro"]["precision"], 4),
            "macro_r": round(ev["frame"]["macro"]["recall"], 4),
            "groom_f1": round(ev["frame"]["classes"][INDIVIDUAL_CLASSES[0]]["f1"], 4),
            "rear_f1": round(ev["frame"]["classes"][INDIVIDUAL_CLASSES[1]]["f1"], 4),
        }
    return neg_fp, sess_out


def _benchmark_gpu_latency(runs_sota_dir: Path, winner_cand: str, device: torch.device) -> dict:
    import mouse_behavior.engine as engine
    from mouse_behavior.features_v3 import FEATURE_DIM_V3
    from mouse_behavior.models.v3 import ConvNeXtLoRAEncoder, DINOv2MaskDiffEncoder

    if device.type != "cuda":
        return {"device": "cpu"}

    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    models = []
    for m in V3_MODELS:
        ck = torch.load(runs_sota_dir / "fold_0" / m / "best.pt", map_location=device, weights_only=False)
        mod = engine.make_model(ck["config"]).to(device).eval()
        mod.load_state_dict(ck["model_state"])
        models.append((m, ck["config"], mod))

    vdim = int(models[0][1]["model"].get("vis_dim", 0))
    x_p = torch.randn((1, 1, 100, FEATURE_DIM_V3), device=device)
    m_p = torch.ones((1, 1, 100), dtype=torch.bool, device=device)
    x_v = torch.randn((1, 1, 100, vdim), device=device) if vdim > 0 else None

    vis_ms = 0.0
    if vdim > 0:
        if winner_cand == "dinov2":
            try:
                bb = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", trust_repo=True).to(device).eval()
            except Exception:
                import timm

                bb = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=140).to(device).eval()
            vis_mod = DINOv2MaskDiffEncoder(dinov2_backbone=bb).to(device).eval()
            roi_in = torch.randn((50, 4, 140, 140), device=device)
        else:
            vis_mod = ConvNeXtLoRAEncoder(pretrained=False).to(device).eval()
            roi_in = torch.randn((50, 4, 128, 128), device=device)
        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype):
            for _ in range(5):
                _ = vis_mod(roi_in)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(25):
                _ = vis_mod(roi_in)
            torch.cuda.synchronize()
            vis_ms = (time.perf_counter() - t0) / 25 * 1000.0

    def _time_temp(mods) -> float:
        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype):
            for _ in range(5):
                for _, _, md in mods:
                    _ = md(x_p, m_p, vis_features=x_v)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                for _, _, md in mods:
                    _ = md(x_p, m_p, vis_features=x_v)
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / 50 * 1000.0

    per_model_ms = {m: round(_time_temp([(m, cfg, md)]), 3) for m, cfg, md in models}
    single_ms = per_model_ms.get("bigru_conv_v3", per_model_ms[models[0][0]])
    ens3_ms = _time_temp(models)
    total_single = vis_ms + single_ms
    total_ens3 = vis_ms + ens3_ms
    overhead_pct = 100.0 * (ens3_ms - single_ms) / max(1e-6, total_single)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "amp_dtype": str(amp_dtype),
        "vis_50anchors_ms_per_100f": round(vis_ms, 3),
        "per_model_temporal_ms_per_100f": per_model_ms,
        "single_temporal_ms_per_100f": round(single_ms, 3),
        "ens3_temporal_ms_per_100f": round(ens3_ms, 3),
        "total_single_ms_per_100f": round(total_single, 3),
        "total_ens3_ms_per_100f": round(total_ens3, 3),
        "bigru_realtime_x": round(3333.33 / max(1e-6, total_single), 1),
        "ens3_realtime_x": round(3333.33 / max(1e-6, total_ens3), 1),
        "ens3_overhead_pct": round(overhead_pct, 2),
        "distillation_recommended": overhead_pct >= 15.0,
    }


def main() -> None:
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    from mouse_behavior.data import INDIVIDUAL_CLASSES, read_json
    from mouse_behavior.features_v2 import smooth_probabilities

    winner_cand = os.environ.get("WINNER_VIS_CAND", "dinov2").strip().lower()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = torch.load(CACHE_PATH, weights_only=False)
    all_samples = cache["all_samples"]
    folds = read_json(FOLDS_PATH)

    summary: dict = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "winner_vis_candidate": winner_cand,
        "fold0_ablations": {},
        "kfold5_oof": {"models": {}, "ensembles": {}, "per_fold": {}},
        "latency_benchmark": {},
    }

    # --- Part A: Fold-0 Rung-0 & Rung-1 Ablations ---
    f0_sess = set(folds["fold_0"])
    f0_samples = [s for s in all_samples if s["session_id"] in f0_sess]
    ablation_specs = [
        ("rung0_pose", "local_conformer_v3", None),
        ("rung1_dinov2", "local_conformer_v3", WORK_DIR / "vis_emb_dinov2_fold_0.pt"),
        ("rung1_convnext", "local_conformer_v3", WORK_DIR / "vis_emb_convnext_fold_0.pt"),
    ]
    for tag, mname, vpath in ablation_specs:
        ck = RUNS_ROOT / tag / "fold_0" / mname / "best.pt"
        if not ck.is_file():
            continue
        vdict = torch.load(vpath, weights_only=False) if (vpath and vpath.is_file()) else None
        recs = _infer_v3_records(ck, f0_samples, device, vis_dict=vdict, use_mirror_tta=True)
        ev_raw = _eval_records(recs, prob_key="probs_raw", smooth_windows=(1, 1))
        ev_sm = _eval_records(recs, prob_key="probs_raw", smooth_windows=(11, 7))
        ev_tta = _eval_records(recs, prob_key="probs_tta", smooth_windows=(11, 7))
        nfp, ps = _neg_fp_and_session(recs, prob_key="probs_tta", smooth_windows=(11, 7))
        summary["fold0_ablations"][tag] = {
            "raw_at_05": ev_raw,
            "smooth_at_05": ev_sm,
            "tta_smooth_at_05": ev_tta,
            "negative_fp_tta_smooth": nfp,
            "per_session_tta_smooth": ps,
        }

    # --- Part B: 5-Fold V3-SOTA 3-Arch OOF ---
    sota_dir = RUNS_ROOT / "v3_sota"
    oof_recs: dict[str, list[dict]] = defaultdict(list)
    for fi in range(5):
        fk_name = f"fold_{fi}"
        vsess = set(folds[fk_name])
        fsamples = [s for s in all_samples if s["session_id"] in vsess]
        vpath = WORK_DIR / f"vis_emb_{winner_cand}_{fk_name}.pt"
        vdict = torch.load(vpath, weights_only=False) if vpath.is_file() else None
        fold_map = {}
        for m in V3_MODELS:
            ck = sota_dir / fk_name / m / "best.pt"
            if not ck.is_file():
                continue
            recs = _infer_v3_records(ck, fsamples, device, vis_dict=vdict, use_mirror_tta=True)
            for r in recs:
                r["fold"] = fk_name
            fold_map[m] = recs
            oof_recs[m].extend(recs)
            summary["kfold5_oof"]["per_fold"].setdefault(m, {})[fk_name] = _eval_records(recs, prob_key="probs_tta", smooth_windows=(11, 7))["frame"]
        if len(fold_map) == len(V3_MODELS):
            blended = _blend_records([fold_map[m] for m in V3_MODELS])
            oof_recs["ens_v3_all3"].extend(blended)
            summary["kfold5_oof"]["per_fold"].setdefault("ens_v3_all3", {})[fk_name] = _eval_records(blended, prob_key="probs_tta", smooth_windows=(11, 7))["frame"]
        kd_ck = RUNS_ROOT / "v3_kd_student" / fk_name / "bigru_conv_v3" / "best.pt"
        if kd_ck.is_file():
            kd_recs = _infer_v3_records(kd_ck, fsamples, device, vis_dict=vdict, use_mirror_tta=True)
            for r in kd_recs:
                r["fold"] = fk_name
            oof_recs["student_bigru_kd_v3"].extend(kd_recs)
            summary["kfold5_oof"]["per_fold"].setdefault("student_bigru_kd_v3", {})[fk_name] = _eval_records(kd_recs, prob_key="probs_tta", smooth_windows=(11, 7))["frame"]

    for key, recs in oof_recs.items():
        if not recs:
            continue
        raw05 = _eval_records(recs, prob_key="probs_raw", smooth_windows=(1, 1))
        sm05 = _eval_records(recs, prob_key="probs_raw", smooth_windows=(11, 7))
        tta05 = _eval_records(recs, prob_key="probs_tta", smooth_windows=(11, 7))

        # Strict Nested-OOF threshold calibration (fit on 4 other folds, test on held-out fold)
        fold_thrs = {}
        for fi in range(5):
            fk_name = f"fold_{fi}"
            other = [r for r in recs if r.get("fold") != fk_name]
            if not other:
                continue
            yt_g, yp_g, yt_r, yp_r = [], [], [], []
            for r in other:
                sm_g = smooth_probabilities(r["probs_tta"][..., 0:1], r["obs"], 11)[..., 0]
                sm_r = smooth_probabilities(r["probs_tta"][..., 1:2], r["obs"], 7)[..., 0]
                for mi in range(sm_g.shape[0]):
                    mg = r["fk"][mi, :, 0] & r["obs"][mi]
                    if mg.any():
                        yt_g.append((r["ft"][mi, mg, 0] > 0.5).astype(np.int32))
                        yp_g.append(sm_g[mi, mg])
                    mr = r["fk"][mi, :, 1] & r["obs"][mi]
                    if mr.any():
                        yt_r.append((r["ft"][mi, mr, 1] > 0.5).astype(np.int32))
                        yp_r.append(sm_r[mi, mr])
            tg = _best_f1_threshold(np.concatenate(yt_g), np.concatenate(yp_g))
            tr = _best_f1_threshold(np.concatenate(yt_r), np.concatenate(yp_r))
            fold_thrs[fk_name] = (tg, tr)

        nested_cal = _eval_records(recs, prob_key="probs_tta", smooth_windows=(11, 7), fold_thresholds=fold_thrs)
        bucket = "ensembles" if key.startswith("ens_") else "models"
        summary["kfold5_oof"][bucket][key] = {
            "oof_clips": len(recs),
            "raw_at_05": raw05,
            "smooth_at_05": sm05,
            "tta_smooth_at_05": tta05,
            "nested_oof_thresholds": fold_thrs,
            "tta_nested_oof_calibrated": nested_cal,
        }
        if key == "ens_v3_all3":
            f0_only = [r for r in recs if r.get("fold") == "fold_0"]
            nfp, ps = _neg_fp_and_session(f0_only, prob_key="probs_tta", smooth_windows=(11, 7))
            summary["fold0_ens_v3_neg_fp"] = nfp
            summary["fold0_ens_v3_per_session"] = ps

    if (sota_dir / "fold_0" / V3_MODELS[0] / "best.pt").is_file():
        summary["latency_benchmark"] = _benchmark_gpu_latency(sota_dir, winner_cand, device)

    v3_out_dir = RUNS_ROOT / "individual_total_2745_v3"
    v3_out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = v3_out_dir / "benchmark_v3_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle_zip = WORK_DIR / "runs_individual_total_2745_v3.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(summary_path, arcname="benchmark_v3_summary.json")
        if sota_dir.is_dir():
            for fp in sorted(sota_dir.rglob("*")):
                if fp.is_file() and fp.name != "resume_state.pt":
                    zf.write(fp, arcname=fp.relative_to(sota_dir).as_posix())
        kd_dir = RUNS_ROOT / "v3_kd_student"
        if kd_dir.is_dir():
            for fp in sorted(kd_dir.rglob("*")):
                if fp.is_file() and fp.name != "resume_state.pt":
                    zf.write(fp, arcname=f"kd_student/{fp.relative_to(kd_dir).as_posix()}")
        for fp in sorted(WORK_DIR.glob(f"stage1_{winner_cand}_fold_*.pt")):
            zf.write(fp, arcname=f"stage1/{fp.name}")
        for rtag in ("rung0_pose", "rung1_dinov2", "rung1_convnext"):
            rdir = RUNS_ROOT / rtag / "fold_0"
            if rdir.is_dir():
                for fp in sorted(rdir.rglob("eval_val.json")):
                    zf.write(fp, arcname=f"ablations/{rtag}/{fp.relative_to(rdir).as_posix()}")

    print(
        json.dumps(
            {
                "ok": True,
                "fold0_ablations": {k: round(v["tta_smooth_at_05"]["frame"]["macro"]["f1"], 4) for k, v in summary["fold0_ablations"].items()},
                "oof_tta_smooth_f1": {
                    k: round(d["tta_smooth_at_05"]["frame"]["macro"]["f1"], 4)
                    for bucket in ("models", "ensembles")
                    for k, d in summary["kfold5_oof"][bucket].items()
                },
                "latency": summary["latency_benchmark"],
                "bundle_mb": round(bundle_zip.stat().st_size / 1e6, 2),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
