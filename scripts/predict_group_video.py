"""End-to-end group behavior video prediction CLI and F:\\启发式数据集 detector evaluation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mouse_behavior.group_data import (
    GROUP_LABEL_NAMES,
    TARGET_FOLDER_TO_LABEL,
    load_group_clip,
    resample_tracks_10hz,
)
from mouse_behavior.group_models import build_group_v2_model
from mouse_behavior.group_features import extract_subgroup_tensors
from mouse_behavior.group_video import (
    _jaccard,
    collate_feature_dicts,
    decode_video_group_events,
    generate_video_proposals,
    load_physics_bounds,
    predict_video_directory,
)


def _apply_clip_calibration(logits: torch.Tensor, mdl: torch.nn.Module) -> torch.Tensor:
    temp = getattr(mdl, "_calib_temperature", None)
    bias = getattr(mdl, "_calib_logit_bias", None)
    if temp is not None:
        logits = logits / float(temp)
    if bias is not None:
        bias_t = torch.as_tensor(bias, dtype=logits.dtype, device=logits.device)
        logits = logits + bias_t
    return torch.softmax(logits, dim=-1)


def load_models_from_checkpoints(
    ckpt_paths: list[str | Path],
    device: torch.device,
) -> tuple[list[torch.nn.Module], dict[str, float]]:
    models: list[torch.nn.Module] = []
    thr_accum = np.zeros(4, dtype=np.float32)
    thr_cnt = 0
    for p in ckpt_paths:
        ckpt = torch.load(p, map_location=device, weights_only=False)
        mdl = build_group_v2_model(ckpt["model_name"], **ckpt.get("model_kwargs", {})).to(device)
        mdl.load_state_dict(ckpt["state_dict"])
        mdl.eval()
        cal = ckpt.get("oof_calibration") if isinstance(ckpt.get("oof_calibration"), dict) else {}
        temp = cal.get("temperature", ckpt.get("temperature"))
        bias = cal.get("prior_offset", ckpt.get("logit_bias"))
        if temp is not None:
            mdl._calib_temperature = float(temp)
        if bias is not None:
            mdl._calib_logit_bias = np.asarray(bias, dtype=np.float32)
        models.append(mdl)
        if ckpt.get("oof_thresholds") is not None:
            thr_accum += np.asarray(ckpt["oof_thresholds"], dtype=np.float32)
            thr_cnt += 1
    if thr_cnt > 0:
        avg_thr = thr_accum / thr_cnt
        thr_dict = {name: float(avg_thr[i]) for i, name in enumerate(GROUP_LABEL_NAMES[1:])}
    else:
        thr_dict = {name: 0.45 for name in GROUP_LABEL_NAMES[1:]}
    return models, thr_dict


def render_video_overlay(sample_dir: Path, result: dict[str, Any], out_mp4: Path) -> None:
    import cv2

    video_path = sample_dir / "clip.mp4"
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    clip = load_group_clip(sample_dir, require_annotations=False)
    id_to_idx = {tid: i for i, tid in enumerate(clip.ids)}

    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or clip.fps)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    colors = {
        "aggregation": (0, 200, 255),
        "huddle": (0, 140, 255),
        "synchrony": (0, 230, 100),
        "dispersion": (255, 100, 220),
    }

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        active_events = [
            ev for ev in result["events"]
            if ev["start_frame"] <= frame_idx <= ev["end_frame"]
        ]
        y_text = 32
        for ev in active_events:
            col = colors.get(ev["behavior"], (255, 255, 255))
            pts = []
            for tid in ev["mouse_ids"]:
                idx = id_to_idx.get(tid)
                if idx is None or frame_idx >= clip.frame_count:
                    continue
                if clip.box_valid[idx, frame_idx]:
                    x1, y1, x2, y2 = [int(round(v)) for v in clip.boxes[idx, frame_idx]]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    pts.append((cx, cy))
                    cv2.putText(frame, f"ID:{tid}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    cv2.line(frame, pts[i], pts[j], col, 1)
            label = f"{ev['behavior']} | mice={ev['mouse_ids']} | conf={ev['confidence']:.2f}"
            cv2.putText(frame, label, (20, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)
            y_text += 30
        writer.write(frame)
        frame_idx += 1
    cap.release()
    writer.release()


@torch.no_grad()
def _infer_proposals_once(
    proposals: list[dict[str, Any]],
    models: list[torch.nn.Module],
    device: torch.device,
    batch_size: int = 32,
    model_weights: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feat_dicts = [extract_subgroup_tensors(p) for p in proposals]
    max_t = max(int(x["node_feats"].shape[1]) for x in feat_dicts)
    max_k = max(int(x["node_feats"].shape[0]) for x in feat_dicts)
    if model_weights is None:
        weights = [1.0 / len(models)] * len(models)
    else:
        w_sum = sum(model_weights)
        weights = [float(w) / max(w_sum, 1e-8) for w in model_weights]
    c_list, f_list, m_list = [], [], []
    for st in range(0, len(feat_dicts), batch_size):
        chunk = feat_dicts[st:st + batch_size]
        batch_dev = {k: v.to(device) for k, v in collate_feature_dicts(chunk).items()}
        c_sum = f_sum = m_sum = None
        for mdl, w in zip(models, weights):
            mdl.eval()
            out = mdl(
                batch_dev["node_feats"], batch_dev["edge_feats"], batch_dev["hyper_feats"],
                batch_dev["node_mask"], batch_dev["time_mask"], batch_dev["mouse_mask"], batch_dev["duration_s"],
            )
            cp = _apply_clip_calibration(out["clip_logits"], mdl).cpu().numpy() * w
            fp = torch.softmax(out["frame_logits"], dim=-1).cpu().numpy() * w
            mp = torch.sigmoid(out["member_logits"]).cpu().numpy() * w
            c_sum = cp if c_sum is None else c_sum + cp
            f_sum = fp if f_sum is None else f_sum + fp
            m_sum = mp if m_sum is None else m_sum + mp
        fp_pad = np.zeros((len(chunk), max_t, f_sum.shape[-1]), dtype=np.float32)
        fp_pad[:, : f_sum.shape[1]] = f_sum
        mp_pad = np.zeros((len(chunk), max_k), dtype=np.float32)
        mp_pad[:, : m_sum.shape[1]] = m_sum
        c_list.append(c_sum)
        f_list.append(fp_pad)
        m_list.append(mp_pad)
    return np.concatenate(c_list, axis=0), np.concatenate(f_list, axis=0), np.concatenate(m_list, axis=0)


FP_CATEGORIES = ("disjoint_background", "wrong_cls_on_gt", "same_cls_dup", "neg_clip_fp")


def _new_mode_stats(enforce: bool) -> dict[str, Any]:
    return {
        "enforce": enforce,
        "tp": Counter(),
        "fp": Counter(),
        "fn": Counter(),
        "fp_breakdown": {cat: Counter() for cat in FP_CATEGORIES},
        "fp_examples": {cat: [] for cat in FP_CATEGORIES},
        "jac": defaultdict(list),
        "dt": defaultdict(list),
    }


def _accumulate_mode(
    stats: dict[str, Any],
    clip10: Any,
    proposals: list[dict[str, Any]],
    c_probs: np.ndarray,
    f_probs: np.ndarray,
    m_probs: np.ndarray,
    class_thresholds: dict[str, float],
    *,
    enforce_rules: bool,
    physics_bounds: dict[str, dict[str, float]] | None,
    gt_cls: str | None,
    gt_mids: list[int] | None,
    save_dir: Path | None = None,
    saved_samples: set[str] | None = None,
    clip_name: str = "",
) -> None:
    preds = (
        decode_video_group_events(
            clip10, proposals, c_probs, f_probs, m_probs,
            class_thresholds=class_thresholds,
            enforce_rules=enforce_rules,
            physics_bounds=physics_bounds,
        )
        if proposals else []
    )
    if gt_cls is not None and gt_mids is not None:
        if save_dir is not None and saved_samples is not None and gt_cls not in saved_samples and preds:
            saved_samples.add(gt_cls)
            res = {
                "clip_id": clip10.clip_id, "session_id": clip10.session_id,
                "duration_s": round(clip10.duration_s, 3), "events": preds,
            }
            (save_dir / f"{gt_cls}_{clip_name}.json").write_text(
                json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        gt_set = set(gt_mids)
        matched_gt = False
        for p_ev in preds:
            jac = _jaccard(p_ev["mouse_ids"], gt_mids)
            p_set = set(p_ev["mouse_ids"])
            ov_gt = len(p_set & gt_set) / max(1, min(len(p_set), len(gt_set)))
            inter = max(0.0, min(p_ev["end_time"], clip10.duration_s) - max(p_ev["start_time"], 0.0))
            union = max(1e-6, max(p_ev["end_time"], clip10.duration_s) - min(p_ev["start_time"], 0.0))
            if p_ev["behavior"] == gt_cls and not matched_gt and jac >= 0.5 and (inter / union) >= 0.25:
                matched_gt = True
                stats["tp"][gt_cls] += 1
                stats["jac"][gt_cls].append(jac)
                stats["dt"][gt_cls].append(0.5 * (abs(p_ev["start_time"]) + abs(p_ev["end_time"] - clip10.duration_s)))
                continue

            pred_cls = p_ev["behavior"]
            stats["fp"][pred_cls] += 1
            on_gt_mice = (jac >= 0.25) or (ov_gt >= 0.50)
            if pred_cls == gt_cls and on_gt_mice:
                fp_cat = "same_cls_dup"
            elif pred_cls != gt_cls and on_gt_mice:
                fp_cat = "wrong_cls_on_gt"
            else:
                fp_cat = "disjoint_background"
            stats["fp_breakdown"][fp_cat][pred_cls] += 1
            if len(stats["fp_examples"][fp_cat]) < 25:
                stats["fp_examples"][fp_cat].append({
                    "clip_id": clip10.clip_id,
                    "gt_cls": gt_cls,
                    "pred_cls": pred_cls,
                    "start_time": p_ev["start_time"],
                    "end_time": p_ev["end_time"],
                    "duration_s": p_ev["duration_s"],
                    "confidence": p_ev["confidence"],
                    "jac_gt": round(jac, 3),
                    "ov_gt": round(ov_gt, 3),
                })
        if not matched_gt:
            stats["fn"][gt_cls] += 1
    else:
        for p_ev in preds:
            pred_cls = p_ev["behavior"]
            stats["fp"][pred_cls] += 1
            stats["fp_breakdown"]["neg_clip_fp"][pred_cls] += 1
            if len(stats["fp_examples"]["neg_clip_fp"]) < 25:
                stats["fp_examples"]["neg_clip_fp"].append({
                    "clip_id": clip10.clip_id,
                    "gt_cls": None,
                    "pred_cls": pred_cls,
                    "start_time": p_ev["start_time"],
                    "end_time": p_ev["end_time"],
                    "duration_s": p_ev["duration_s"],
                    "confidence": p_ev["confidence"],
                })


def _summarize_mode(
    st_dict: dict[str, Any],
    *,
    class_thresholds: dict[str, float],
    prop_hits: Counter,
    prop_totals: Counter,
    neg_checked: int,
    proposal_counts: list[int],
    fp_categories: tuple[str, ...],
) -> dict[str, Any]:
    per_class: dict[str, Any] = {}
    f1_list, prop_rec_list = [], []
    tot_tp = tot_fp = tot_fn = 0
    for cname in GROUP_LABEL_NAMES[1:]:
        c_tp = int(st_dict["tp"][cname])
        c_fp = int(sum(st_dict["fp_breakdown"][cat][cname] for cat in fp_categories))
        c_fn = int(st_dict["fn"][cname])
        tot_tp += c_tp
        tot_fp += c_fp
        tot_fn += c_fn
        prec = c_tp / max(1, c_tp + c_fp)
        rec = c_tp / max(1, c_tp + c_fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        p_rec = prop_hits[cname] / max(1, prop_totals[cname])
        f1_list.append(f1)
        prop_rec_list.append(p_rec)
        per_class[cname] = {
            "gt_clips": int(prop_totals[cname]),
            "proposal_recall_jac05": round(p_rec, 4),
            "tp": c_tp, "fp": c_fp, "fn": c_fn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "mean_member_jaccard": round(float(np.mean(st_dict["jac"][cname])), 4) if st_dict["jac"][cname] else 0.0,
            "mean_boundary_err_s": round(float(np.mean(st_dict["dt"][cname])), 3) if st_dict["dt"][cname] else 0.0,
            "fp_breakdown": {cat: int(st_dict["fp_breakdown"][cat][cname]) for cat in fp_categories},
        }
    micro_prec = tot_tp / max(1, tot_tp + tot_fp)
    micro_rec = tot_tp / max(1, tot_tp + tot_fn)
    micro_f1 = (2 * micro_prec * micro_rec / (micro_prec + micro_rec)) if (micro_prec + micro_rec) > 0 else 0.0
    prop_arr = np.asarray(proposal_counts, dtype=np.float32) if proposal_counts else np.zeros(1, dtype=np.float32)
    return {
        "enforce_rules": st_dict["enforce"],
        "thresholds": class_thresholds,
        "positive_clips_evaluated": int(sum(prop_totals.values())),
        "negative_clips_evaluated": int(neg_checked),
        "macro_proposal_recall_jac05": round(float(np.mean(prop_rec_list)), 4),
        "macro_event_f1": round(float(np.mean(f1_list)), 4),
        "micro_precision": round(micro_prec, 4),
        "micro_recall": round(micro_rec, 4),
        "micro_f1": round(micro_f1, 4),
        "total_tp": tot_tp,
        "total_fp": tot_fp,
        "total_fn": tot_fn,
        "fp_breakdown_totals": {
            cat: int(sum(st_dict["fp_breakdown"][cat].values())) for cat in fp_categories
        },
        "proposals_per_clip": {
            "median": round(float(np.median(prop_arr)), 2),
            "mean": round(float(np.mean(prop_arr)), 2),
            "p90": round(float(np.percentile(prop_arr, 90)), 2),
            "max": int(np.max(prop_arr)),
        },
        "per_class": per_class,
    }


def evaluate_end_to_end_heuristic(
    val_root: Path,
    models: list[torch.nn.Module],
    device: torch.device,
    class_thresholds: dict[str, float],
    out_dir: Path,
    *,
    physics_bounds: dict[str, dict[str, float]] | None = None,
    model_weights: list[float] | None = None,
    max_neg_clips: int = 120,
) -> dict[str, Any]:
    """Run single-pass blind video detection across all 473 positive + negative clips in F:\\启发式数据集."""
    prop_hits = Counter()
    prop_totals = Counter()
    proposal_counts: list[int] = []
    modes = {
        "strict_biological_rules": _new_mode_stats(True),
        "raw_model_events": _new_mode_stats(False),
    }
    sample_preds_dir = out_dir / "sample_predictions"
    sample_preds_dir.mkdir(parents=True, exist_ok=True)
    saved_samples: set[str] = set()

    for folder, gt_cls in TARGET_FOLDER_TO_LABEL.items():
        cdir = val_root / folder
        if not cdir.is_dir():
            continue
        for sdir in sorted([p for p in cdir.iterdir() if p.is_dir()]):
            clip = load_group_clip(sdir, require_annotations=True)
            clip10 = resample_tracks_10hz(clip)
            gt_mids = [int(m) for m in (clip.annotations[0].get("mouse_ids") or [])]
            props = generate_video_proposals(clip10)
            proposal_counts.append(len(props))
            prop_totals[gt_cls] += 1
            if max((_jaccard(p["mouse_ids"], gt_mids) for p in props), default=0.0) >= 0.5:
                prop_hits[gt_cls] += 1

            if props:
                c_p, f_p, m_p = _infer_proposals_once(props, models, device, model_weights=model_weights)
            else:
                c_p = np.zeros((0, 5), np.float32)
                f_p = np.zeros((0, 1, 5), np.float32)
                m_p = np.zeros((0, 1), np.float32)

            for m_key, st_dict in modes.items():
                _accumulate_mode(
                    st_dict, clip10, props, c_p, f_p, m_p, class_thresholds,
                    enforce_rules=st_dict["enforce"],
                    physics_bounds=physics_bounds,
                    gt_cls=gt_cls, gt_mids=gt_mids,
                    save_dir=sample_preds_dir if m_key == "strict_biological_rules" else None,
                    saved_samples=saved_samples if m_key == "strict_biological_rules" else None,
                    clip_name=sdir.name,
                )

    neg_checked = 0
    for folder in ("Together", "Isolation", "Moving", "Static"):
        cdir = val_root / folder
        if not cdir.is_dir():
            continue
        for sdir in sorted([p for p in cdir.iterdir() if p.is_dir()])[: max_neg_clips // 4]:
            try:
                clip = load_group_clip(sdir, require_annotations=False)
                clip10 = resample_tracks_10hz(clip)
            except Exception:
                continue
            neg_checked += 1
            props = generate_video_proposals(clip10)
            proposal_counts.append(len(props))
            if props:
                c_p, f_p, m_p = _infer_proposals_once(props, models, device, model_weights=model_weights)
                for st_dict in modes.values():
                    _accumulate_mode(
                        st_dict, clip10, props, c_p, f_p, m_p, class_thresholds,
                        enforce_rules=st_dict["enforce"],
                        physics_bounds=physics_bounds,
                        gt_cls=None, gt_mids=None,
                    )

    strict_full = _summarize_mode(
        modes["strict_biological_rules"],
        class_thresholds=class_thresholds,
        prop_hits=prop_hits,
        prop_totals=prop_totals,
        neg_checked=neg_checked,
        proposal_counts=proposal_counts,
        fp_categories=FP_CATEGORIES,
    )
    annotated_focused = _summarize_mode(
        modes["strict_biological_rules"],
        class_thresholds=class_thresholds,
        prop_hits=prop_hits,
        prop_totals=prop_totals,
        neg_checked=0,
        proposal_counts=proposal_counts,
        fp_categories=("wrong_cls_on_gt", "same_cls_dup"),
    )
    raw_full = _summarize_mode(
        modes["raw_model_events"],
        class_thresholds=class_thresholds,
        prop_hits=prop_hits,
        prop_totals=prop_totals,
        neg_checked=neg_checked,
        proposal_counts=proposal_counts,
        fp_categories=FP_CATEGORIES,
    )

    forensic_fp = {
        "fp_breakdown_totals": strict_full["fp_breakdown_totals"],
        "per_class_fp_breakdown": {
            cname: strict_full["per_class"][cname]["fp_breakdown"]
            for cname in GROUP_LABEL_NAMES[1:]
        },
        "proposals_per_clip": strict_full["proposals_per_clip"],
        "sample_fp_cases": modes["strict_biological_rules"]["fp_examples"],
    }

    return {
        "strict_biological_rules": strict_full,
        "annotated_focused": annotated_focused,
        "raw_model_events": raw_full,
        "physics_bounds": physics_bounds,
        "forensic_fp_summary": forensic_fp,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Group behavior video recognition CLI & Heuristic Val evaluator.")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="One or more trained .pt checkpoints (ensembled).")
    parser.add_argument("--sample", help="Single sample directory (metadata.json + tracks.json + optional clip.mp4).")
    parser.add_argument("--output", help="Output JSON path for single sample prediction.")
    parser.add_argument("--render-video", help="Optional output mp4 overlay path for --sample.")
    parser.add_argument("--eval-heuristic", action="store_true", help="Evaluate end-to-end on F:\\启发式数据集.")
    parser.add_argument("--val-root", default=r"F:\启发式数据集")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "group_v2"))
    parser.add_argument("--stats-json", default=None, help="Path to Train train_physics_stats.json for gate calibration.")
    parser.add_argument("--weights", nargs="*", type=float, default=None, help="Optional per-checkpoint ensemble weights.")
    parser.add_argument("--thresholds", nargs=4, type=float, default=None, help="Optional 4-class Train-OOF thresholds (agg huddle sync disp).")
    parser.add_argument("--summary-name", default="video_eval_summary.json", help="Output summary JSON filename.")
    parser.add_argument("--no-rules", action="store_true", help="Disable Train-calibrated physical post-filter.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    stats_path = Path(args.stats_json) if args.stats_json else (out_dir / "cache" / "train_physics_stats.json")
    physics_bounds = load_physics_bounds(stats_path if stats_path.is_file() else None)

    device = torch.device(args.device)
    models, thr_dict = load_models_from_checkpoints(args.checkpoints, device)
    if args.thresholds is not None:
        thr_dict = {name: float(args.thresholds[i]) for i, name in enumerate(GROUP_LABEL_NAMES[1:])}
    model_weights = list(args.weights) if args.weights else None
    if model_weights is not None and len(model_weights) != len(models):
        parser.error(f"--weights count ({len(model_weights)}) must match --checkpoints count ({len(models)})")

    if args.sample:
        res = predict_video_directory(
            args.sample,
            models,
            device,
            class_thresholds=thr_dict,
            enforce_rules=not args.no_rules,
            physics_bounds=physics_bounds,
        )
        out_json = Path(args.output) if args.output else out_dir / "sample_prediction.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if args.render_video:
            render_video_overlay(Path(args.sample), res, Path(args.render_video))
            print(f"Rendered overlay video to {args.render_video}")
        return 0

    if args.eval_heuristic:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = evaluate_end_to_end_heuristic(
            Path(args.val_root),
            models,
            device,
            thr_dict,
            out_dir,
            physics_bounds=physics_bounds,
            model_weights=model_weights,
        )
        forensic_fp = payload.pop("forensic_fp_summary")
        strict_res = payload["strict_biological_rules"]
        focused_res = payload["annotated_focused"]
        raw_res = payload["raw_model_events"]
        summary_path = out_dir / args.summary_name
        summary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        fp_name = "forensic_fp_summary.json" if args.summary_name == "video_eval_summary.json" else f"forensic_{args.summary_name}"
        (out_dir / fp_name).write_text(
            json.dumps(forensic_fp, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("=== END-TO-END VIDEO DETECTION (F:\\启发式数据集, NO GT mouse_ids) ===")
        print(f"Stage-1 proposals/clip: {strict_res['proposals_per_clip']}")
        print(f"FP Breakdown (strict): {strict_res['fp_breakdown_totals']}")
        for tag, r in (
            ("Strict Full-Clip Rules", strict_res),
            ("Annotated-Focused (GT-overlap)", focused_res),
            ("Raw Model Events", raw_res),
        ):
            print(
                f"\n[{tag}] Macro Proposal Recall={r['macro_proposal_recall_jac05']:.4f} | "
                f"Macro Event F1={r['macro_event_f1']:.4f} | "
                f"Micro P={r['micro_precision']:.4f} R={r['micro_recall']:.4f} F1={r['micro_f1']:.4f}"
            )
            for cname, pc in r["per_class"].items():
                print(
                    f"  {cname:12s}: PropRec={pc['proposal_recall_jac05']:.3f} | "
                    f"P={pc['precision']:.3f} R={pc['recall']:.3f} F1={pc['f1']:.3f} | "
                    f"Jac={pc['mean_member_jaccard']:.3f} dT={pc['mean_boundary_err_s']:.2f}s "
                    f"(TP={pc['tp']} FP={pc['fp']} FN={pc['fn']})"
                )
        return 0

    parser.error("Specify either --sample or --eval-heuristic")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
