"""Predict group behaviors with Group v3 or run blind end-to-end evaluation on F:\\启发式数据集."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mouse_behavior.group_data import (
    DATASET_BEHAVIOR_NAMES,
    LEGACY_TO_DATASET_NAME,
    TARGET_FOLDER_TO_LABEL,
    load_group_clip,
    resample_tracks_10hz,
)
from mouse_behavior.group_id_recovery import (
    RegionOccupancyTracker,
    augment_proposals_with_zone_recovery,
)
from mouse_behavior.group_video import _jaccard
from mouse_behavior.group_video_v3 import (
    GroupV3Bundle,
    decode_video_group_events_v3,
    generate_v3_video_proposals,
    load_v3_physics_bounds,
    predict_video_directory_v3,
    score_proposals_v3,
)

FP_CATEGORIES = ("disjoint_background", "wrong_cls_on_gt", "same_cls_dup", "neg_clip_fp")


def render_v3_overlay(sample_dir: Path, pred_result: dict[str, Any], out_mp4: Path) -> None:
    """Render annotated video overlay with exact dataset behavior folder names & recovered IDs."""
    tracks = json.loads((sample_dir / "tracks.json").read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(sample_dir / "clip.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1024)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    palette = [
        (46, 204, 113),
        (52, 152, 219),
        (230, 126, 34),
        (155, 89, 182),
    ]
    events = pred_result.get("events", [])
    frame_idx = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        active = [ev for ev in events if ev["start_frame"] <= frame_idx <= ev["end_frame"]]
        det_map: dict[int, dict[str, Any]] = {}
        if frame_idx < len(tracks):
            for d in tracks[frame_idx].get("detections", []):
                if d.get("track_id") is not None:
                    det_map[int(d["track_id"])] = d

        for eid, ev in enumerate(active):
            col = palette[eid % len(palette)]
            rec_set = set(ev.get("recovered_mouse_ids") or [])
            pts = []
            for mid in ev["mouse_ids"]:
                d = det_map.get(int(mid))
                if d is None or not d.get("box"):
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
                pts.append(((x1 + x2) // 2, (y1 + y2) // 2))
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                tag = f"ID {mid}{'*' if mid in rec_set else ''}"
                cv2.putText(img, tag, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    cv2.line(img, pts[i], pts[j], col, 1)

        y_off = 30
        if not active:
            cv2.putText(img, f"Frame {frame_idx}: no group event", (18, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (210, 210, 210), 2)
        for ev in active:
            rec_str = f" (+rec:{ev['recovered_mouse_ids']})" if ev.get("recovered_mouse_ids") else ""
            txt = (
                f"{ev['behavior']} | IDs={ev['mouse_ids']}{rec_str} | "
                f"{ev['start_time']:.1f}s-{ev['end_time']:.1f}s conf={ev['confidence']:.2f}"
            )
            cv2.putText(img, txt, (18, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (60, 255, 160), 2)
            y_off += 28
        writer.write(img)
        frame_idx += 1

    cap.release()
    writer.release()


def _new_stats(label: str) -> dict[str, Any]:
    return {
        "mode": label,
        "tp": Counter(),
        "fp": Counter(),
        "fn": Counter(),
        "fp_breakdown": {cat: Counter() for cat in FP_CATEGORIES},
        "fp_examples": {cat: [] for cat in FP_CATEGORIES},
        "jac": defaultdict(list),
        "dt": defaultdict(list),
        "recovered_id_events": 0,
    }


def _accumulate_v3(
    stats: dict[str, Any],
    clip10: Any,
    preds: list[dict[str, Any]],
    gt_cls: str | None,
    gt_mids: list[int] | None,
) -> None:
    for p_ev in preds:
        if p_ev.get("recovered_mouse_ids"):
            stats["recovered_id_events"] += 1
    if gt_cls is not None and gt_mids is not None:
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


def _summarize_v3(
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
    for cname in DATASET_BEHAVIOR_NAMES[1:]:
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
        "mode": st_dict["mode"],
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
        "recovered_id_events": int(st_dict["recovered_id_events"]),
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
        "fp_examples": st_dict["fp_examples"],
    }


def evaluate_end_to_end_heuristic_v3(
    val_root: Path,
    bundle: GroupV3Bundle,
    physics_bounds: dict[str, dict[str, float]],
    *,
    max_neg_clips: int = 120,
) -> dict[str, Any]:
    """Run blind video evaluation on F:\\启发式数据集 comparing with vs without ID recovery."""
    t0 = time.perf_counter()
    prop_hits = Counter()
    prop_totals = Counter()
    proposal_counts: list[int] = []
    class_thresholds = {
        name: float(bundle.fusion.thresholds[idx])
        for idx, name in enumerate(DATASET_BEHAVIOR_NAMES[1:])
    }

    st_with_rec = _new_stats("v3_rules_with_id_recovery")
    st_no_rec = _new_stats("v3_rules_no_id_recovery")
    st_raw = _new_stats("v3_raw_no_rules")

    tracker = RegionOccupancyTracker()

    # 1) 473 Positive Clips
    for folder in sorted(TARGET_FOLDER_TO_LABEL.keys()):
        cdir = val_root / folder
        if not cdir.is_dir():
            continue
        ds_name = LEGACY_TO_DATASET_NAME.get(TARGET_FOLDER_TO_LABEL[folder], folder)
        for sdir in sorted([p for p in cdir.iterdir() if p.is_dir()]):
            try:
                clip = load_group_clip(sdir, require_annotations=True)
            except Exception:
                continue
            clip10 = resample_tracks_10hz(clip)
            gt_mids = [int(m) for m in (clip.annotations[0].get("mouse_ids") or [])]

            base_props = generate_v3_video_proposals(clip10)
            trace = tracker.analyze(clip10)
            rec_props = augment_proposals_with_zone_recovery(clip10, base_props, trace)

            proposal_counts.append(len(rec_props))
            prop_totals[ds_name] += 1
            if any(_jaccard([clip10.ids[idx] for idx in p["member_indices"]], gt_mids) >= 0.5 for p in rec_props):
                prop_hits[ds_name] += 1

            c_rec, f_rec, m_rec = score_proposals_v3(bundle, clip10, rec_props)
            ev_with_rec = decode_video_group_events_v3(
                clip10, rec_props, c_rec, f_rec, m_rec,
                class_thresholds=class_thresholds, enforce_rules=True,
                physics_bounds=physics_bounds, zone_trace=trace,
            )
            ev_raw = decode_video_group_events_v3(
                clip10, rec_props, c_rec, f_rec, m_rec,
                class_thresholds=class_thresholds, enforce_rules=False,
                physics_bounds=physics_bounds, zone_trace=trace,
            )
            n_base = len(base_props)
            ev_no_rec = decode_video_group_events_v3(
                clip10, base_props, c_rec[:n_base], f_rec[:n_base], m_rec[:n_base],
                class_thresholds=class_thresholds, enforce_rules=True,
                physics_bounds=physics_bounds, zone_trace=None,
            )

            _accumulate_v3(st_with_rec, clip10, ev_with_rec, ds_name, gt_mids)
            _accumulate_v3(st_no_rec, clip10, ev_no_rec, ds_name, gt_mids)
            _accumulate_v3(st_raw, clip10, ev_raw, ds_name, gt_mids)

    # 2) Non-target Negative Clips (aligned with predict_group_video.py scope)
    neg_checked = 0
    neg_folders = ["Together", "Isolation", "Moving", "Static", "Grooming", "Rearing"]
    for nf in neg_folders:
        if neg_checked >= max_neg_clips:
            break
        fdir = val_root / nf
        if not fdir.is_dir():
            continue
        for sdir in sorted([p for p in fdir.iterdir() if p.is_dir()])[:20]:
            if neg_checked >= max_neg_clips:
                break
            try:
                clip = load_group_clip(sdir, require_annotations=False)
            except Exception:
                continue
            if clip.frame_count < 85 or len(clip.ids) < 3:
                continue
            neg_checked += 1
            clip10 = resample_tracks_10hz(clip)
            base_props = generate_v3_video_proposals(clip10)
            trace = tracker.analyze(clip10)
            rec_props = augment_proposals_with_zone_recovery(clip10, base_props, trace)
            proposal_counts.append(len(rec_props))
            c_rec, f_rec, m_rec = score_proposals_v3(bundle, clip10, rec_props)
            ev_with_rec = decode_video_group_events_v3(
                clip10, rec_props, c_rec, f_rec, m_rec,
                class_thresholds=class_thresholds, enforce_rules=True,
                physics_bounds=physics_bounds, zone_trace=trace,
            )
            ev_raw = decode_video_group_events_v3(
                clip10, rec_props, c_rec, f_rec, m_rec,
                class_thresholds=class_thresholds, enforce_rules=False,
                physics_bounds=physics_bounds, zone_trace=trace,
            )
            n_base = len(base_props)
            ev_no_rec = decode_video_group_events_v3(
                clip10, base_props, c_rec[:n_base], f_rec[:n_base], m_rec[:n_base],
                class_thresholds=class_thresholds, enforce_rules=True,
                physics_bounds=physics_bounds, zone_trace=None,
            )
            _accumulate_v3(st_with_rec, clip10, ev_with_rec, None, None)
            _accumulate_v3(st_no_rec, clip10, ev_no_rec, None, None)
            _accumulate_v3(st_raw, clip10, ev_raw, None, None)

    focused_cats = ("wrong_cls_on_gt", "same_cls_dup", "neg_clip_fp")
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "schema": "group_v3_video_eval_summary_v1",
        "elapsed_s": elapsed_s,
        "behavior_names": list(DATASET_BEHAVIOR_NAMES),
        "strict_with_id_recovery": _summarize_v3(
            st_with_rec, class_thresholds=class_thresholds, prop_hits=prop_hits,
            prop_totals=prop_totals, neg_checked=neg_checked, proposal_counts=proposal_counts,
            fp_categories=FP_CATEGORIES,
        ),
        "annotated_focused_with_id_recovery": _summarize_v3(
            st_with_rec, class_thresholds=class_thresholds, prop_hits=prop_hits,
            prop_totals=prop_totals, neg_checked=neg_checked, proposal_counts=proposal_counts,
            fp_categories=focused_cats,
        ),
        "strict_no_id_recovery": _summarize_v3(
            st_no_rec, class_thresholds=class_thresholds, prop_hits=prop_hits,
            prop_totals=prop_totals, neg_checked=neg_checked, proposal_counts=proposal_counts,
            fp_categories=FP_CATEGORIES,
        ),
        "annotated_focused_no_id_recovery": _summarize_v3(
            st_no_rec, class_thresholds=class_thresholds, prop_hits=prop_hits,
            prop_totals=prop_totals, neg_checked=neg_checked, proposal_counts=proposal_counts,
            fp_categories=focused_cats,
        ),
        "raw_no_rules": _summarize_v3(
            st_raw, class_thresholds=class_thresholds, prop_hits=prop_hits,
            prop_totals=prop_totals, neg_checked=neg_checked, proposal_counts=proposal_counts,
            fp_categories=FP_CATEGORIES,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Group v3 blind video predictor and heuristic evaluator.")
    parser.add_argument("--model-dir", default=str(PROJECT_ROOT / "runs" / "group_v3"))
    parser.add_argument("--stats-json", default=str(PROJECT_ROOT / "runs" / "group_v3" / "cache" / "train_physics_stats.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--sample", default="")
    parser.add_argument("--overlay", default="")
    parser.add_argument("--eval-heuristic", action="store_true")
    parser.add_argument("--heuristic-root", default=r"F:\启发式数据集")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    dev = torch.device(args.device)
    bundle = GroupV3Bundle.load(
        args.model_dir, device=dev, precision=args.precision, compile_models=args.compile
    )
    physics_bounds = load_v3_physics_bounds(args.stats_json)

    if args.eval_heuristic:
        res = evaluate_end_to_end_heuristic_v3(Path(args.heuristic_root), bundle, physics_bounds)
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        s = res["strict_with_id_recovery"]
        f = res["annotated_focused_with_id_recovery"]
        print(
            f"V3 Blind Eval done in {res['elapsed_s']}s | "
            f"Strict P={s['micro_precision']} R={s['micro_recall']} F1={s['micro_f1']} MacroF1={s['macro_event_f1']} | "
            f"Focused P={f['micro_precision']} R={f['micro_recall']} F1={f['micro_f1']} MacroF1={f['macro_event_f1']}",
            flush=True,
        )
        return 0

    if not args.sample:
        raise ValueError("Provide either --sample <clip_dir> or --eval-heuristic")
    sample_dir = Path(args.sample)
    pred = predict_video_directory_v3(sample_dir, bundle, physics_bounds=physics_bounds)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.overlay:
        render_v3_overlay(sample_dir, pred, Path(args.overlay))
    print(f"Predicted {len(pred['events'])} events -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
