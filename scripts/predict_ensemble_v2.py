"""15-model 5-fold heterogeneous ensemble inference CLI for V2-Full individual behavior."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from mouse_behavior.cli import _sample, write_json
from mouse_behavior.data import INDIVIDUAL_CLASSES, collate_clips, load_clip
from mouse_behavior.engine import load_checkpoint, move_batch, run_model, verify_sampling
from mouse_behavior.features_v2 import decode_hysteresis_events, smooth_probabilities

ENSEMBLE_MODELS = ("tcn_v2", "bilstm_v2", "transformer_v2")


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def parse_thresholds(raw: str) -> list[float]:
    parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) == 1:
        return [parts[0], parts[0]]
    if len(parts) != len(INDIVIDUAL_CLASSES):
        raise ValueError(f"Expected 1 or {len(INDIVIDUAL_CLASSES)} thresholds, got {parts}")
    return parts


def predict_ensemble(
    sample_dir: str | Path,
    runs_root: str | Path,
    device_arg: str = "auto",
    smooth_window: int = 7,
    thresholds: list[float] | None = None,
    low_ratio: float = 0.7,
    min_event_frames: int = 5,
    max_gap: int = 2,
) -> dict:
    device = resolve_device(device_arg)
    runs_root = Path(runs_root)
    ckpt_paths = [
        runs_root / f"fold_{fold_idx}" / model_name / "best.pt"
        for fold_idx in range(5)
        for model_name in ENSEMBLE_MODELS
    ]
    missing = [str(p) for p in ckpt_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing ensemble checkpoints ({len(missing)}): {missing[:3]}")

    first_model, first_ckpt = load_checkpoint(ckpt_paths[0], device)
    first_cfg = first_ckpt["config"]
    data_cfg = dict(first_cfg.get("data", {}))
    for k in ("cache_in_memory", "augment", "train_crop_frames"):
        data_cfg.pop(k, None)
    data_cfg.setdefault("feature_version", "v2")

    clip = load_clip(sample_dir, **data_cfg)
    verify_sampling(torch.from_numpy(clip.timestamps), first_cfg, str(sample_dir))
    batch = move_batch(collate_clips([_sample(clip, use_annotations=False)]), device)

    prob_acc = np.zeros((len(clip.ids), clip.n_frames, len(INDIVIDUAL_CLASSES)), dtype=np.float64)
    with torch.no_grad():
        prob_acc += run_model(first_model, batch, first_cfg)[0].sigmoid().cpu().numpy()
        del first_model
        for ckpt_path in ckpt_paths[1:]:
            model, ckpt = load_checkpoint(ckpt_path, device)
            prob_acc += run_model(model, batch, ckpt["config"])[0].sigmoid().cpu().numpy()
            del model

    probs = (prob_acc / float(len(ckpt_paths))).astype(np.float32)
    if smooth_window > 1:
        probs = smooth_probabilities(probs, clip.observation_mask, smooth_window)

    hi_thr = thresholds if thresholds is not None else [0.5, 0.5]
    lo_thr = [t * float(low_ratio) for t in hi_thr]

    rows = []
    for i, tid in enumerate(clip.ids):
        for t in range(clip.n_frames):
            observed = bool(clip.observation_mask[i, t])
            rows.append(
                {
                    "mouse_id": tid,
                    "frame": t,
                    "time": float(clip.timestamps[t]),
                    "observed": observed,
                    "probabilities": {
                        name: float(probs[i, t, k]) if observed else None
                        for k, name in enumerate(INDIVIDUAL_CLASSES)
                    },
                }
            )

    events = decode_hysteresis_events(
        probs,
        clip.observation_mask,
        clip.timestamps,
        float(clip.metadata["clip"]["fps"]),
        clip.ids,
        INDIVIDUAL_CLASSES,
        hi_thr,
        lo_thr,
        min_frames=int(min_event_frames),
        max_gap=int(max_gap),
    )

    return {
        "task": "individual",
        "ensemble": {
            "num_checkpoints": len(ckpt_paths),
            "folds": list(range(5)),
            "models_per_fold": list(ENSEMBLE_MODELS),
            "smooth_window": int(smooth_window),
            "thresholds": {"grooming": hi_thr[0], "rear_climb": hi_thr[1]},
            "low_thresholds": {"grooming": lo_thr[0], "rear_climb": lo_thr[1]},
            "min_event_frames": int(min_event_frames),
            "max_gap": int(max_gap),
        },
        "source": clip.metadata.get("source", {}),
        "local_track_ids": clip.ids,
        "frame_end_convention": "exclusive",
        "device": str(device),
        "weights": [str(p.resolve()) for p in ckpt_paths],
        "identity_scope": "local input window; no global identity guarantee",
        "frame_predictions": rows,
        "events": events,
        "event_note": "15-model mean probability + temporal smoothing + hysteresis decoding. Missing observations yield null probabilities and split events.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V2-Full 15-model 5-fold ensemble prediction")
    parser.add_argument("--sample", required=True, help="Clip directory (clip.mp4, metadata.json, tracks.json, annotation.json)")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--runs-root", default="runs/individual_total_2745_v2", help="Root directory containing fold_0..4 model checkpoints")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--smooth-window", type=int, default=7)
    parser.add_argument("--thresholds", default="0.5,0.5", help="High thresholds for grooming,rear_climb")
    parser.add_argument("--low-ratio", type=float, default=0.7)
    parser.add_argument("--min-event-frames", type=int, default=5)
    parser.add_argument("--max-gap", type=int, default=2)
    args = parser.parse_args(argv)

    result = predict_ensemble(
        sample_dir=args.sample,
        runs_root=args.runs_root,
        device_arg=args.device,
        smooth_window=args.smooth_window,
        thresholds=parse_thresholds(args.thresholds),
        low_ratio=args.low_ratio,
        min_event_frames=args.min_event_frames,
        max_gap=args.max_gap,
    )
    write_json(args.output, result)
    print(f"Wrote 15-model ensemble prediction ({len(result['events'])} events) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
