"""Command-line entry points; inspect/smoke never claim to train behavior."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import torch

from .data import (FEATURE_DIM, GROUP_CLASSES, INDIVIDUAL_CLASSES, KEYPOINT_NAMES,
                   build_supervision, collate_clips, event_span, load_clip, read_json)
from .engine import (decode_groups, evaluate, load_checkpoint, make_model, move_batch,
                     run_model, seed_everything, train, verify_sampling)
from .features_v2 import decode_hysteresis_events, smooth_probabilities


def write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _sample(clip, entry: dict | None = None, use_annotations: bool = True) -> dict:
    sample = clip.tensors()
    sample.update(build_supervision(clip if use_annotations else replace(clip, annotations=[]), entry or {}))
    sample["sample_id"], sample["ids"] = clip.directory.name, clip.ids
    return sample


def inspect_sample(directory: str | Path) -> dict:
    clip = load_clip(directory)
    labels = build_supervision(clip, {"label_granularity": "clip_presence"})
    counts = []
    for i, tid in enumerate(clip.ids):
        mask = clip.observation_mask[i]
        counts.append({"track_id": tid, "observed_frames": int(mask.sum()), "total_frames": clip.n_frames,
                       "observed_fraction": float(mask.mean()), "missing_frames": np.flatnonzero(~mask).tolist()})
    probe = None
    if shutil.which("ffprobe"):
        command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                   "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames,duration", "-of", "json",
                   str(clip.directory / "clip.mp4")]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
        probe = json.loads(completed.stdout)
    report = {
        "sample_directory": str(clip.directory), "video": clip.metadata["clip"], "ffprobe": probe,
        "source": clip.metadata.get("source", {}), "track_ids": clip.ids,
        "keypoint_order_in_file": clip.metadata["pose"]["keypoint_names"],
        "keypoint_order_in_model": list(KEYPOINT_NAMES), "point_permutation": clip.point_permutation,
        "raw_coordinate_system": clip.metadata["tracks"]["coordinate_system"],
        "input_features_shape": list(clip.features.shape), "point_tensor_shape": list(clip.xy.shape),
        "tracks": counts, "annotated_behaviors": [e.get("behavior") for e in clip.annotations],
        "internal_half_open_event_intervals": [list(event_span(e, clip.n_frames)) for e in clip.annotations],
        "known_individual_clip_labels": int(labels["clip_known"].sum()),
        "known_individual_frame_labels": int(labels["frame_known"].sum()),
        "known_group_events": int(labels["group_target"]["members"].shape[0]),
        "ignored_for_current_targets": labels["ignored_behaviors"],
        "raw_files_sha256": {name: hashlib.sha256((clip.directory / name).read_bytes()).hexdigest()
                             for name in ("clip.mp4", "metadata.json", "tracks.json", "annotation.json")},
        "warnings": clip.warnings,
        "interpretation": "A label for another behavior does not establish positives or negatives for the selected six targets.",
    }
    return report


def smoke(directory: str | Path) -> dict:
    """Real-input interface/backprop checks, no behavior training or accuracy."""
    seed_everything(7)
    torch.set_num_threads(2)
    clip = load_clip(directory)
    sample = _sample(clip)
    batch = collate_clips([sample])
    configs = [{"task": "individual", "model": {"name": name}, "time": {"context_frames": 61}}
               for name in ("tcn", "multiscale_tcn", "bilstm", "transformer")]
    configs += [{"task": "group", "model": {"name": name, "num_queries": 6}}
                for name in ("skeletr_mouse_base", "skeletr_mouse_relative")]
    results = []
    for config in configs:
        model = make_model(config).eval()
        output = run_model(model, batch, config)
        tensors = list(output.values()) if isinstance(output, dict) else [output]
        floats = [x for x in tensors if x.is_floating_point()]
        if not all(bool(torch.isfinite(x).all()) for x in floats):
            raise AssertionError("Non-finite smoke output")
        # A numerical probe, deliberately not a fabricated behavior label.
        probe_loss = sum(x.square().mean() for x in floats)
        probe_loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
            raise AssertionError("Invalid backward gradients")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "untrained_state_for_roundtrip_test.pt"
            torch.save(model.state_dict(), path)
            clone = make_model(config).eval()
            clone.load_state_dict(torch.load(path, weights_only=True))
            with torch.no_grad():
                again = run_model(clone, batch, config)
            diffs = [float((output[k] - again[k]).detach().abs().max()) for k in output if output[k].is_floating_point()] if isinstance(output, dict) else [float((output - again).detach().abs().max())]
        results.append({"model": config["model"]["name"], "parameters": sum(p.numel() for p in model.parameters()),
                        "output_shapes": {k: list(v.shape) for k, v in output.items()} if isinstance(output, dict) else list(output.shape),
                        "finite_forward": True, "finite_backward": True,
                        "has_nonzero_gradient": any(bool((g != 0).any()) for g in gradients),
                        "state_roundtrip_max_error": max(diffs)})
    return {"kind": "untrained_engineering_smoke_test", "torch_version": str(torch.__version__),
            "device": "cpu", "sample": str(clip.directory), "models": results,
            "known_target_labels": int(sample["clip_known"].sum() + sample["frame_known"].sum()),
            "ignored_annotations": sample["ignored_behaviors"],
            "behavior_accuracy_evaluated": False, "trained_weights_created": False}


def make_manifest(root: str | Path, output: str | Path) -> dict:
    root, output = Path(root).resolve(), Path(output).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if output.exists():
        raise FileExistsError(f"Manifest exists; use a new path: {output}")
    samples = []
    for path in sorted(root.rglob("tracks.json")):
        directory = path.parent
        missing = [n for n in ("clip.mp4", "metadata.json", "annotation.json") if not (directory / n).is_file()]
        if missing:
            raise FileNotFoundError(f"{directory}: missing {missing}")
        meta = read_json(directory / "metadata.json")
        relative = directory.relative_to(root)
        samples.append({"sample_id": str(relative) if str(relative) != "." else root.name,
                        "directory": str(directory), "split": "unassigned",
                        "session_id": meta.get("source", {}).get("video_filename", "REPLACE_WITH_RECORDING_SESSION"),
                        "arena_id": "VERIFY_ARENA", "annotation_end": "inclusive",
                        "label_granularity": "clip_presence", "complete_group_annotation": False,
                        "individual_coverage": []})
    if not samples:
        raise ValueError("No four-file sample folders found")
    manifest = {"schema_version": "mouse_behavior_manifest_v1", "samples": samples}
    write_json(output, manifest)
    return {"manifest": str(output), "samples": len(samples),
            "next_step": "Review session/arena, labels, coverage and split. Entries remain unassigned until reviewed."}


def _events_from_probabilities(probability: np.ndarray, valid: np.ndarray, times: np.ndarray,
                               fps: float, ids: list[int], threshold: float | list[float]) -> list[dict]:
    events = []
    thresholds = [float(threshold)] * len(INDIVIDUAL_CLASSES) if isinstance(threshold, (int, float)) else [float(x) for x in threshold]
    for i, tid in enumerate(ids):
        for k, name in enumerate(INDIVIDUAL_CLASSES):
            active = valid[i] & (probability[i, :, k] >= thresholds[k])
            extended = np.pad(active, (1, 1), constant_values=False).astype(np.int8)
            starts, ends = np.flatnonzero(np.diff(extended) == 1), np.flatnonzero(np.diff(extended) == -1)
            for start, end in zip(starts.tolist(), ends.tolist()):
                end_time = float(times[end]) if end < len(times) else float(times[-1] + 1 / fps)
                events.append({"behavior": name, "mouse_ids": [tid], "start_frame": start,
                               "end_frame_exclusive": end, "start_time": float(times[start]), "end_time": end_time,
                               "mean_probability": float(probability[i, start:end, k].mean())})
    return events


def predict(checkpoint_path: str | Path, directory: str | Path, device_name: str = "cpu",
            arena_box: list[float] | None = None) -> dict:
    device = torch.device(device_name)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    data_config = dict(config.get("data", {}))
    for k in ("cache_in_memory", "augment", "train_crop_frames"):
        data_config.pop(k, None)
    if arena_box is not None:
        data_config["arena_box"] = arena_box
    clip = load_clip(directory, **data_config)
    verify_sampling(torch.from_numpy(clip.timestamps), config, str(directory))
    batch = move_batch(collate_clips([_sample(clip, use_annotations=False)]), device)
    with torch.no_grad():
        output = run_model(model, batch, config)
    post = config.get("postprocess", {})
    default_thr = float(config.get("threshold", .5))
    common = {"task": config["task"], "source": clip.metadata.get("source", {}),
              "local_track_ids": clip.ids, "frame_end_convention": "exclusive",
              "threshold": default_thr, "weights": str(Path(checkpoint_path).resolve()),
              "identity_scope": "local input window; no global identity guarantee"}
    if config["task"] == "individual":
        probabilities = output[0].sigmoid().cpu().numpy()
        smooth_window = int(post.get("smooth_window", 1))
        if smooth_window > 1:
            probabilities = smooth_probabilities(probabilities, clip.observation_mask, smooth_window)
        thr_cfg = post.get("thresholds")
        if isinstance(thr_cfg, dict):
            event_thr: float | list[float] = [float(thr_cfg.get(name, default_thr)) for name in INDIVIDUAL_CLASSES]
        elif isinstance(thr_cfg, (list, tuple)):
            event_thr = [float(x) for x in thr_cfg]
        else:
            event_thr = default_thr
        rows = []
        for i, tid in enumerate(clip.ids):
            for t in range(clip.n_frames):
                observed = bool(clip.observation_mask[i, t])
                rows.append({"mouse_id": tid, "frame": t, "time": float(clip.timestamps[t]), "observed": observed,
                             "probabilities": {name: float(probabilities[i, t, k]) if observed else None
                                               for k, name in enumerate(INDIVIDUAL_CLASSES)}})
        common["frame_predictions"] = rows
        low_thr_cfg = post.get("low_thresholds")
        if low_thr_cfg is not None or int(post.get("min_event_frames", 1)) > 1:
            if isinstance(low_thr_cfg, dict):
                low_thr: float | list[float] = [float(low_thr_cfg.get(name, default_thr * 0.7)) for name in INDIVIDUAL_CLASSES]
            elif isinstance(low_thr_cfg, (list, tuple)):
                low_thr = [float(x) for x in low_thr_cfg]
            else:
                low_thr = float(low_thr_cfg) if low_thr_cfg is not None else default_thr
            common["events"] = decode_hysteresis_events(
                probabilities,
                clip.observation_mask,
                clip.timestamps,
                float(clip.metadata["clip"]["fps"]),
                clip.ids,
                INDIVIDUAL_CLASSES,
                event_thr,
                low_thr,
                min_frames=int(post.get("min_event_frames", 5)),
                max_gap=int(post.get("max_gap", 2)),
            )
        else:
            common["events"] = _events_from_probabilities(probabilities, clip.observation_mask, clip.timestamps,
                                                          float(clip.metadata["clip"]["fps"]), clip.ids, event_thr)
        common["event_note"] = "Contiguous threshold crossings only. Missing observations split events; no duration prior or gap hallucination. Clip-presence training does not validate frame localization."
    else:
        anchor = (clip.n_frames - 1) // 2
        common.update({"prediction_scope": "window_center", "anchor_frame": anchor,
                       "anchor_time": float(clip.timestamps[anchor]),
                       "groups": decode_groups(output, 0, clip.ids, common["threshold"]),
                       "group_note": "query_index is local to this prediction, not a persistent group ID. Long-video group association is not implemented."})
    return common


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="多鼠二维七点行为模型：检查、计算验证、训练、评估、推理")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "smoke"):
        p = sub.add_parser(name)
        p.add_argument("--sample", required=True)
        p.add_argument("--output", required=True)
    p = sub.add_parser("make-manifest")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("train")
    p.add_argument("--config", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("evaluate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("predict")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--arena-box", nargs=4, type=float, default=None, metavar=("X", "Y", "W", "H"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "inspect":
            result = inspect_sample(args.sample)
            write_json(args.output, result)
        elif args.command == "smoke":
            result = smoke(args.sample)
            write_json(args.output, result)
        elif args.command == "make-manifest":
            result = make_manifest(args.data_root, args.output)
        elif args.command == "train":
            result = train(args.config, args.manifest, args.output, args.device)
        elif args.command == "evaluate":
            result = evaluate(args.checkpoint, args.manifest, args.split, args.device)
            write_json(args.output, result)
        else:
            result = predict(args.checkpoint, args.sample, args.device, args.arena_box)
            write_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        logging.error("%s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
