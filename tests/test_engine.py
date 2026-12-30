"""Engineering pipeline checks, using deliberately SYNTHETIC labels/trajectories.

These fixtures are not real behavior examples and their metrics are not evidence
of scientific accuracy. Every generated file and checkpoint lives in pytest's
temporary directory. The actual uploaded Attack example is only read to check
that unrelated labels are refused as supervision for the six selected targets.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from mouse_behavior.cli import predict
from mouse_behavior.data import ClipDataset, FEATURE_DIM, GROUP_CLASSES, INDIVIDUAL_CLASSES, collate_clips
from mouse_behavior.engine import (
    evaluate,
    individual_window_logits,
    load_checkpoint,
    make_model,
    preflight,
    run_model,
    train,
)


PROJECT = Path(__file__).resolve().parents[1]
RAW_POINT_NAMES = [
    "nose", "right_ear", "left_ear", "base_of_neck", "left_hip",
    "right_hip", "base_of_tail",
]


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def synthetic_event(behavior: str, mouse_ids: list[int], start: int, end_inclusive: int) -> dict:
    return {
        "behavior": behavior, "mouse_ids": mouse_ids,
        "confidence": "human_confirmed", "screening_status": "human_confirmed",
        "requires_review": False,
        "frame_range": {"start": start, "end": end_inclusive},
        "time_range": {"start": start / 30, "end": (end_inclusive + 1) / 30},
        "test_only": "SYNTHETIC arbitrary class targets; not actual mouse annotations",
    }


def write_synthetic_clip(directory: Path, split: str, phase: float) -> dict:
    """Produce format-valid arbitrary coordinates, not simulated ethology."""
    directory.mkdir(parents=True, exist_ok=True)
    ids, frame_count, fps = [101, 102, 103], 16, 30.0
    metadata = {
        "schema_version": "1.0",
        "clip": {"filename": "clip.mp4", "fps": fps, "width": 320,
                 "height": 240, "frame_count": frame_count},
        "tracks": {"frame_origin": 0, "time_origin": 0.0, "coordinate_system": "clip_pixels"},
        "pose": {"keypoint_names": RAW_POINT_NAMES,
                 "skeleton_edges": [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [3, 5], [4, 6], [5, 6]]},
        "source": {"video_filename": f"SYNTHETIC_source_{split}.mp4",
                   "start_frame": 0, "end_frame": frame_count - 1,
                   "start_time": 0.0, "end_time": frame_count / fps,
                   "crop_region": {"x": 0, "y": 0, "w": 320, "h": 240}},
        "provenance": {"purpose": "SYNTHETIC pipeline unit-test fixture only"},
    }
    offsets = [(10, 0), (5, 5), (5, -5), (0, 0), (-10, -5), (-10, 5), (-15, 0)]
    centers = [(70, 70), (180, 70), (125, 160)]
    tracks = []
    for frame in range(frame_count):
        detections = []
        for i, (tid, (base_x, base_y)) in enumerate(zip(ids, centers)):
            if tid == 103 and frame == 6:
                continue  # an interior missing observation must retain its time slot
            cx = base_x + 3 * math.sin(frame * 0.3 + phase + i)
            cy = base_y + 2 * math.cos(frame * 0.2 + phase + i)
            detections.append({
                "track_id": tid, "box": [cx - 18, cy - 10, cx + 13, cy + 10],
                "keypoints": [[cx + dx, cy + dy, 0.95] for dx, dy in offsets],
                "detection_confidence": 0.9, "class_id": 0,
            })
        tracks.append({"frame": frame, "time": frame / fps, "detections": detections,
                       "original_clip_frame": frame, "original_clip_time": frame / fps})
    events = [synthetic_event("grooming", [101], 2, 5),
              synthetic_event("rear_climb", [102], 8, 11)]
    write_json(directory / "metadata.json", metadata)
    write_json(directory / "tracks.json", tracks)
    write_json(directory / "annotation.json", {"events": events})
    # The feature pipeline only requires this path; no decoder/inspect test uses
    # this marker. It deliberately is NOT a real or fabricated behavior video.
    (directory / "clip.mp4").write_bytes(b"SYNTHETIC JSON-pipeline fixture: video decoding not exercised.\n")
    return {
        "sample_id": f"SYNTHETIC_{split}", "directory": str(directory), "split": split,
        "session_id": f"SYNTHETIC_recording_session_{split}", "arena_id": "SYNTHETIC_arena",
        "annotation_end": "inclusive", "label_granularity": "event_span",
        "complete_group_annotation": False,
        "individual_coverage": [{"start_frame": 0, "end_frame_exclusive": frame_count,
                                 "mouse_ids": ids, "behaviors": ["grooming", "rear_climb"]}],
    }


@pytest.fixture
def synthetic_bundle(tmp_path):
    entries = [write_synthetic_clip(tmp_path / f"SYNTHETIC_{split}", split, index * 0.4)
               for index, split in enumerate(("train", "val", "test"))]
    manifest = tmp_path / "SYNTHETIC_manifest.json"
    write_json(manifest, {"schema_version": "mouse_behavior_manifest_v1", "samples": entries})
    config = read_json(PROJECT / "configs" / "tcn.json")
    config.update({"epochs": 1, "patience": 1, "batch_size": 1, "cpu_threads": 2})
    config["model"].update({"hidden_dim": 8, "dropout": 0.0, "dilations": [1, 2]})
    config["test_only"] = "SYNTHETIC plumbing test, not behavior accuracy evaluation"
    config_path = tmp_path / "SYNTHETIC_tiny_tcn.json"
    write_json(config_path, config)
    return {"manifest": manifest, "config_path": config_path, "config": config,
            "entries": entries, "output_dir": tmp_path / "SYNTHETIC_temporary_training"}


@pytest.fixture
def trained_synthetic_bundle(synthetic_bundle):
    result = train(synthetic_bundle["config_path"], synthetic_bundle["manifest"],
                   synthetic_bundle["output_dir"], device_name="cpu")
    return {**synthetic_bundle, "train_result": result, "checkpoint": Path(result["checkpoint"])}


def test_synthetic_one_epoch_train_safe_load_heldout_evaluate_predict(trained_synthetic_bundle, monkeypatch):
    bundle = trained_synthetic_bundle
    assert bundle["train_result"]["completed_epochs"] == 1
    assert bundle["checkpoint"].is_file()
    assert bundle["checkpoint"].parent == bundle["output_dir"]
    assert math.isfinite(bundle["train_result"]["best_validation_loss"])
    audit = read_json(bundle["output_dir"] / "preflight.json")
    assert all(value > 0 for value in audit["train"]["positive_counts"])
    assert all(value > 0 for value in audit["train"]["negative_counts"])

    original_load = torch.load
    load_calls = []

    def require_safe_load(*args, **kwargs):
        assert kwargs.get("weights_only") is True
        load_calls.append(args[0])
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", require_safe_load)
    model, checkpoint = load_checkpoint(bundle["checkpoint"], torch.device("cpu"))
    assert checkpoint["trained"] is True and checkpoint["epoch"] == 1
    assert list(checkpoint["classes"]) == list(INDIVIDUAL_CLASSES)
    assert next(model.parameters()).device.type == "cpu"
    provenance = checkpoint["dataset_provenance"]
    assert provenance["train"]["source_videos"] == ["SYNTHETIC_source_train.mp4"]
    assert provenance["val"]["source_videos"] == ["SYNTHETIC_source_val.mp4"]

    report = evaluate(bundle["checkpoint"], bundle["manifest"], split="test", device_name="cpu")
    assert math.isfinite(report["loss"]) and report["supervised_batches"] == 1
    for name in INDIVIDUAL_CLASSES:
        assert report["frame_metrics"]["classes"][name]["known_count"] > 0
    # There is deliberately no accuracy threshold: these are arbitrary labels.
    predicted = predict(bundle["checkpoint"], bundle["entries"][2]["directory"], device_name="cpu")
    rows = predicted["frame_predictions"]
    assert predicted["local_track_ids"] == [101, 102, 103]
    assert len(rows) == 3 * 16 and predicted["frame_end_convention"] == "exclusive"
    assert len({(row["mouse_id"], row["frame"]) for row in rows}) == 3 * 16
    for row in rows:
        assert math.isclose(row["time"], row["frame"] / 30, rel_tol=0, abs_tol=1e-7)
        for probability in row["probabilities"].values():
            if row["observed"]:
                assert probability is not None and math.isfinite(probability) and 0 <= probability <= 1
            else:
                assert probability is None
    missing = [row for row in rows if not row["observed"]]
    assert [(row["mouse_id"], row["frame"]) for row in missing] == [(103, 6)]
    json.dumps(predicted, allow_nan=False)
    assert len(load_calls) >= 3


def test_synthetic_group_loader_set_loss_optimizer_checkpoint_prediction(tmp_path):
    """Exercise the group branch, without pretending these labels are ethology."""
    entries = []
    for split in ("train", "val"):
        for k, behavior in enumerate(GROUP_CLASSES):
            key = f"group_{split}_{behavior}"
            directory = tmp_path / f"SYNTHETIC_{key}"
            entry = write_synthetic_clip(directory, key, phase=k * 0.3 + (0.2 if split == "val" else 0.0))
            entry.update({"split": split, "complete_group_annotation": True,
                          "individual_coverage": [], "label_granularity": "event_span"})
            write_json(directory / "annotation.json", {
                "events": [synthetic_event(behavior, [101, 102, 103], 0, 15)]
            })
            entries.append(entry)
    test_directory = tmp_path / "SYNTHETIC_group_test_independent"
    test_entry = write_synthetic_clip(test_directory, "group_test_independent", phase=1.7)
    test_entry.update({"split": "test", "complete_group_annotation": True,
                       "individual_coverage": [], "label_granularity": "event_span"})
    write_json(test_directory / "annotation.json", {
        "events": [synthetic_event("aggregation", [101, 102, 103], 0, 15)]
    })
    entries.append(test_entry)
    manifest = tmp_path / "SYNTHETIC_group_manifest.json"
    write_json(manifest, {"samples": entries})
    config = read_json(PROJECT / "configs" / "skeletr_mouse_relative.json")
    config.update({"epochs": 1, "patience": 1, "batch_size": 2, "cpu_threads": 2})
    config["model"].update({"dim": 16, "num_heads": 4, "num_layers": 1,
                            "num_queries": 3, "temporal_bins": 4, "dropout": 0.0})
    config["test_only"] = "SYNTHETIC set-supervision pipeline check; no behavior-accuracy claim"
    config_path = tmp_path / "SYNTHETIC_tiny_group.json"
    write_json(config_path, config)
    output_directory = tmp_path / "SYNTHETIC_group_temporary_training"
    result = train(config_path, manifest, output_directory, device_name="cpu")
    assert result["completed_epochs"] == 1 and math.isfinite(result["best_validation_loss"])
    checkpoint_path = Path(result["checkpoint"])
    assert checkpoint_path.parent == output_directory and checkpoint_path.is_file()
    checked = read_json(output_directory / "preflight.json")
    assert checked["train"]["group_positive_counts"] == [1, 1, 1, 1]
    assert checked["train"]["group_negative_counts"] == [3, 3, 3, 3]
    assert checked["val"]["complete_group_samples"] == 4

    model, checkpoint = load_checkpoint(checkpoint_path, torch.device("cpu"))
    assert checkpoint["trained"] is True and checkpoint["classes"] == list(GROUP_CLASSES)
    dataset = ClipDataset(manifest, "test", config.get("data"))
    batch = collate_clips([dataset[0]])
    with torch.no_grad():
        output = run_model(model, batch, config)
    assert output["presence_logits"].shape == (1, 3)
    assert output["member_logits"].shape == (1, 3, 3)
    assert output["behavior_logits"].shape == (1, 3, 4)
    assert output["query_mask"].shape == (1, 3)
    assert output["mouse_mask"].shape == (1, 3)
    assert all(torch.isfinite(value).all() for value in output.values() if value.is_floating_point())

    report = evaluate(checkpoint_path, manifest, split="test", device_name="cpu")
    assert math.isfinite(report["loss"])
    assert report["fully_annotated_evaluation_windows"] == 1
    predicted = predict(checkpoint_path, test_directory, device_name="cpu")
    assert predicted["task"] == "group"
    assert predicted["prediction_scope"] == "window_center" and predicted["anchor_frame"] == 7
    assert math.isclose(predicted["anchor_time"], 7 / 30, rel_tol=0, abs_tol=1e-7)
    assert predicted["local_track_ids"] == [101, 102, 103]
    assert isinstance(predicted["groups"], list)
    json.dumps(predicted, allow_nan=False)
    # Empty or nonempty predictions are both acceptable after this tiny
    # arbitrary-label optimization; no recognition score is asserted.


def test_same_source_video_in_distinct_sessions_cannot_cross_splits(synthetic_bundle):
    bundle = synthetic_bundle
    val_metadata_path = Path(bundle["entries"][1]["directory"]) / "metadata.json"
    metadata = read_json(val_metadata_path)
    metadata["source"]["video_filename"] = "SYNTHETIC_source_train.mp4"
    write_json(val_metadata_path, metadata)
    assert bundle["entries"][0]["session_id"] != bundle["entries"][1]["session_id"]
    with pytest.raises(ValueError, match="Data leakage: source video"):
        ClipDataset(bundle["manifest"], "train")


@pytest.mark.parametrize("origin_index", [0, 1], ids=["training_source", "validation_source"])
def test_checkpoint_provenance_rejects_relabeling_known_source_as_new_test(trained_synthetic_bundle, tmp_path, origin_index):
    bundle = trained_synthetic_bundle
    entry = copy.deepcopy(bundle["entries"][origin_index])
    entry.update({"sample_id": "SYNTHETIC_renamed_test", "split": "test",
                  "session_id": "SYNTHETIC_different_session_name"})
    manifest = tmp_path / "SYNTHETIC_new_manifest_for_same_recording.json"
    write_json(manifest, {"samples": [entry]})
    # Its own manifest contains no cross-split overlap; stored checkpoint
    # provenance must still catch the source used for fitting or selection.
    assert len(ClipDataset(manifest, "test")) == 1
    with pytest.raises(ValueError, match="Evaluation leakage: source_videos overlap checkpoint"):
        evaluate(bundle["checkpoint"], manifest, split="test", device_name="cpu")


def test_real_attack_example_is_rejected_as_individual_supervision(tmp_path):
    sample = PROJECT / "examples" / "input_sample"
    assert (sample / "annotation.json").is_file()
    manifest = tmp_path / "attack_read_only_manifest.json"
    write_json(manifest, {"samples": [{
        "sample_id": "actual_uploaded_attack_read_only", "directory": str(sample),
        "split": "train", "session_id": "uploaded_original_recording", "arena_id": "central_arena",
        "annotation_end": "inclusive", "label_granularity": "clip_presence",
        "complete_group_annotation": False, "individual_coverage": [],
    }]})
    config = read_json(PROJECT / "configs" / "tcn.json")
    dataset = ClipDataset(manifest, "train", config.get("data"))
    sample_data = dataset[0]
    assert "Attack" in sample_data["ignored_behaviors"]
    assert sample_data["clip_known"].sum().item() == 0
    assert sample_data["frame_known"].sum().item() == 0
    with pytest.raises(ValueError, match="No known labels.*UNKNOWN, not negatives"):
        preflight(dataset, config, training=True)


def test_group_clip_presence_cannot_supervise_center_time(synthetic_bundle):
    bundle = synthetic_bundle
    directory = Path(bundle["entries"][0]["directory"])
    write_json(directory / "annotation.json", {"events": [synthetic_event("aggregation", [101, 102, 103], 0, 15)]})
    payload = read_json(bundle["manifest"])
    payload["samples"][0]["label_granularity"] = "clip_presence"
    payload["samples"][0]["individual_coverage"] = []
    write_json(bundle["manifest"], payload)
    config = read_json(PROJECT / "configs" / "skeletr_mouse_base.json")
    dataset = ClipDataset(bundle["manifest"], "train", config.get("data"))
    with pytest.raises(ValueError, match="Group center-time training requires event_span"):
        preflight(dataset, config, training=False)


@pytest.mark.parametrize("payload", [
    {"format_version": 1, "trained": False},
    {"some_weight": torch.ones(1)},
], ids=["explicitly_untrained", "state_dict_without_training_envelope"])
def test_untrained_checkpoint_is_not_accepted(tmp_path, payload):
    path = tmp_path / "SYNTHETIC_untrained_only.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="Not a trained checkpoint"):
        load_checkpoint(path, torch.device("cpu"))


@pytest.mark.parametrize("name", ["tcn", "multiscale_tcn", "bilstm", "transformer"])
def test_four_individual_configs_share_fixed_center_context_at_edges(name):
    config = read_json(PROJECT / "configs" / f"{name}.json")
    context = config["time"]["context_frames"]
    assert context == 61
    model = make_model(config).eval()
    generator = torch.Generator().manual_seed(73)
    features = torch.randn(1, 2, 75, FEATURE_DIM, generator=generator)
    mask = torch.ones(1, 2, 75, dtype=torch.bool)
    mask[0, 0, 9:11] = False
    mask[0, 1] = False
    features[~mask] = float("nan")
    with torch.no_grad():
        whole = individual_window_logits(model, features, mask, context_frames=context, anchor_batch_size=13)
    assert whole.shape == (1, 2, 75, 2) and torch.isfinite(whole).all()
    assert whole[~mask].abs().sum().item() == 0

    # Independent single-window calls are a reference for the optimized TCN
    # path and batched recurrent/attention path, including both clip edges.
    half = context // 2
    padded = F.pad(features.permute(0, 1, 3, 2), (half, half)).permute(0, 1, 3, 2)
    padded_mask = F.pad(mask, (half, half), value=False)
    with torch.no_grad():
        for anchor in (0, 37, 74):
            reference = model(padded[:, :, anchor:anchor + context],
                              padded_mask[:, :, anchor:anchor + context])[:, :, half]
            torch.testing.assert_close(whole[:, :, anchor], reference, rtol=1e-5, atol=1e-6)
        # Frames beyond the configured future context must not affect frame 0.
        altered = features.clone()
        altered[:, 0, half + 1:] += 100
        changed = individual_window_logits(model, altered, mask, context_frames=context, anchor_batch_size=13)
    torch.testing.assert_close(whole[:, :, 0], changed[:, :, 0], rtol=1e-5, atol=1e-6)
