"""Regression tests grounded in the supplied schema and known failure modes."""
from dataclasses import replace
import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from mouse_behavior.data import (ClipDataset, build_supervision, collate_clips,
                                event_span, load_clip)

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "input_sample"


def _copy_sample(tmp_path):
    directory = tmp_path / "sample"
    shutil.copytree(SAMPLE, directory)
    return directory


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _event(behavior, members, start=0, end=37, reviewed=True):
    return {"behavior": behavior, "mouse_ids": members, "frame_range": {"start": start, "end": end},
            "screening_status": "human_confirmed" if reviewed else "pending", "requires_review": not reviewed}


def test_actual_sample_track_order_and_missing_frames():
    clip = load_clip(SAMPLE)
    assert clip.ids == [1535, 1624, 1637]
    assert clip.n_frames == 38
    assert clip.features.shape == (3, 38, 53)
    assert clip.observation_mask.sum(axis=1).tolist() == [28, 29, 38]
    assert not clip.observation_mask[:2, 20:29].any()
    assert clip.observation_mask[2].all()


def test_point_names_override_historical_left_right_order():
    clip = load_clip(SAMPLE)
    tracks = json.loads((SAMPLE / "tracks.json").read_text())
    source = next(d for d in tracks[0]["detections"] if d["track_id"] == 1535)
    assert clip.point_permutation == [0, 2, 1, 3, 4, 5, 6]
    np.testing.assert_allclose(clip.raw_xy[0, 0, 1], source["keypoints"][2][:2])
    assert clip.confidence[0, 0, 1] == source["keypoints"][2][2]


def test_boundary_preserves_last_frame():
    clip = load_clip(SAMPLE)
    assert event_span(clip.annotations[0], 38) == (0, 38)
    assert clip.timestamps[-1] < clip.annotations[0]["time_range"]["end"]
    assert np.allclose(np.diff(clip.timestamps), 1 / clip.metadata["clip"]["fps"])


def test_attack_is_unknown_for_all_six_selected_behaviors():
    result = build_supervision(load_clip(SAMPLE), {"label_granularity": "event_span"})
    assert not result["frame_known"].any()
    assert not result["clip_known"].any()
    assert result["group_target"]["members"].shape == (0, 3)
    assert not result["group_target"]["complete"]
    assert result["ignored_behaviors"] == ["Attack"]


def test_velocity_does_not_connect_across_detection_gap():
    clip = load_clip(SAMPLE)
    for i in (0, 1):
        assert np.all(clip.features[i, 29, 28:49] == 0)  # point derivatives and validity
        assert clip.features[i, 29, 52] == 0             # physical-center velocity validity


def test_detection_array_order_cannot_change_identity(tmp_path):
    directory = _copy_sample(tmp_path)
    records = json.loads((directory / "tracks.json").read_text())
    for record in records:
        record["detections"].reverse()
    _write(directory / "tracks.json", records)
    original, reordered = load_clip(SAMPLE), load_clip(directory)
    assert reordered.ids == original.ids
    np.testing.assert_array_equal(reordered.features, original.features)


def test_absent_frame_row_is_retained_not_compressed(tmp_path):
    directory = _copy_sample(tmp_path)
    records = json.loads((directory / "tracks.json").read_text())
    del records[5]
    _write(directory / "tracks.json", records)
    clip = load_clip(directory)
    assert clip.n_frames == 38
    assert not clip.observation_mask[:, 5].any()
    assert clip.timestamps[6] > clip.timestamps[5]
    assert any("missing frame records" in x for x in clip.warnings)


def test_center_reference_switch_disables_spurious_pose_velocity(tmp_path):
    directory = _copy_sample(tmp_path)
    records = json.loads((directory / "tracks.json").read_text())
    mouse = next(d for d in records[5]["detections"] if d["track_id"] == 1637)
    mouse["keypoints"][3][2] = 0.0  # neck disappears; bbox replaces body center
    _write(directory / "tracks.json", records)
    clip = load_clip(directory)
    i = clip.ids.index(1637)
    assert clip.point_mask[i, 5, 0]
    assert not clip.features[i, 5, 42:49].any()
    assert not clip.features[i, 6, 42:49].any()


def test_explicit_exclusive_annotations_are_supported(tmp_path):
    directory = _copy_sample(tmp_path)
    event = json.loads((directory / "annotation.json").read_text())
    event["frame_range"]["end"] = 38
    _write(directory / "annotation.json", event)
    clip = load_clip(directory, annotation_end="exclusive")
    assert event_span(clip.annotations[0], 38, "exclusive") == (0, 38)
    with pytest.raises(ValueError, match="Invalid annotation interval"):
        load_clip(directory)


def test_weak_presence_does_not_create_frame_labels():
    clip = replace(load_clip(SAMPLE), annotations=[_event("Grooming", [1637], 3, 9)])
    result = build_supervision(clip, {"label_granularity": "clip_presence"})
    assert result["clip_targets"][2, 0] == 1
    assert result["clip_known"].sum() == 1
    assert not result["frame_known"].any()


def test_explicit_coverage_creates_only_reviewed_negatives():
    clip = replace(load_clip(SAMPLE), annotations=[_event("Grooming", [1637], 3, 9)])
    result = build_supervision(clip, {"label_granularity": "event_span", "individual_coverage": [
        {"mouse_ids": [1637], "behaviors": ["grooming"], "start_frame": 0, "end_frame_exclusive": 38}]})
    assert result["frame_targets"][2, :, 0].sum() == 7
    assert result["frame_known"][2, :, 0].all()
    assert not result["frame_known"][..., 1].any()
    assert not result["frame_known"][:2].any()


@pytest.mark.parametrize("behavior", ["Grooming", "Huddle"])
def test_unreviewed_events_cannot_turn_into_coverage_negatives(behavior):
    members = [1637] if behavior == "Grooming" else [1535, 1624, 1637]
    clip = replace(load_clip(SAMPLE), annotations=[_event(behavior, members, reviewed=False)])
    entry = {"label_granularity": "event_span", "complete_group_annotation": behavior == "Huddle",
             "individual_coverage": [] if behavior == "Huddle" else [{"mouse_ids": [1637], "behaviors": ["grooming"]}]}
    with pytest.raises(ValueError, match="unreviewed"):
        build_supervision(clip, entry)


def test_overlapping_group_behaviors_use_same_member_set_multilabel():
    clip = replace(load_clip(SAMPLE), annotations=[_event("Huddle", [1535, 1624, 1637]),
                                                _event("Synchrony", [1637, 1624, 1535])])
    result = build_supervision(clip, {"label_granularity": "event_span", "complete_group_annotation": True})
    group = result["group_target"]
    assert group["members"].shape == (1, 3)
    assert group["behaviors"].tolist() == [[0., 1., 0., 1.]]
    assert group["behavior_mask"].all()


def test_positive_group_member_unobservable_for_whole_window_is_rejected():
    clip = load_clip(SAMPLE)
    observations = clip.observation_mask.copy()
    observations[0] = False
    clip = replace(clip, observation_mask=observations, annotations=[_event("Huddle", clip.ids)])
    with pytest.raises(ValueError, match="no reliable pose"):
        build_supervision(clip, {"label_granularity": "event_span"})


def test_two_members_do_not_become_group_because_third_mouse_is_visible():
    clip = replace(load_clip(SAMPLE), annotations=[_event("Huddle", [1535, 1624])])
    with pytest.raises(ValueError, match="at least 3"):
        build_supervision(clip, {"label_granularity": "event_span"})


def test_bad_keypoint_layout_fails_clearly(tmp_path):
    directory = _copy_sample(tmp_path)
    metadata = json.loads((directory / "metadata.json").read_text())
    metadata["pose"]["keypoint_names"][1] = "unknown_joint"
    _write(directory / "metadata.json", metadata)
    with pytest.raises(ValueError, match="seven named"):
        load_clip(directory)


def test_duplicate_track_identity_in_one_frame_fails(tmp_path):
    directory = _copy_sample(tmp_path)
    records = json.loads((directory / "tracks.json").read_text())
    records[0]["detections"].append(copy.deepcopy(records[0]["detections"][0]))
    _write(directory / "tracks.json", records)
    with pytest.raises(ValueError, match="Duplicate track_id"):
        load_clip(directory)


def test_missing_required_input_lists_missing_file(tmp_path):
    directory = _copy_sample(tmp_path)
    (directory / "tracks.json").unlink()
    with pytest.raises(FileNotFoundError, match="tracks.json"):
        load_clip(directory)
