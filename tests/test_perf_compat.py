"""Regression tests for ClipDataset caching and sparse-window individual logits."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest
import torch
from torch.nn import functional as F

from mouse_behavior.cli import predict
from mouse_behavior.data import ClipDataset, FEATURE_DIM, INDIVIDUAL_CLASSES, KEYPOINT_NAMES, collate_clips, load_clip
import mouse_behavior.data as data_mod
from mouse_behavior.engine import (
    compute_individual_loss,
    individual_counts,
    individual_window_logits,
    make_model,
    run_model,
)


PROJECT = Path(__file__).resolve().parents[1]
SAMPLE = PROJECT / "examples" / "input_sample"


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def _reference_sliding_window_logits(
    model: torch.nn.Module,
    features: torch.Tensor,
    mask: torch.Tensor,
    context_frames: int,
    anchor_batch_size: int,
) -> torch.Tensor:
    b, n, t, channels = features.shape
    half = context_frames // 2
    padded = F.pad(features.permute(0, 1, 3, 2), (half, half)).permute(0, 1, 3, 2)
    padded_mask = F.pad(mask, (half, half), value=False)
    chunks = []
    for first in range(0, t, anchor_batch_size):
        anchors = range(first, min(t, first + anchor_batch_size))
        windows = torch.stack([padded[:, :, a : a + context_frames] for a in anchors], dim=1)
        windows_mask = torch.stack([padded_mask[:, :, a : a + context_frames] for a in anchors], dim=1)
        count = windows.shape[1]
        logits = model(
            windows.reshape(b * count, n, context_frames, channels),
            windows_mask.reshape(b * count, n, context_frames),
        )
        chunks.append(logits[:, :, half].reshape(b, count, n, -1).permute(0, 2, 1, 3))
    return torch.cat(chunks, dim=2)


def _assert_samples_equal(lhs: dict, rhs: dict) -> None:
    assert lhs.keys() == rhs.keys()
    for key in lhs:
        if isinstance(lhs[key], torch.Tensor):
            assert torch.equal(lhs[key], rhs[key])
        elif key == "group_target":
            assert lhs[key].keys() == rhs[key].keys()
            for gk in lhs[key]:
                gv_l, gv_r = lhs[key][gk], rhs[key][gk]
                if isinstance(gv_l, torch.Tensor):
                    assert torch.equal(gv_l, gv_r)
                else:
                    assert gv_l == gv_r
        else:
            assert lhs[key] == rhs[key]


def test_clip_dataset_cache_in_memory_calls_load_clip_once_and_matches(tmp_path, monkeypatch):
    for name in ("clip_0", "clip_1"):
        shutil.copytree(SAMPLE, tmp_path / name)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "sample_id": f"s_{i}",
                        "directory": f"clip_{i}",
                        "split": "train",
                        "session_id": "session_0",
                        "arena_id": "arena_0",
                        "annotation_end": "inclusive",
                        "label_granularity": "clip_presence",
                        "complete_group_annotation": False,
                        "individual_coverage": [],
                    }
                    for i in range(2)
                ]
            }
        ),
        encoding="utf-8",
    )

    real_load_clip = load_clip
    calls: list[str] = []

    def tracked_load_clip(directory, **kwargs):
        calls.append(Path(directory).name)
        return real_load_clip(directory, **kwargs)

    monkeypatch.setattr(data_mod, "load_clip", tracked_load_clip)

    ds_cached = ClipDataset(manifest, "train", {"confidence_threshold": 0.2, "cache_in_memory": True})
    assert "cache_in_memory" not in ds_cached.config

    s0_first = ds_cached[0]
    s1_first = ds_cached[1]
    s0_second = ds_cached[0]
    s1_neg = ds_cached[-1]

    assert calls == ["clip_0", "clip_1"]
    _assert_samples_equal(s0_first, s0_second)
    _assert_samples_equal(s1_first, s1_neg)

    calls.clear()
    ds_uncached = ClipDataset(manifest, "train", {"confidence_threshold": 0.2})
    ds_uncached[0]
    ds_uncached[0]
    assert calls == ["clip_0", "clip_0"]


@pytest.mark.parametrize("model_name", ["bilstm", "transformer"])
def test_individual_window_logits_matches_reference_and_backward(model_name):
    torch.manual_seed(2026)
    model = make_model({"task": "individual", "model": {"name": model_name}})
    generator = torch.Generator().manual_seed(99)
    b, n, t, context_frames = 2, 3, 70, 61
    features = torch.randn(b, n, t, FEATURE_DIM, generator=generator)
    mask = torch.ones(b, n, t, dtype=torch.bool)
    mask[0, 2] = False
    mask[0, 1, 12:18] = False
    mask[1, 0, :4] = False
    mask[1, 0, -3:] = False
    features[~mask] = float("nan")

    sparse_mask = torch.zeros_like(mask)
    sparse_mask[0, 0, [0, 5, 30, 69]] = True
    sparse_mask[0, 1, [14, 25, 40]] = True  # includes unobserved frame t=14
    sparse_mask[1, 0, [2, 10, 55, 66]] = True  # includes unobserved t=2
    sparse_mask[1, 2, [1, 35]] = True

    model.eval()
    with torch.no_grad():
        ref_full = _reference_sliding_window_logits(model, features, mask, context_frames, anchor_batch_size=13)
        actual_full = individual_window_logits(
            model, features, mask, context_frames=context_frames, anchor_batch_size=13,
            eval_mask=None, window_batch_size=17,
        )
        torch.testing.assert_close(actual_full, ref_full, rtol=1e-5, atol=1e-6)

        actual_sparse = individual_window_logits(
            model, features, mask, context_frames=context_frames, anchor_batch_size=13,
            eval_mask=sparse_mask, window_batch_size=5,
        )
        expected_sparse = torch.where((mask & sparse_mask).unsqueeze(-1), ref_full, 0.0)
        torch.testing.assert_close(actual_sparse, expected_sparse, rtol=1e-5, atol=1e-6)
        assert torch.count_nonzero(actual_sparse[~(mask & sparse_mask)]) == 0

    model.train()
    for eval_mask in (None, sparse_mask):
        model.zero_grad(set_to_none=True)
        out = individual_window_logits(
            model, features, mask, context_frames=context_frames, anchor_batch_size=13,
            eval_mask=eval_mask, window_batch_size=7,
        )
        assert out.shape == (b, n, t, len(INDIVIDUAL_CLASSES))
        assert torch.isfinite(out).all()
        active = mask if eval_mask is None else (mask & eval_mask)
        out[active].square().mean().backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(torch.count_nonzero(g) > 0 for g in grads)

    model.zero_grad(set_to_none=True)
    empty_mask = torch.zeros_like(mask)
    out_empty = individual_window_logits(
        model, features, mask, context_frames=context_frames, anchor_batch_size=13,
        eval_mask=empty_mask, window_batch_size=7,
    )
    assert out_empty.shape == (b, n, t, len(INDIVIDUAL_CLASSES))
    assert torch.isfinite(out_empty).all()
    assert torch.count_nonzero(out_empty) == 0
    out_empty.sum().backward()
    empty_grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert empty_grads and all(torch.isfinite(g).all() for g in empty_grads)


@pytest.mark.parametrize("model_name", ["bilstm", "transformer"])
def test_run_model_eval_mask_equivalence_and_unlabeled_fallback(model_name):
    torch.manual_seed(11)
    config = {
        "task": "individual",
        "model": {"name": model_name},
        "time": {"context_frames": 61, "anchor_batch_size": 16, "window_batch_size": 11},
    }
    model = make_model(config).eval()
    clip = load_clip(SAMPLE)
    n, t = len(clip.ids), clip.n_frames
    s0 = clip.tensors()
    s0.update(
        {
            "frame_targets": torch.zeros(n, t, 2),
            "frame_known": torch.zeros(n, t, 2, dtype=torch.bool),
            "clip_targets": torch.zeros(n, 2),
            "clip_known": torch.zeros(n, 2, dtype=torch.bool),
            "group_target": {
                "members": torch.empty((0, n)),
                "member_mask": torch.empty((0, n), dtype=torch.bool),
                "behaviors": torch.empty((0, 4)),
                "behavior_mask": torch.empty((0, 4), dtype=torch.bool),
                "complete": False,
                "sample_valid": True,
            },
            "granularity": "event_span",
            "sample_id": "s0",
            "ids": clip.ids,
            "ignored_behaviors": [],
            "anchor_frame": (t - 1) // 2,
        }
    )
    s0["frame_targets"][2, 5:15, 0] = 1.0
    s0["frame_known"][2, :20, 0] = True
    s0["frame_known"][0, 3:8, 1] = True

    s1 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in s0.items()}
    s1["sample_id"] = "s1"
    s1["granularity"] = "clip_presence"
    s1["frame_known"] = torch.zeros(n, t, 2, dtype=torch.bool)
    s1["clip_known"] = torch.zeros(n, 2, dtype=torch.bool)
    s1["clip_known"][2, 0] = True
    s1["clip_targets"][2, 0] = 1.0

    batch = collate_clips([s0, s1])
    with torch.no_grad():
        fast_logits = run_model(model, batch, config)
        full_logits = individual_window_logits(model, batch["features"], batch["observation_mask"], 61, 16)
        fast_loss, fast_count = compute_individual_loss(fast_logits, batch)
        full_loss, full_count = compute_individual_loss(full_logits, batch)
        fast_fc, fast_cc = individual_counts(fast_logits, batch, threshold=0.5)
        full_fc, full_cc = individual_counts(full_logits, batch, threshold=0.5)

    assert fast_count == full_count
    torch.testing.assert_close(fast_loss, full_loss, rtol=1e-5, atol=1e-6)
    assert (fast_fc == full_fc).all()
    assert (fast_cc == full_cc).all()

    unlabeled_batch = {
        **batch,
        "frame_known": torch.zeros_like(batch["frame_known"]),
        "clip_known": torch.zeros_like(batch["clip_known"]),
    }
    with torch.no_grad():
        unlabeled_logits = run_model(model, unlabeled_batch, config)
    torch.testing.assert_close(unlabeled_logits, full_logits, rtol=1e-5, atol=1e-6)


def test_predict_supports_cache_in_memory_in_checkpoint_config(tmp_path):
    config = {
        "seed": 42,
        "cpu_threads": 2,
        "threshold": 0.5,
        "data": {"confidence_threshold": 0.2, "feature_scale": 0.05, "max_mice": 64, "cache_in_memory": True},
        "time": {"expected_fps": 30.0, "fps_relative_tolerance": 0.05, "context_frames": 61, "anchor_batch_size": 16, "window_batch_size": 32},
        "task": "individual",
        "model": {"name": "bilstm", "hidden_dim": 8, "num_layers": 1, "dropout": 0.0},
    }
    model = make_model(config)
    ckpt = tmp_path / "best.pt"
    torch.save(
        {
            "format_version": 1,
            "trained": True,
            "model_state": model.state_dict(),
            "config": config,
            "epoch": 1,
            "keypoint_names": list(KEYPOINT_NAMES),
            "feature_dim": FEATURE_DIM,
            "classes": list(INDIVIDUAL_CLASSES),
        },
        ckpt,
    )
    out = predict(ckpt, SAMPLE, device_name="cpu")
    assert out["task"] == "individual"
    assert len(out["frame_predictions"]) == 3 * 38


def test_load_clip_handles_none_keypoints(tmp_path):
    directory = tmp_path / "sample_none_kp"
    shutil.copytree(SAMPLE, directory)
    tracks_path = directory / "tracks.json"
    records = json.loads(tracks_path.read_text(encoding="utf-8"))
    # Frame 0 mouse 0: all 7 keypoints are None; Frame 1 mouse 0: partial None keypoints
    det0 = records[0]["detections"][0]
    tid0 = det0["track_id"]
    det0["keypoints"] = [None] * 7
    det1 = next(d for d in records[1]["detections"] if d["track_id"] == tid0)
    det1["keypoints"][0] = None
    det1["keypoints"][3] = None
    tracks_path.write_text(json.dumps(records), encoding="utf-8")

    clip = load_clip(directory)
    i = clip.ids.index(tid0)
    assert not clip.point_mask[i, 0].any()
    assert not clip.observation_mask[i, 0]
    assert not clip.point_mask[i, 1, 0]
    assert not clip.point_mask[i, 1, 3]
    assert clip.point_mask[i, 1, 6]
    assert clip.observation_mask[i, 1]
    assert torch.isfinite(torch.from_numpy(clip.features)).all()
