"""Tests for Group v3 data guard, lower-bound features, PyTorch/ONNX models, ID recovery & gates."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from mouse_behavior.group_data import (
    DATASET_BEHAVIOR_NAMES,
    GroupClipRaw,
    Resampled10HzClip,
    _extract_source_span,
    _overlaps_annotated_positive,
)
from mouse_behavior.group_features_v3 import (
    EDGE_V3_DIM,
    HYPER_V3_DIM,
    NODE_V3_DIM,
    extract_physics_tabular_v3,
    extract_saturated_subgroup_tensors,
)
from mouse_behavior.group_id_recovery import (
    RegionOccupancyTracker,
    augment_proposals_with_zone_recovery,
    enrich_events_with_recovered_ids,
)
from mouse_behavior.group_models_v3 import (
    GroupV3ONNXWrapper,
    MonotonicPhysicsGBDTEnsemble,
    PerBehaviorFusionModel,
    build_group_v3_model,
)
from mouse_behavior.group_train_v3 import (
    compute_group_v3_loss,
    compute_ovr_pos_weights,
    id_dropout_consistency_loss,
)
from mouse_behavior.group_video import compute_physical_metrics
from mouse_behavior.group_video_v3 import (
    DEFAULT_V3_PHYSICS_BOUNDS,
    _passes_v3_physical_gate,
    decode_video_group_events_v3,
)


def _make_sample(
    *,
    behavior_id: int = 4,
    dur_s: float = 6.0,
    sep_start_bl: float = 1.0,
    sep_end_bl: float = 6.0,
    k_mice: int = 3,
) -> dict:
    t_len = int(round(dur_s * 10.0))
    ts = np.linspace(0.0, dur_s, t_len, dtype=np.float32)
    angles = np.linspace(0.0, 2.0 * np.pi, k_mice, endpoint=False)
    radii = np.linspace(sep_start_bl / 1.7, sep_end_bl / 1.7, t_len, dtype=np.float32)

    c = np.zeros((k_mice, t_len, 2), dtype=np.float32)
    v = np.zeros((k_mice, t_len, 2), dtype=np.float32)
    h = np.zeros((k_mice, t_len, 2), dtype=np.float32)
    kps = np.zeros((k_mice, t_len, 7, 2), dtype=np.float32)
    dt = max(dur_s / max(t_len - 1, 1), 1e-3)

    for i in range(k_mice):
        ux, uy = float(np.cos(angles[i])), float(np.sin(angles[i]))
        c[i, :, 0] = radii * ux
        c[i, :, 1] = radii * uy
        if t_len >= 2:
            v[i, :-1] = (c[i, 1:] - c[i, :-1]) / dt
            v[i, -1] = v[i, -2]
        h[i, :, 0] = ux
        h[i, :, 1] = uy
        for p in range(7):
            kps[i, :, p, 0] = c[i, :, 0] + (3 - p) * 0.1 * ux
            kps[i, :, p, 1] = c[i, :, 1] + (3 - p) * 0.1 * uy

    return {
        "clip_id": f"test/s_{behavior_id}_{int(sep_end_bl)}",
        "session_id": "test_session",
        "mouse_ids": [100 + i for i in range(k_mice)],
        "gt_member_mask": np.ones(k_mice, dtype=np.float32),
        "torso_px": 48.0,
        "cm_per_pixel": 4.75 / 48.0,
        "duration_s": float(dur_s),
        "timestamps": ts,
        "center_xy": c,
        "velocity_xy": v,
        "heading_xy": h,
        "torso_ratio": np.ones((k_mice, t_len), dtype=np.float32),
        "mean_conf": np.full((k_mice, t_len), 0.9, dtype=np.float32),
        "valid_mask": np.ones((k_mice, t_len), dtype=bool),
        "kps_xy": kps,
        "kps_mask": np.ones((k_mice, t_len, 7), dtype=bool),
        "label_id": behavior_id,
        "label_name": DATASET_BEHAVIOR_NAMES[behavior_id],
        "is_positive": behavior_id > 0,
    }


def test_cross_folder_same_source_guard() -> None:
    span_v1 = _extract_source_span({"source": {"video_filename": "vidA.mp4", "start_frame": 100, "end_frame": 250}})
    span_v2 = _extract_source_span({"source": {"video_filename": "vidA.mp4", "clip": {"start_frame": 100, "end_frame": 250}}})
    assert span_v1 == ("vidA.mp4", 100, 250) == span_v2

    raw_clip = GroupClipRaw(
        directory=Path("."),
        clip_id="Together/c1",
        session_id="vidA",
        width=1920,
        height=1080,
        fps=30.0,
        frame_count=120,
        torso_px=48.0,
        cm_per_pixel=4.75 / 48.0,
        ids=[10, 20, 30, 40],
        timestamps=np.arange(120, dtype=np.float64) / 30.0,
        raw_xy=np.zeros((4, 120, 7, 2), dtype=np.float32),
        confidence=np.ones((4, 120, 7), dtype=np.float32),
        point_mask=np.ones((4, 120, 7), dtype=bool),
        observation_mask=np.ones((4, 120), dtype=bool),
        boxes=np.zeros((4, 120, 4), dtype=np.float32),
        box_valid=np.ones((4, 120), dtype=bool),
        annotations=[],
        metadata={},
        source_video="vidA.mp4",
        source_start_frame=100,
    )
    clip10 = Resampled10HzClip(
        clip_id="Together/c1",
        session_id="vidA",
        ids=[10, 20, 30, 40],
        fps_raw=30.0,
        frame_count_raw=120,
        torso_px=48.0,
        cm_per_pixel=4.75 / 48.0,
        duration_s=4.0,
        timestamps_10hz=np.arange(40, dtype=np.float32) / 10.0,
        center_xy=np.zeros((4, 40, 2), dtype=np.float32),
        velocity_xy=np.zeros((4, 40, 2), dtype=np.float32),
        heading_xy=np.zeros((4, 40, 2), dtype=np.float32),
        torso_ratio=np.ones((4, 40), dtype=np.float32),
        mean_conf=np.ones((4, 40), dtype=np.float32),
        valid_mask=np.ones((4, 40), dtype=bool),
        kps_xy=np.zeros((4, 40, 7, 2), dtype=np.float32),
        kps_mask=np.ones((4, 40, 7), dtype=bool),
        raw_frame_bounds=np.stack([np.arange(0, 120, 3), np.arange(3, 123, 3)], axis=-1).astype(np.int32),
    )
    pos_index = [{
        "behavior": "Social clustering",
        "clip_dir": "sc1",
        "original_clip_id": "c1",
        "video_filename": "vidA.mp4",
        "src_start": 120,
        "src_end": 220,
        "mouse_ids": {10, 20, 30},
    }]
    assert _overlaps_annotated_positive(raw_clip, clip10, [0, 1, 2], 5, 35, pos_index)
    # Disjoint mouse group should NOT trigger false rejection
    pos_other = [{**pos_index[0], "mouse_ids": {901, 902, 903}}]
    assert not _overlaps_annotated_positive(raw_clip, clip10, [0, 1, 2], 5, 35, pos_other)


def test_lower_bound_saturation_and_monotonic_gbdt() -> None:
    s_short = _make_sample(behavior_id=4, dur_s=5.5, sep_start_bl=1.2, sep_end_bl=4.2)
    s_long = _make_sample(behavior_id=4, dur_s=14.0, sep_start_bl=1.2, sep_end_bl=10.5)
    t_short = extract_physics_tabular_v3(s_short)
    t_long = extract_physics_tabular_v3(s_long)
    # sat_dur_5s (idx 1), far_5cm_end (idx 6), far_12cm_end (idx 7) all saturate smoothly in [0, 1] and increase
    assert 0.5 < t_short[1] < t_long[1] <= 1.0
    assert t_long[6] >= t_short[6]
    assert t_long[7] >= t_short[7]

    # Build tiny synthetic dataset and check monotonic Dispersal probability vs final sep
    samples = []
    for k in range(6):
        samples.append(_make_sample(behavior_id=4, dur_s=6.0 + k, sep_start_bl=1.0, sep_end_bl=4.0 + k))
        samples.append(_make_sample(behavior_id=2, dur_s=6.0 + k, sep_start_bl=1.0, sep_end_bl=1.0))
        samples.append(_make_sample(behavior_id=1, dur_s=4.0, sep_start_bl=4.5, sep_end_bl=1.2))
        samples.append(_make_sample(behavior_id=3, dur_s=4.0, sep_start_bl=2.0, sep_end_bl=2.0))
        neg = _make_sample(behavior_id=0, dur_s=3.0, sep_start_bl=2.5, sep_end_bl=2.5)
        samples.append(neg)
    gbdt = MonotonicPhysicsGBDTEnsemble(max_iter=30, seed=42).fit_from_samples(
        samples, synth_multipliers={1: 1, 2: 1, 3: 1, 4: 1}, seed=42, n_seeds=1
    )
    probe_small = extract_physics_tabular_v3(_make_sample(behavior_id=4, dur_s=8.0, sep_start_bl=1.0, sep_end_bl=3.5))
    probe_large = extract_physics_tabular_v3(_make_sample(behavior_id=4, dur_s=8.0, sep_start_bl=1.0, sep_end_bl=9.5))
    p_small = gbdt.predict_ovr_probs(probe_small[None, :])[0, 3]
    p_large = gbdt.predict_ovr_probs(probe_large[None, :])[0, 3]
    assert p_large >= p_small - 1e-6


@pytest.mark.parametrize("arch", ["st_hypergraph_v3", "mstcn_hyperpool_v3"])
def test_v3_models_losses_and_onnx_parity(arch: str, tmp_path: Path) -> None:
    s1 = _make_sample(behavior_id=1, dur_s=4.0, sep_start_bl=4.0, sep_end_bl=1.1, k_mice=4)
    s2 = _make_sample(behavior_id=4, dur_s=6.0, sep_start_bl=1.0, sep_end_bl=5.0, k_mice=4)
    f1 = extract_saturated_subgroup_tensors(s1)
    assert f1["node_feats"].shape == (4, 40, NODE_V3_DIM)
    assert f1["edge_feats"].shape == (4, 4, 40, EDGE_V3_DIM)
    assert f1["hyper_feats"].shape == (40, HYPER_V3_DIM)

    model = build_group_v3_model(arch, dim=32, dropout=0.1).eval()
    nf = torch.from_numpy(f1["node_feats"]).unsqueeze(0).repeat(2, 1, 1, 1)
    ef = torch.from_numpy(f1["edge_feats"]).unsqueeze(0).repeat(2, 1, 1, 1, 1)
    hf = torch.from_numpy(f1["hyper_feats"]).unsqueeze(0).repeat(2, 1, 1)
    nm = torch.from_numpy(f1["node_mask"]).unsqueeze(0).repeat(2, 1, 1)
    # Also test masked empty last frame -> must never emit NaN!
    nm[1, :, -2:] = False
    tm = torch.from_numpy(f1["time_mask"]).unsqueeze(0).repeat(2, 1)
    tm[1, -2:] = False
    mm = torch.from_numpy(f1["mouse_mask"]).unsqueeze(0).repeat(2, 1)
    dur = torch.tensor([4.0, 4.0], dtype=torch.float32)

    out = model(nf, ef, hf, nm, tm, mm, dur)
    assert out["clip_ovr_logits"].shape == (2, 4)
    assert out["frame_ovr_logits"].shape == (2, 40, 4)
    assert out["member_logits"].shape == (2, 4)
    assert out["ssl_pred"].shape == (2, 40, HYPER_V3_DIM)
    for v in out.values():
        assert torch.isfinite(v).all()

    # Check training loss + ID dropout consistency gradient flow
    model.train()
    batch = {
        "node_feats": nf,
        "edge_feats": ef,
        "hyper_feats": hf,
        "node_mask": nm,
        "time_mask": tm,
        "mouse_mask": mm,
        "gt_member_mask": torch.ones((2, 4), dtype=torch.float32),
        "duration_s": dur,
        "labels": torch.tensor([1, 4], dtype=torch.long),
        "sample_weights": torch.ones(2, dtype=torch.float32),
    }
    out_tr = model(nf, ef, hf, nm, tm, mm, dur)
    pw = compute_ovr_pos_weights([1, 4, 0, 2, 3])
    loss = compute_group_v3_loss(out_tr, batch, pw) + 0.15 * id_dropout_consistency_loss(
        model, batch, out_tr["clip_ovr_logits"], np.random.default_rng(1)
    )
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # Check ONNX export & ONNX Runtime numeric parity
    model.eval()
    wrapper = GroupV3ONNXWrapper(model).eval()
    onnx_path = tmp_path / f"{arch}.onnx"
    input_names = ["node_feats", "edge_feats", "hyper_feats", "node_mask", "time_mask", "mouse_mask", "duration_s"]
    output_names = ["clip_ovr_probs", "frame_ovr_probs", "member_probs"]
    torch.onnx.export(
        wrapper,
        (nf, ef, hf, nm, tm, mm, dur),
        str(onnx_path),
        export_params=True,
        opset_version=17,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes={
            "node_feats": {0: "batch", 1: "k", 2: "t"},
            "edge_feats": {0: "batch", 1: "k", 2: "k2", 3: "t"},
            "hyper_feats": {0: "batch", 1: "t"},
            "node_mask": {0: "batch", 1: "k", 2: "t"},
            "time_mask": {0: "batch", 1: "t"},
            "mouse_mask": {0: "batch", 1: "k"},
            "duration_s": {0: "batch"},
            "clip_ovr_probs": {0: "batch"},
            "frame_ovr_probs": {0: "batch", 1: "t"},
            "member_probs": {0: "batch", 1: "k"},
        },
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    # Test different dynamic shape (B=1, K=3, T=25)
    f2 = extract_saturated_subgroup_tensors(_make_sample(behavior_id=1, dur_s=2.5, k_mice=3))
    inp2 = (
        torch.from_numpy(f2["node_feats"]).unsqueeze(0),
        torch.from_numpy(f2["edge_feats"]).unsqueeze(0),
        torch.from_numpy(f2["hyper_feats"]).unsqueeze(0),
        torch.from_numpy(f2["node_mask"]).unsqueeze(0),
        torch.from_numpy(f2["time_mask"]).unsqueeze(0),
        torch.from_numpy(f2["mouse_mask"]).unsqueeze(0),
        torch.tensor([2.5], dtype=torch.float32),
    )
    with torch.no_grad():
        pt_o = [x.numpy() for x in wrapper(*inp2)]
    ort_o = sess.run(output_names, {n: x.numpy() for n, x in zip(input_names, inp2)})
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_o, ort_o))
    assert max_diff < 1e-4, f"{arch} ONNX parity diff={max_diff}"


def test_region_occupancy_id_recovery_and_exact_behavior_names() -> None:
    # Synthetic clip (8.0s, 80 steps at 10Hz) with 3 mice [10, 20, 30] in a huddle zone at origin:
    # Mouse 30 disappears inside zone during steps 20..50, then emerges radially outward during 51..79.
    t_len = 80
    c = np.zeros((3, t_len, 2), dtype=np.float32)
    v = np.zeros((3, t_len, 2), dtype=np.float32)
    m = np.ones((3, t_len), dtype=bool)
    c[0, :, 0] = 0.0
    c[1, :, 0] = 0.7
    # Before step 20: mouse 30 is inside huddle (0.4, 0.2)
    c[2, :20, 0] = 0.4
    c[2, :20, 1] = 0.2
    # Steps 20..50: mouse 30 is completely occluded (ID missing!)
    m[2, 20:51] = False
    # Steps 51..79: mouse 30 reappears moving radially outward (0.4 -> 4.0)
    c[2, 51:, 0] = np.linspace(1.2, 4.5, t_len - 51)
    v[2, 51:, 0] = 1.2

    h = np.zeros_like(c)
    h[:, :, 0] = 1.0
    kps = np.broadcast_to(c[:, :, None, :], (3, t_len, 7, 2)).copy()
    clip10 = Resampled10HzClip(
        clip_id="Dispersal/synth_occ",
        session_id="synth",
        ids=[10, 20, 30],
        fps_raw=30.0,
        frame_count_raw=240,
        torso_px=48.0,
        cm_per_pixel=4.75 / 48.0,
        duration_s=8.0,
        timestamps_10hz=np.arange(t_len, dtype=np.float32) / 10.0,
        center_xy=c,
        velocity_xy=v,
        heading_xy=h,
        torso_ratio=np.ones((3, t_len), dtype=np.float32),
        mean_conf=np.ones((3, t_len), dtype=np.float32),
        valid_mask=m,
        kps_xy=kps,
        kps_mask=np.broadcast_to(m[:, :, None], (3, t_len, 7)).copy(),
        raw_frame_bounds=np.stack([np.arange(0, 240, 3), np.arange(3, 243, 3)], axis=-1).astype(np.int32),
    )

    tracker = RegionOccupancyTracker()
    trace = tracker.analyze(clip10)
    reasons = {ev.reason for z in trace.zones for ev in z.recovered_events}
    assert "occluded_in_zone" in reasons
    assert "emerged_outside" in reasons

    # Even if Stage-1 only noticed visible pair [0, 1] during window (15, 65), recovery restores mouse index 2 (ID 30)
    base_props = [{"start_step": 15, "end_step": 65, "member_indices": [0, 1]}]
    aug_props = augment_proposals_with_zone_recovery(clip10, base_props, trace)
    assert any(p["member_indices"] == [0, 1, 2] and p.get("has_recovered_ids") for p in aug_props)

    events = [{
        "mouse_ids": [10, 20],
        "behavior": "Dispersal",
        "behavior_zh": "散开",
        "start_time": 1.5,
        "end_time": 7.5,
        "duration_s": 6.0,
        "start_frame": 45,
        "end_frame": 225,
        "confidence": 0.90,
        "metrics": compute_physical_metrics(clip10, [0, 1, 2], 15, 75),
    }]
    enriched = enrich_events_with_recovered_ids(clip10, events, trace)
    assert enriched[0]["mouse_ids"] == [10, 20, 30]
    assert enriched[0]["recovered_mouse_ids"] == [30]

    # Verify exact dataset folder names in fusion + video gates (never legacy aliases)
    fusion = PerBehaviorFusionModel()
    preds, probs5 = fusion.decode_5class(np.array([[0.85, 0.10, 0.10, 0.10]], dtype=np.float32))
    assert int(preds[0]) == 1
    assert DATASET_BEHAVIOR_NAMES[int(preds[0])] == "Social clustering"
    assert probs5.shape == (1, 5)
    assert _passes_v3_physical_gate(
        "Dispersal",
        {"member_count": 3, "duration_s": 8.5, "final_mean_sep_cm": 32.0, "delta_sep_cm": 22.0, "sep_ratio": 3.5},
        DEFAULT_V3_PHYSICS_BOUNDS,
    )

    # End-to-end decoder emits ONLY exact dataset names
    props = [{"start_step": 0, "end_step": 80, "member_indices": [0, 1, 2]}]
    cp = np.array([[0.05, 0.05, 0.05, 0.05, 0.90]], dtype=np.float32)
    fp = np.broadcast_to(cp[:, None, :], (1, 80, 5)).copy()
    mp = np.ones((1, 3), dtype=np.float32)
    decoded = decode_video_group_events_v3(
        clip10, props, cp, fp, mp,
        class_thresholds={n: 0.45 for n in DATASET_BEHAVIOR_NAMES[1:]},
        enforce_rules=True,
        physics_bounds=DEFAULT_V3_PHYSICS_BOUNDS,
        zone_trace=trace,
    )
    assert decoded and decoded[0]["behavior"] == "Dispersal"


def test_v3_1_fusion_decode_small_support_and_gl_gates() -> None:
    # (a) decode_5class must rank by calibrated probability, NOT prob/thr
    fusion = PerBehaviorFusionModel({
        "per_class": {
            "Social clustering": {"weights": [0.34, 0.33, 0.33], "temperature": 1.0, "threshold": 0.72},
            "Huddling": {"weights": [0.34, 0.33, 0.33], "temperature": 1.0, "threshold": 0.76},
            "Group locomotion": {"weights": [0.34, 0.33, 0.33], "temperature": 1.0, "threshold": 0.44},
            "Dispersal": {"weights": [0.34, 0.33, 0.33], "temperature": 1.0, "threshold": 0.68},
        }
    })
    preds, _ = fusion.decode_5class(np.array([[0.882, 0.0, 0.553, 0.001]], dtype=np.float32))
    assert int(preds[0]) == 1

    # (b) Group locomotion gate rejects delta_sep_cm > 4.0 and duration < 3.0s
    gl_ok = {
        "member_count": 3, "duration_s": 3.5, "mean_velocity_alignment": 0.75,
        "pair_disp_cos": 0.85, "net_centroid_disp_bl": 4.2, "path_straightness": 0.88,
        "sync_frac": 0.70, "sep_ratio": 1.05, "delta_sep_cm": 0.5, "mean_speed_bl_s": 1.2,
    }
    assert _passes_v3_physical_gate("Group locomotion", gl_ok, DEFAULT_V3_PHYSICS_BOUNDS)
    assert not _passes_v3_physical_gate("Group locomotion", {**gl_ok, "delta_sep_cm": 5.0}, DEFAULT_V3_PHYSICS_BOUNDS)
    assert not _passes_v3_physical_gate("Group locomotion", {**gl_ok, "duration_s": 2.4}, DEFAULT_V3_PHYSICS_BOUNDS)

    # (c) fit_from_oof enforces >=0.55 threshold on small-support classes and breaks plateaus upward
    y = np.array([0] * 40 + [3] * 8, dtype=np.int64)
    p = np.zeros((48, 4), dtype=np.float32)
    p[:40, 2] = 0.25
    p[40:, 2] = 0.90
    _, cfg = PerBehaviorFusionModel.fit_from_oof(y, p, p, p)
    assert cfg["per_class"]["Group locomotion"]["threshold"] >= 0.55

