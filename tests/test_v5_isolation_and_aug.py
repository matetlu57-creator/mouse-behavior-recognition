"""Unit tests for V5 zero-leakage deduplication, stratified session-disjoint splits,
in-fold-only photometric/hard-case augmentation, temporal speed warp, and nested OOF calibration.
"""
from __future__ import annotations

from collections.abc import Mapping
import logging
from typing import Any

import numpy as np
import pytest
import torch

from mouse_behavior.features_v3 import _V3_SPEED_POW1_IDX
from mouse_behavior.features_v4 import (
    FEATURE_DIM_V4,
    build_v4_dual_roi_batch_gpu,
    build_v4_video_tube_gpu,
)
from mouse_behavior.v5_splits_and_aug import (
    V4_META_COMPACT_DRIVE_ID,
    V4_ROI_TAR_DRIVE_ID,
    _V5_BINARY_MASK_FEAT_IDX,
    apply_calibrated_decoding,
    apply_consistent_v5_multimodal_aug,
    apply_v5_tube_affine_jitter,
    assign_v5_isolated_splits,
    blend_route_probabilities,
    compute_v5_hard_case_weights,
    deduplicate_unified_records,
    enrich_v5_hard_case_tags,
    evaluate_v5_predictions,
    fit_logit_bias_and_thresholds,
    fit_nested_fusion_and_calibration,
    fit_nested_oof_calibration,
    fit_train_domain_photometric_stats,
    get_v5_fold_partitions,
    mirror_v5_features,
    sample_v5_photometric_params,
    sample_v5_vision_tube_spatial_aug,
    temporal_speed_warp_multimodal,
    verify_zero_leakage,
)


def _make_record(
    *,
    dataset: str = "TOTAL",
    session_id: str = "WIN_20260919_18_26_07_Pro",
    source_video: str | None = None,
    behavior: str = "Rearing",
    label_4way: int = 1,
    clip_id: str = "clip_001",
    lighting: str | None = None,
    n_frames: int = 30,
    with_features: bool = True,
    kp_valid_frames: int = 30,
    speed_val: float = 0.8,
    is_cage_edge: bool = False,
    is_static_head_turn: bool = False,
) -> dict[str, Any]:
    sv = source_video if source_video is not None else f"{session_id}.mp4"
    if lighting is None:
        if "_dark" in sv.lower():
            lighting = "dark"
        elif "_bright" in sv.lower():
            lighting = "bright"
        else:
            lighting = "unknown"
    roi_key = f"{session_id}__{behavior}__{clip_id}"

    f4 = None
    if with_features:
        arr = np.zeros((n_frames, FEATURE_DIM_V4), dtype=np.float32)
        arr[:, 21:28] = 1.0  # kp masks
        arr[:, 50] = 1.0     # body_anchor_valid
        arr[:, 52] = 1.0     # speed_mask
        arr[:, 72] = speed_val
        arr[:, 78] = speed_val
        arr[:, 128] = float(np.exp(-speed_val / 0.15) * np.exp(-speed_val / 0.15))
        arr[:, 119] = 0.42   # heading_radial_sin
        f4 = torch.from_numpy(arr.astype(np.float16))

    km = np.zeros((n_frames, 7), dtype=bool)
    km[: min(kp_valid_frames, n_frames)] = True
    bd = np.ones((n_frames,), dtype=bool)
    obs = km.any(axis=1)
    tbox = np.tile(np.array([-0.2, -0.2, 0.2, 0.2], dtype=np.float16), (n_frames, 1))

    tags = {
        "is_cage_edge": bool(is_cage_edge),
        "is_cage_edge_rearing": bool(label_4way == 1 and is_cage_edge),
        "is_wall_hug_non_rearing": bool(label_4way in (0, 2, 3) and is_cage_edge),
        "is_static_head_turn": bool(label_4way == 2 and is_static_head_turn),
        "is_hard_case": bool((label_4way == 1 and is_cage_edge) or (label_4way == 2 and (is_cage_edge or is_static_head_turn))),
    }
    return {
        "sample_uid": f"{dataset}::{behavior}::{clip_id}",
        "dataset": dataset,
        "behavior": behavior,
        "clip_id": clip_id,
        "source_video": sv,
        "session_id": session_id,
        "lighting": lighting,
        "label_4way": int(label_4way),
        "static_known": True,
        "n_frames": n_frames,
        "roi_key": roi_key,
        "features_v4": f4,
        "kp_mask": torch.from_numpy(km),
        "box_detected": torch.from_numpy(bd),
        "observation_mask": torch.from_numpy(obs),
        "target_box_crop": torch.from_numpy(tbox),
        "tags": tags,
        "in_r1_val_ood": "20261203" in sv,
        "in_r2_val_ood": (dataset == "TOTAL" and sv not in ("session_20261110_145103_218.mp4", "session_20261110_155543_239.mp4")),
    }


def _make_22_session_realistic_corpus() -> list[dict[str, Any]]:
    """Build a compact fixture mirroring the real 22-session TOTAL + HEUR2 topology."""
    specs = [
        # (dataset, session_id, n_g, n_r, n_s, n_o, n_cer, n_sht, n_slwo)
        ("TOTAL", "WIN_20260821_14_20_49_Pro", 1, 0, 0, 5, 0, 0, 2),
        ("TOTAL", "WIN_20260821_14_24_14_Pro", 1, 1, 2, 10, 0, 1, 4),
        ("TOTAL", "WIN_20260822_14_13_59_Pro", 1, 1, 2, 12, 1, 1, 5),
        ("TOTAL", "WIN_20260822_18_03_51_Pro", 0, 0, 0, 4, 0, 0, 2),
        ("TOTAL", "WIN_20260822_18_53_17_Pro", 1, 1, 1, 5, 0, 0, 3),
        ("TOTAL", "WIN_20260822_19_11_27_Pro", 0, 2, 1, 5, 1, 0, 1),
        ("TOTAL", "WIN_20260918_10_05_46_Pro", 1, 8, 1, 4, 0, 0, 1),
        ("TOTAL", "WIN_20260919_09_37_00_Pro", 1, 4, 2, 5, 1, 0, 2),
        ("TOTAL", "WIN_20260919_18_26_07_Pro", 5, 12, 3, 5, 6, 1, 2),
        ("TOTAL", "WIN_20260919_19_28_18_Pro", 6, 10, 2, 6, 4, 1, 3),
        ("TOTAL", "WIN_20260920_09_26_52_Pro", 3, 6, 3, 3, 2, 1, 1),
        ("TOTAL", "WIN_20260920_10_31_19_Pro", 3, 7, 2, 3, 4, 1, 1),
        ("TOTAL", "large_arena_2", 2, 1, 2, 6, 1, 1, 3),
        ("TOTAL", "session_20261110_145103_218", 5, 16, 8, 20, 9, 2, 6),
        ("TOTAL", "session_20261110_155543_239", 2, 12, 6, 14, 7, 2, 4),
        ("TOTAL", "session_20261110_161406_477", 0, 0, 0, 10, 0, 0, 2),
        # HEUR2 20261203: 5 bright + 1 dark
        ("HEUR2", "session_20261203_173337_006_mice16_ant36_hikrobot_gige_bright", 2, 3, 10, 4, 2, 2, 0),
        ("HEUR2", "session_20261203_174720_114_mice16_ant36_hikrobot_gige_bright", 1, 1, 4, 2, 1, 1, 0),
        ("HEUR2", "session_20261203_175228_966_mice16_ant36_hikrobot_gige_bright", 18, 10, 45, 12, 6, 10, 2),
        ("HEUR2", "session_20261203_185312_318_mice18_ant36_hikrobot_gige_bright", 3, 2, 12, 3, 1, 2, 0),
        ("HEUR2", "session_20261203_190653_301_mice18_ant36_hikrobot_gige_bright", 14, 14, 40, 12, 8, 8, 2),
        ("HEUR2", "session_20261203_205119_625_mice20_ant36_hikrobot_gige_dark", 20, 8, 30, 5, 5, 6, 0),
    ]
    beh_names = {0: "Grooming", 1: "Rearing", 2: "Static", 3: "Moving"}
    recs: list[dict[str, Any]] = []
    idx = 0
    for ds, sess, ng, nr, ns, no, ncer, nsht, nslwo in specs:
        counts = [(0, ng), (1, nr), (2, ns), (3, no)]
        for lbl, cnt in counts:
            for j in range(cnt):
                idx += 1
                is_edge = (lbl == 1 and j < ncer) or (lbl in (0, 2, 3) and j % 3 == 0)
                is_sht = lbl == 2 and j < nsht
                spd = 0.08 if (lbl == 3 and j < nslwo) else (0.05 if lbl == 2 else 1.1)
                recs.append(
                    _make_record(
                        dataset=ds,
                        session_id=sess,
                        behavior=beh_names[lbl],
                        label_4way=lbl,
                        clip_id=f"{sess}_c{idx:04d}",
                        speed_val=spd,
                        is_cage_edge=is_edge,
                        is_static_head_turn=is_sht,
                    )
                )
    return recs


class _SpyRoiCache(Mapping):
    """Mapping wrapper that fails loudly if any forbidden (val/test) roi_key is accessed."""

    def __init__(self, data: dict[str, np.ndarray], forbidden_keys: set[str]):
        self._data = data
        self._forbidden = forbidden_keys
        self.accessed: set[str] = set()

    def __getitem__(self, key: str) -> np.ndarray:
        if key in self._forbidden:
            raise AssertionError(f"LEAKAGE: accessed forbidden val/test roi_key={key}")
        self.accessed.add(key)
        return self._data[key]

    def __contains__(self, key: object) -> bool:
        if key in self._forbidden:
            raise AssertionError(f"LEAKAGE: checked forbidden val/test roi_key={key}")
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


# =============================================================================
# 1. Deduplication, Conflict Dropping & Provenance Preservation Tests
# =============================================================================

def test_drive_id_constants_verified() -> None:
    assert V4_META_COMPACT_DRIVE_ID == "1eRIXjs0cMYN3gkyY34OaDb5O7n3y63SS"
    assert V4_ROI_TAR_DRIVE_ID == "1mVhihSnsaHtfA2PzaRkC3wDOqB_u5xum"


def test_deduplicate_merges_overlaps_drops_conflicts_and_preserves_provenance(caplog: pytest.LogCaptureFixture) -> None:
    # 1. Exact overlap on 20261110: TOTAL (has features_v4 + 30 kp frames) vs HEUR2 (no features_v4 + 10 kp frames)
    r_tot_ov = _make_record(
        dataset="TOTAL",
        session_id="session_20261110_145103_218",
        behavior="Rearing",
        label_4way=1,
        clip_id="shared_001",
        with_features=True,
        kp_valid_frames=30,
    )
    r_h2_ov = _make_record(
        dataset="HEUR2",
        session_id="session_20261110_145103_218",
        behavior="Rearing",
        label_4way=1,
        clip_id="shared_001",
        with_features=False,
        kp_valid_frames=10,
    )
    # 2. Cross-dataset label conflict on same (session_id, clip_id) with DIFFERENT behavior & roi_key!
    r_tot_conf = _make_record(
        dataset="TOTAL",
        session_id="session_20261110_145103_218",
        behavior="Grooming",
        label_4way=0,
        clip_id="Static_clip-25640_000000-000036",
        with_features=True,
    )
    r_h2_conf = _make_record(
        dataset="HEUR2",
        session_id="session_20261110_145103_218",
        behavior="Static",
        label_4way=2,
        clip_id="Static_clip-25640_000000-000036",
        with_features=False,
    )
    # 3. HEUR2-only 20261110 clip missing features_v4
    r_h2_nof4 = _make_record(
        dataset="HEUR2",
        session_id="session_20261110_155543_239",
        behavior="Moving",
        label_4way=3,
        clip_id="heur2_only_1110",
        with_features=False,
    )
    # 4. Clean Val-OOD-Clean (20261203) & Val-Total-OOD (WIN_20260919) clips
    r_ood_clean = _make_record(
        dataset="HEUR2",
        session_id="session_20261203_205119_625_mice20_ant36_hikrobot_gige_dark",
        behavior="Rearing",
        label_4way=1,
        clip_id="dark_001",
        with_features=True,
        is_cage_edge=True,
    )
    r_tot_ood = _make_record(
        dataset="TOTAL",
        session_id="WIN_20260919_18_26_07_Pro",
        behavior="Grooming",
        label_4way=0,
        clip_id="tot_ood_001",
        with_features=True,
    )

    raw = [r_h2_ov, r_tot_conf, r_h2_nof4, r_ood_clean, r_tot_ov, r_h2_conf, r_tot_ood]
    with caplog.at_level(logging.WARNING):
        deduped, rep = deduplicate_unified_records(raw, require_features_v4=True, drop_label_conflicts=True, return_report=True)

    assert rep["duplicates_merged"] == 1
    assert rep["label_conflicts_detected"] == 1
    assert rep["label_conflicts_dropped_records"] == 2
    assert rep["dropped_missing_features_v4"] == 1
    assert rep["output_records"] == 3
    assert any("label-conflicting" in m for m in caplog.messages)

    by_cid = {r["clip_id"]: r for r in deduped}
    assert "Static_clip-25640_000000-000036" not in by_cid
    assert "heur2_only_1110" not in by_cid

    # Shared clip kept TOTAL's features_v4 & merged provenance
    ov = by_cid["shared_001"]
    assert ov["has_features_v4"] is True
    assert ov["dataset"] == "TOTAL"
    assert ov["datasets_present"] == ["HEUR2", "TOTAL"]
    assert ov["in_v4_val_ood_clean"] is False
    assert ov["in_v4_val_total_ood"] is False

    assert by_cid["dark_001"]["in_v4_val_ood_clean"] is True
    assert by_cid["dark_001"]["lighting"] == "dark"
    assert by_cid["tot_ood_001"]["in_v4_val_total_ood"] is True

    # Deterministic regardless of input order
    deduped_rev = deduplicate_unified_records(list(reversed(raw)), require_features_v4=True, drop_label_conflicts=True)
    assert [r["roi_key"] for r in deduped] == [r["roi_key"] for r in deduped_rev]

    # With require_features_v4=False, the HEUR2-only 20261110 clip is retained with has_features_v4=False
    deduped_all = deduplicate_unified_records(raw, require_features_v4=False, drop_label_conflicts=True)
    assert len(deduped_all) == 4
    by_cid_all = {r["clip_id"]: r for r in deduped_all}
    assert by_cid_all["heur2_only_1110"]["has_features_v4"] is False


# =============================================================================
# 2. Strictly Per-Clip Hard-Case Tagging Tests
# =============================================================================

def test_enrich_hard_case_tags_strictly_per_clip_and_no_cross_clip_leak() -> None:
    r_dark_cer = _make_record(
        dataset="HEUR2",
        session_id="session_20261203_205119_625_mice20_ant36_hikrobot_gige_dark",
        behavior="Rearing",
        label_4way=1,
        clip_id="d_cer",
        is_cage_edge=True,
    )
    r_bright_cer = _make_record(
        dataset="HEUR2",
        session_id="session_20261203_175228_966_mice16_ant36_hikrobot_gige_bright",
        behavior="Rearing",
        label_4way=1,
        clip_id="b_cer",
        is_cage_edge=True,
    )
    r_slow_other = _make_record(behavior="Moving", label_4way=3, clip_id="slow_o", speed_val=0.07)
    r_fast_other = _make_record(behavior="Moving", label_4way=3, clip_id="fast_o", speed_val=1.50)
    r_slow_static = _make_record(behavior="Static", label_4way=2, clip_id="slow_s", speed_val=0.02)

    # Box-only fallback slow_other (no features_v4)
    r_box_slow_other = _make_record(behavior="Moving", label_4way=3, clip_id="box_slow_o", with_features=False)

    solo_slow = enrich_v5_hard_case_tags([dict(r_slow_other, tags=dict(r_slow_other["tags"]))])[0]["tags"]
    # Mix with 50 extreme-speed val/test clips -> tags for r_slow_other MUST be bit-for-bit identical!
    crowd = [
        _make_record(behavior="Moving", label_4way=3, clip_id=f"ext_{i}", speed_val=15.0)
        for i in range(50)
    ]
    batch = [r_dark_cer, r_bright_cer, r_slow_other, r_fast_other, r_slow_static, r_box_slow_other] + crowd
    enrich_v5_hard_case_tags(batch)

    assert r_slow_other["tags"] == solo_slow
    assert r_slow_other["tags"]["is_slow_other"] is True
    assert r_slow_other["tags"]["is_hard_case"] is True
    assert r_fast_other["tags"]["is_slow_other"] is False
    assert r_slow_static["tags"]["is_slow_other"] is False  # only label==3 can be slow_other
    assert r_box_slow_other["tags"]["is_slow_other"] is True

    assert r_dark_cer["tags"]["is_dark_cage_edge_rearing"] is True
    assert r_dark_cer["tags"]["is_bright_cage_edge_rearing"] is False
    assert r_bright_cer["tags"]["is_bright_cage_edge_rearing"] is True
    assert r_bright_cer["tags"]["is_dark_cage_edge_rearing"] is False


# =============================================================================
# 3. Stratified Session-Disjoint Splits & Hard Zero-Leakage Gate Tests
# =============================================================================

def test_v5_isolated_splits_22_sessions_zero_leakage_and_dark_preservation() -> None:
    recs = _make_22_session_realistic_corpus()
    recs = deduplicate_unified_records(recs)
    recs = enrich_v5_hard_case_tags(recs)
    recs = assign_v5_isolated_splits(recs, n_folds=3, seed=42)

    ver = verify_zero_leakage(recs, fold_key="v5_fold")
    assert ver["ok"] is True
    assert ver["n_folds"] == 3
    assert ver["n_sessions"] == 22

    # The two overlapping 20261110 sessions MUST land in different folds
    f_1110_a = next(r["v5_fold"] for r in recs if r["session_id"] == "session_20261110_145103_218")
    f_1110_b = next(r["v5_fold"] for r in recs if r["session_id"] == "session_20261110_155543_239")
    assert f_1110_a != f_1110_b

    # Every fold has substantial Val-OOD-Clean, TOTAL, and all 4 classes
    for f_str, f_stat in ver["folds"].items():
        assert f_stat["v4_val_ood_clean"] >= 50, f"Fold {f_str} missing Val-OOD-Clean balance"
        assert f_stat["v4_val_total_ood"] >= 20, f"Fold {f_str} missing Val-Total-OOD balance"
        assert f_stat["cage_edge_rearing"] >= 10, f"Fold {f_str} missing cage_edge_rearing balance"
        for c in range(4):
            assert f_stat["by_4way"].get(c, 0) >= 10

    # Identify which single fold contains the sole dark session
    dark_folds = {r["v5_fold"] for r in recs if r["lighting"] == "dark"}
    assert len(dark_folds) == 1
    dark_fold = next(iter(dark_folds))

    # Nested partitions: outer test strictly sealed; es_val non-empty & disjoint; dark session NEVER removed from train!
    for f in range(3):
        parts = get_v5_fold_partitions(recs, f, use_inner_es_val=True)
        assert len(parts["train"]) > 0
        assert len(parts["es_val"]) > 0
        assert len(parts["test"]) > 0
        assert len(parts["train"]) + len(parts["es_val"]) + len(parts["test"]) == len(recs)
        if f != dark_fold:
            assert any(r["lighting"] == "dark" for r in parts["train"]), "Sole dark session must remain in train_fit!"
            assert not any(r["lighting"] == "dark" for r in parts["es_val"])
            assert not any(r["lighting"] == "dark" for r in parts["test"])
        else:
            assert all(r["lighting"] != "dark" for r in parts["train"])
            assert any(r["lighting"] == "dark" for r in parts["test"])


def test_verify_zero_leakage_catches_every_leak_mode() -> None:
    base = [
        _make_record(session_id="sA", source_video="vA.mp4", behavior="Grooming", label_4way=0, clip_id="c1"),
        _make_record(session_id="sB", source_video="vB.mp4", behavior="Rearing", label_4way=1, clip_id="c2"),
    ]
    base[0]["v5_fold"] = 0
    base[1]["v5_fold"] = 1
    assert verify_zero_leakage(base)["ok"] is True

    # 1. Session leak across folds
    leak_sess = [dict(base[0]), dict(base[1], session_id="sA")]
    with pytest.raises(AssertionError, match="session_id"):
        verify_zero_leakage(leak_sess)

    # 2. Source video leak across folds
    leak_vid = [dict(base[0]), dict(base[1], source_video="vA.mp4")]
    with pytest.raises(AssertionError, match="source_video"):
        verify_zero_leakage(leak_vid)

    # 3. Duplicate roi_key inside corpus
    leak_rk = [dict(base[0]), dict(base[1], roi_key=base[0]["roi_key"])]
    with pytest.raises(AssertionError, match="Duplicate roi_key"):
        verify_zero_leakage(leak_rk)

    # 4. (behavior, clip_id) leak across folds
    leak_bcid = [dict(base[0]), dict(base[1], behavior="Grooming", clip_id="c1")]
    with pytest.raises(AssertionError, match="behavior_clip_id"):
        verify_zero_leakage(leak_bcid)

    # 5. Direct train_recs vs eval_recs leak
    with pytest.raises(AssertionError, match="train_recs and eval_recs"):
        verify_zero_leakage(base, train_recs=[base[0]], eval_recs=[base[0]])


# =============================================================================
# 4. In-Fold-Only Photometric Stats, Bright->Dark IR Synthesis & Weighting
# =============================================================================

def test_photometric_stats_strictly_train_only_with_spy_cache_and_dark_prior() -> None:
    tr_bright = [
        _make_record(dataset="HEUR2", session_id="s_b1_bright", source_video="s_b1_bright.mp4", behavior="Rearing", label_4way=1, clip_id=f"b{i}", is_cage_edge=True)
        for i in range(6)
    ]
    tr_total = [
        _make_record(dataset="TOTAL", session_id="WIN_tot1", source_video="WIN_tot1.mp4", behavior="Moving", label_4way=3, clip_id=f"t{i}")
        for i in range(6)
    ]
    val_dark = [
        _make_record(dataset="HEUR2", session_id="s_d1_dark", source_video="s_d1_dark.mp4", behavior="Rearing", label_4way=1, clip_id=f"d{i}", is_cage_edge=True)
        for i in range(6)
    ]
    enrich_v5_hard_case_tags(tr_bright + tr_total + val_dark)

    rng = np.random.default_rng(123)
    raw_cache: dict[str, np.ndarray] = {}
    for r in tr_bright + tr_total:
        raw_cache[r["roi_key"]] = np.clip(rng.normal(152.0, 36.0, size=(12, 32, 32)), 0, 255).astype(np.uint8)
    for r in val_dark:
        raw_cache[r["roi_key"]] = np.clip(rng.normal(145.0, 58.0, size=(12, 32, 32)), 0, 255).astype(np.uint8)

    forbidden = {r["roi_key"] for r in val_dark}
    spy_cache = _SpyRoiCache(raw_cache, forbidden_keys=forbidden)

    # Fold where dark session is held out -> must NEVER touch forbidden keys, uses non-leaking physics prior!
    stats_no_dark = fit_train_domain_photometric_stats(tr_bright + tr_total, spy_cache, seed=7)
    assert stats_no_dark["has_empirical_dark"] is False
    assert set(stats_no_dark["train_sessions"]) == {"WIN_tot1", "s_b1_bright"}
    assert spy_cache.accessed.isdisjoint(forbidden)

    # Fold where dark session IS in train_recs -> fits empirical dark profile!
    stats_with_dark = fit_train_domain_photometric_stats(tr_bright + tr_total + val_dark, raw_cache, seed=7)
    assert stats_with_dark["has_empirical_dark"] is True
    assert stats_with_dark["dark_ref"]["std"] > stats_with_dark["bright_ref"]["std"] + 0.05

    # Verify bright->dark IR synthesis triggers heavily on bright cage_edge_rearing & unpacks into V4 builders
    modes_cer = [sample_v5_photometric_params(tr_bright[0], stats_no_dark, rng)["mode"] for _ in range(300)]
    b2d_rate = sum(1 for m in modes_cer if m == "bright_to_dark_ir") / len(modes_cer)
    assert 0.42 <= b2d_rate <= 0.68

    forced = sample_v5_photometric_params(tr_bright[0], stats_with_dark, rng, force_mode="bright_to_dark_ir")
    assert forced["mode"] == "bright_to_dark_ir"
    photo_kwargs = {k: v for k, v in forced.items() if k != "mode"}

    # Directly verify compatibility with build_v4_dual_roi_batch_gpu and build_v4_video_tube_gpu
    t_len = 16
    gray = torch.rand((t_len, 64, 64), dtype=torch.float32)
    kp = torch.zeros((t_len, 7, 2), dtype=torch.float32)
    km = torch.ones((t_len, 7), dtype=torch.bool)
    th = torch.zeros((t_len,), dtype=torch.float32)
    det = torch.ones((t_len,), dtype=torch.bool)
    tbox = torch.tensor([-0.2, -0.2, 0.2, 0.2]).repeat(t_len, 1)
    nbox = torch.full((t_len, 2, 4), -2.0, dtype=torch.float32)
    anc = torch.tensor([0, 4, 8, 12], dtype=torch.long)

    fine, wide = build_v4_dual_roi_batch_gpu(gray, kp, km, th, det, tbox, nbox, anc, out_size=48, **photo_kwargs)
    assert fine.shape == (4, 5, 48, 48) and torch.isfinite(fine).all()
    assert wide.shape == (4, 5, 48, 48) and torch.isfinite(wide).all()

    tube, _ = build_v4_video_tube_gpu(gray, tbox, nbox, det, num_frames=8, stride=1, out_size=48, **photo_kwargs)
    assert tube.shape == (4, 8, 48, 48) and torch.isfinite(tube).all()


def test_hard_case_weights_boost_scarce_error_regimes() -> None:
    recs = [
        _make_record(dataset="HEUR2", session_id="s_d_dark", behavior="Rearing", label_4way=1, clip_id="dark_cer", is_cage_edge=True),
        _make_record(dataset="HEUR2", session_id="s_b_bright", behavior="Rearing", label_4way=1, clip_id="bright_cer", is_cage_edge=True),
        _make_record(dataset="HEUR2", session_id="s_b_bright", behavior="Rearing", label_4way=1, clip_id="norm_r", is_cage_edge=False),
        _make_record(dataset="HEUR2", session_id="s_b_bright", behavior="Static", label_4way=2, clip_id="sht", is_static_head_turn=True),
        _make_record(dataset="HEUR2", session_id="s_b_bright", behavior="Static", label_4way=2, clip_id="norm_s", is_static_head_turn=False),
        _make_record(dataset="HEUR2", session_id="s_b_bright", behavior="Moving", label_4way=3, clip_id="slow_o", speed_val=0.06),
        _make_record(dataset="HEUR2", session_id="s_b_bright", behavior="Moving", label_4way=3, clip_id="fast_o", speed_val=1.4),
    ]
    enrich_v5_hard_case_tags(recs)
    probs, lws = compute_v5_hard_case_weights(recs, max_loss_weight=4.0)

    assert probs.shape == (len(recs),)
    assert lws.shape == (len(recs),)
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-9)
    assert float(lws.max()) <= 4.0 + 1e-6
    assert float(lws.min()) >= 0.5 - 1e-6

    # Strict boost order within same class & domain
    assert probs[0] > probs[1] > probs[2]   # dark CER > bright CER > normal rearing
    assert lws[0] > lws[1] > lws[2]
    assert probs[3] > probs[4] and lws[3] > lws[4]  # static head-turn > normal static
    assert probs[5] > probs[6] and lws[5] > lws[6]  # slow_other > normal other


# =============================================================================
# 5. Consistent Multimodal Augmentation & Temporal Speed Warp Tests
# =============================================================================

def test_mirror_and_temporal_speed_warp_multimodal_consistency() -> None:
    t = 40
    f = torch.zeros((t, FEATURE_DIM_V4), dtype=torch.float32)
    f[:, 0:14] = torch.linspace(-1.0, 1.0, 14)
    f[:, 21:28] = 1.0
    f[:, 50] = 1.0
    f[:, 52] = 1.0
    f[:, 72] = 0.20
    f[:, 78] = 0.20
    f[:, 119] = 0.65
    f[:, 128] = float(np.exp(-0.20 / 0.15) ** 2)
    f[:, _V3_SPEED_POW1_IDX] = 0.20

    # Double mirror is exact identity; single mirror flips idx 119
    fm = mirror_v5_features(f)
    assert float(fm[0, 119]) == pytest.approx(-0.65, abs=1e-6)
    assert torch.allclose(mirror_v5_features(fm), f, atol=1e-6)

    vis = torch.randn((t, 192), dtype=torch.float32)
    mask = torch.ones((t,), dtype=torch.bool)
    mask[0:4] = False
    f[~mask] = 0.0
    vis[~mask] = 0.0

    # Speed up (factor = 1.25 -> shorter sequence, faster speed features, lower stationary_body_index)
    fw, vw, mw = temporal_speed_warp_multimodal(f, vis, mask, factor=1.25)
    assert fw.shape[0] == vw.shape[0] == mw.shape[0] == int(round(t / 1.25))
    assert torch.isfinite(fw).all() and torch.isfinite(vw).all()
    assert torch.all(fw[~mw] == 0.0) and torch.all(vw[~mw] == 0.0)
    # Binary validity mask channels stay strictly {0, 1}
    bin_vals = fw[:, _V5_BINARY_MASK_FEAT_IDX]
    assert torch.all((bin_vals == 0.0) | (bin_vals == 1.0))
    # Speed channels increased on valid frames
    assert float(fw[mw, 72].mean()) > float(f[mask, 72].mean()) * 1.15
    assert float(fw[mw, 128].mean()) < float(f[mask, 128].mean())

    # Works cleanly with vis_emb=None as well
    fw2, vw2, mw2 = temporal_speed_warp_multimodal(f, None, mask, factor=0.80)
    assert vw2 is None
    assert fw2.shape[0] == mw2.shape[0] == int(round(t / 0.80))

    # apply_consistent_v5_multimodal_aug: never mixes mirrored kinematics with un-mirrored dark_synth!
    rng = np.random.default_rng(99)
    vis_m = -vis
    vis_ds = vis + 10.0
    out_aug = apply_consistent_v5_multimodal_aug(
        f, vis, vis_m, mask, rng,
        vis_emb_dark_synth=vis_ds,
        vis_emb_dark_synth_mirror=None,
        mirror_prob=1.0,
        dark_synth_prob=1.0,
        speed_prob=1.0,
        max_t=24,
    )
    assert out_aug["used_dark_synth"] is True
    assert out_aug["mirrored"] is False  # forced False so features & dark_synth stay aligned!
    assert out_aug["features"].shape[0] == out_aug["vis_emb"].shape[0] == out_aug["mask"].shape[0] <= 24

    # Vision tube spatial aug + affine jitter
    sp_aug = sample_v5_vision_tube_spatial_aug(rng)
    assert 0.0 <= sp_aug["rotate_deg"] <= 360.0
    assert 0.80 <= sp_aug["speed_factor"] <= 1.25
    tube = torch.rand((4, 8, 32, 32), dtype=torch.float32)
    tube[:, 0] = 0.0  # absent frame
    tube_j = apply_v5_tube_affine_jitter(tube, scale=sp_aug["scale"], shift_x=sp_aug["shift_x"], shift_y=sp_aug["shift_y"])
    assert tube_j.shape == tube.shape and torch.isfinite(tube_j).all()
    assert float(tube_j[:, 0].abs().max()) == 0.0


# =============================================================================
# 6. Leakage-Free Nested OOF Calibration, Fusion & V5 Evaluation Tests
# =============================================================================

def test_nested_oof_calibration_fusion_and_leakage_enforcement() -> None:
    rng = np.random.default_rng(2026)
    recs = _make_22_session_realistic_corpus()
    recs = deduplicate_unified_records(recs)
    recs = enrich_v5_hard_case_tags(recs)
    recs = assign_v5_isolated_splits(recs, n_folds=3, seed=42)

    # Synthesize realistic biased OOF probabilities for Route 1 (T=30) and Route 2 (T=16):
    # Route 1 slightly under-predicts static & over-predicts rearing on static_head_turn;
    # Route 2 over-predicts static on slow_other but excels on static_head_turn.
    r1_oof, r2_oof = [], []
    for r in recs:
        lbl = int(r["label_4way"])
        tags = r["tags"]

        # Route 1 logits [30, 4]
        l1 = rng.normal(0.0, 0.35, size=(30, 4))
        l1[:, lbl] += 1.8
        l1[:, 1] += 0.65  # rearing bias
        l1[:, 2] -= 0.70  # static under-confidence
        if tags["is_static_head_turn"]:
            l1[:, 1] += 1.4
        p1 = np.exp(l1 - l1.max(axis=1, keepdims=True))
        p1 /= p1.sum(axis=1, keepdims=True)

        # Route 2 logits [16, 4]
        l2 = rng.normal(0.0, 0.35, size=(16, 4))
        l2[:, lbl] += 1.8
        if tags["is_slow_other"]:
            l2[:, 2] += 1.5  # slow_other -> static FP tendency
        p2 = np.exp(l2 - l2.max(axis=1, keepdims=True))
        p2 /= p2.sum(axis=1, keepdims=True)

        base_meta = {
            "sample_uid": r["sample_uid"],
            "roi_key": r["roi_key"],
            "session_id": r["session_id"],
            "dataset": r["dataset"],
            "lighting": r["lighting"],
            "label_4way": lbl,
            "v5_fold": r["v5_fold"],
            "in_v4_val_ood_clean": r["in_v4_val_ood_clean"],
            "in_v4_val_total_ood": r["in_v4_val_total_ood"],
            "tags": tags,
        }
        r1_oof.append(dict(base_meta, probs_frame=p1.astype(np.float32)))
        r2_oof.append(dict(base_meta, probs_frame=p2.astype(np.float32)))

    # 1. Strict nested OOF calibration on Route 1
    nested = fit_nested_oof_calibration(r1_oof, fold_key="v5_fold")
    for f in (0, 1, 2):
        fold_f_sessions = {r["session_id"] for r in r1_oof if r["v5_fold"] == f}
        assert set(nested["per_fold_calibs"][f]["fit_sessions"]).isdisjoint(fold_f_sessions)
        assert f not in nested["per_fold_calibs"][f]["fit_folds"]

    ev = evaluate_v5_predictions(
        r1_oof,
        per_fold_calibs=nested["per_fold_calibs"],
        fold_key="v5_fold",
        strict_calib_isolation=True,
    )
    assert ev["raw"]["clips"] == len(r1_oof)
    assert ev["calibrated"]["clips"] == len(r1_oof)
    # Calibration improves macro_3target F1 on biased synthetic OOF!
    assert ev["calibrated"]["clip_level"]["macro_3target"]["f1"] > ev["raw"]["clip_level"]["macro_3target"]["f1"]
    # All required hard-case & lighting & domain diagnostics present
    hc = ev["calibrated"]["hard_case_diagnostics"]
    for key in (
        "cage_edge_rearing_fn_rate",
        "cage_edge_rearing_bright_fn_rate",
        "cage_edge_rearing_dark_fn_rate",
        "wall_hug_non_rearing_to_rearing_fp_rate",
        "static_head_turn_to_rearing_fp_rate",
        "slow_other_to_static_fp_rate",
    ):
        assert key in hc and hc[key]["clips"] > 0
    assert "bright" in ev["calibrated"]["lighting_split"]
    assert "dark" in ev["calibrated"]["lighting_split"]
    assert "v4_val_ood_clean" in ev["calibrated"]["domain_split"]
    assert "v4_val_total_ood" in ev["calibrated"]["domain_split"]

    # Negative check: passing deploy_calib (fit on all sessions) with strict_calib_isolation=True MUST fail!
    with pytest.raises(AssertionError, match="Calibration leakage"):
        evaluate_v5_predictions(r1_oof, calib=nested["deploy_calib"], strict_calib_isolation=True)

    # 2. Strict nested OOF Fusion (Route 1 T=30 + Route 2 T=16)
    blended = blend_route_probabilities(r1_oof[0]["probs_frame"], r2_oof[0]["probs_frame"], alpha=0.5)
    assert blended.shape == (30, 4)
    assert np.allclose(blended.sum(axis=1), 1.0, atol=1e-6)

    fus = fit_nested_fusion_and_calibration(
        r1_oof,
        r2_oof,
        fold_key="v5_fold",
        alpha_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
    )
    assert fus["n_aligned_clips"] == len(r1_oof)
    assert fus["evaluation"]["calibrated"]["clip_level"]["macro_3target"]["f1"] is not None
    for f in (0, 1, 2):
        fold_f_sessions = {r["session_id"] for r in r1_oof if r["v5_fold"] == f}
        assert set(fus["per_fold_fusion"][f]["calib"]["fit_sessions"]).isdisjoint(fold_f_sessions)

    # 3. Threshold gating check in apply_calibrated_decoding
    p_demo = np.array([[0.45, 0.20, 0.15, 0.20]], dtype=np.float64)
    _, pr_default = apply_calibrated_decoding(p_demo, {"temperature": 1.0, "logit_bias": [0, 0, 0, 0]})
    _, pr_gated = apply_calibrated_decoding(p_demo, {"temperature": 1.0, "logit_bias": [0, 0, 0, 0], "class_thresholds": {"grooming": 0.60}})
    assert int(pr_default[0]) == 0
    assert int(pr_gated[0]) == 3
