"""Group v3 video proposal generation, lower-bound physical decoding, ID recovery & inference."""
from __future__ import annotations

from collections import defaultdict
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .group_data import (
    DATASET_BEHAVIOR_NAMES,
    DATASET_BEHAVIOR_ZH,
    LEGACY_TO_DATASET_NAME,
    Resampled10HzClip,
    TARGET_HZ,
    load_group_clip,
    resample_tracks_10hz,
    slice_or_resample_subgroup,
)
from .group_features_v3 import extract_physics_tabular_v3, extract_saturated_subgroup_tensors
from .group_id_recovery import (
    RegionOccupancyTracker,
    augment_proposals_with_zone_recovery,
    enrich_events_with_recovered_ids,
)
from .group_models_v3 import (
    MonotonicPhysicsGBDTEnsemble,
    PerBehaviorFusionModel,
    build_group_v3_model,
    load_or_refit_gbdt_v3,
)
from .group_video import (
    _jaccard,
    collate_feature_dicts,
    compute_physical_metrics,
    propose_window_subgroups,
)

V3_MIN_DURATION_SEC: dict[str, float] = {
    "Social clustering": 3.0,
    "Huddling": 5.0,
    "Group locomotion": 3.0,
    "Dispersal": 5.0,
}

# Lower-bound physical & topological bounds calibrated safely without upper-end duration/sep truncation
DEFAULT_V3_PHYSICS_BOUNDS: dict[str, dict[str, float]] = {
    "Social clustering": {
        "min_duration_s": 3.0,
        "max_delta_sep_cm": -1.0,
        "max_sep_ratio": 0.94,
        "max_final_mean_sep_cm": 15.0,
    },
    "Huddling": {
        "min_duration_s": 5.0,
        "max_final_mean_sep_cm": 13.5,
        "max_mean_sep_cm": 13.5,
        "max_delta_sep_cm": 4.0,
        "max_net_centroid_disp_bl": 2.6,
    },
    "Group locomotion": {
        "min_duration_s": 3.0,
        "min_alignment": 0.45,
        "min_pair_disp_cos": 0.42,
        "min_net_centroid_disp_bl": 2.8,
        "min_path_straightness": 0.55,
        "min_sync_frac": 0.32,
        "max_sep_ratio": 1.30,
        "max_delta_sep_cm": 4.0,
        "min_speed_bl_s": 0.50,
    },
    "Dispersal": {
        "min_duration_s": 5.0,
        "min_final_mean_sep_cm": 5.0,
        "min_delta_sep_cm": 1.5,
        "min_sep_ratio": 1.10,
    },
}


def calibrate_v3_physics_bounds(stats: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    """Derive lower-bound physical gates from Train stats only (exact dataset folder names)."""
    bounds = copy.deepcopy(DEFAULT_V3_PHYSICS_BOUNDS)
    if not stats:
        return bounds
    raw_per = stats.get("per_class") if isinstance(stats.get("per_class"), dict) else stats
    if not isinstance(raw_per, dict):
        return bounds

    per_cls = {LEGACY_TO_DATASET_NAME.get(k, k): v for k, v in raw_per.items()}

    def _q(cls_name: str, metric: str, q_key: str) -> float | None:
        cls_obj = per_cls.get(cls_name)
        if not isinstance(cls_obj, dict):
            return None
        q_map = cls_obj.get("quantiles", cls_obj)
        m_obj = q_map.get(metric)
        if isinstance(m_obj, dict) and q_key in m_obj and m_obj[q_key] is not None:
            return float(m_obj[q_key])
        return None

    sc_fs_p95 = _q("Social clustering", "final_mean_sep_cm", "p95")
    if sc_fs_p95 is not None:
        bounds["Social clustering"]["max_final_mean_sep_cm"] = round(max(14.0, sc_fs_p95 * 1.45), 3)
    sc_sr_p95 = _q("Social clustering", "sep_ratio", "p95")
    if sc_sr_p95 is not None:
        bounds["Social clustering"]["max_sep_ratio"] = round(min(0.95, max(0.80, sc_sr_p95 * 1.50)), 3)

    hud_fs_p95 = _q("Huddling", "final_mean_sep_cm", "p95")
    if hud_fs_p95 is not None:
        bounds["Huddling"]["max_final_mean_sep_cm"] = round(max(12.5, hud_fs_p95 * 1.35), 3)
        bounds["Huddling"]["max_mean_sep_cm"] = round(max(12.5, hud_fs_p95 * 1.35), 3)
    hud_cd_p95 = _q("Huddling", "net_centroid_disp_bl", "p95")
    if hud_cd_p95 is not None:
        bounds["Huddling"]["max_net_centroid_disp_bl"] = round(max(2.4, hud_cd_p95 * 1.65), 3)

    gl_al_p05 = _q("Group locomotion", "mean_velocity_alignment", "p05")
    if gl_al_p05 is not None:
        bounds["Group locomotion"]["min_alignment"] = round(max(0.42, min(0.58, gl_al_p05 * 0.85)), 3)
    gl_cd_p05 = _q("Group locomotion", "net_centroid_disp_bl", "p05")
    if gl_cd_p05 is not None:
        bounds["Group locomotion"]["min_net_centroid_disp_bl"] = round(max(2.5, gl_cd_p05 * 0.65), 3)
    gl_pdc_p05 = _q("Group locomotion", "pair_disp_cos", "p05")
    if gl_pdc_p05 is not None:
        bounds["Group locomotion"]["min_pair_disp_cos"] = round(max(0.40, min(0.62, gl_pdc_p05 * 0.78)), 3)
    gl_spd_p05 = _q("Group locomotion", "mean_speed_bl_s", "p05")
    if gl_spd_p05 is not None:
        bounds["Group locomotion"]["min_speed_bl_s"] = round(max(0.45, min(0.80, gl_spd_p05 * 0.65)), 3)

    disp_d_p05 = _q("Dispersal", "delta_sep_cm", "p05")
    if disp_d_p05 is not None:
        bounds["Dispersal"]["min_delta_sep_cm"] = round(max(1.0, min(3.5, disp_d_p05 * 0.40)), 3)
    return bounds


def load_v3_physics_bounds(stats_json_path: str | Path | None = None) -> dict[str, dict[str, float]]:
    if stats_json_path is None:
        return copy.deepcopy(DEFAULT_V3_PHYSICS_BOUNDS)
    p = Path(stats_json_path)
    if not p.is_file():
        return copy.deepcopy(DEFAULT_V3_PHYSICS_BOUNDS)
    return calibrate_v3_physics_bounds(json.loads(p.read_text(encoding="utf-8-sig")))


def _passes_v3_physical_gate(
    cls_name: str,
    metrics: dict[str, float],
    bounds: dict[str, dict[str, float]],
    *,
    allow_recovered_min_count: bool = False,
) -> bool:
    min_cnt = 2 if allow_recovered_min_count else 3
    if metrics["member_count"] < min_cnt:
        return False
    b = bounds.get(cls_name, {})
    min_dur = float(b.get("min_duration_s", V3_MIN_DURATION_SEC[cls_name]))
    if metrics["duration_s"] < min_dur:
        return False

    if cls_name == "Social clustering":
        if metrics["delta_sep_cm"] > float(b.get("max_delta_sep_cm", -1.0)):
            return False
        if metrics["sep_ratio"] > float(b.get("max_sep_ratio", 0.94)):
            return False
        if metrics["final_mean_sep_cm"] > float(b.get("max_final_mean_sep_cm", 15.0)):
            return False
    elif cls_name == "Huddling":
        if metrics["final_mean_sep_cm"] > float(b.get("max_final_mean_sep_cm", 13.5)):
            return False
        if metrics["mean_sep_cm"] > float(b.get("max_mean_sep_cm", 13.5)):
            return False
        if metrics["delta_sep_cm"] > float(b.get("max_delta_sep_cm", 4.0)):
            return False
        if metrics["net_centroid_disp_bl"] > float(b.get("max_net_centroid_disp_bl", 2.6)):
            return False
    elif cls_name == "Group locomotion":
        if metrics["mean_velocity_alignment"] < float(b.get("min_alignment", 0.45)):
            return False
        if metrics["pair_disp_cos"] < float(b.get("min_pair_disp_cos", 0.42)):
            return False
        if metrics["net_centroid_disp_bl"] < float(b.get("min_net_centroid_disp_bl", 2.8)):
            return False
        if metrics["path_straightness"] < float(b.get("min_path_straightness", 0.55)):
            return False
        if metrics["sync_frac"] < float(b.get("min_sync_frac", 0.32)):
            return False
        if metrics["sep_ratio"] > float(b.get("max_sep_ratio", 1.30)):
            return False
        if metrics["delta_sep_cm"] > float(b.get("max_delta_sep_cm", 4.0)):
            return False
        if metrics.get("mean_speed_bl_s", 1.0) < float(b.get("min_speed_bl_s", 0.50)):
            return False
    elif cls_name == "Dispersal":
        if metrics["final_mean_sep_cm"] <= float(b.get("min_final_mean_sep_cm", 5.0)):
            return False
        if metrics["delta_sep_cm"] < float(b.get("min_delta_sep_cm", 1.5)):
            return False
        if metrics["sep_ratio"] < float(b.get("min_sep_ratio", 1.10)):
            return False
    return True


def _nms_events_v3(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Same-class dedup + temporal containment cross-class NMS (exact dataset folder names)."""
    ordered = sorted(events, key=lambda e: (-e["confidence"], -e["duration_s"]))
    kept: list[dict[str, Any]] = []
    for ev in ordered:
        s_ev = set(ev["mouse_ids"])
        dur_ev = max(1e-6, float(ev["end_time"]) - float(ev["start_time"]))
        suppress = False
        evict_indices: list[int] = []

        for idx, k_ev in enumerate(kept):
            s_k = set(k_ev["mouse_ids"])
            dur_k = max(1e-6, float(k_ev["end_time"]) - float(k_ev["start_time"]))
            inter = max(0.0, min(ev["end_time"], k_ev["end_time"]) - max(ev["start_time"], k_ev["start_time"]))
            if inter <= 0.0:
                continue
            union = max(1e-6, max(ev["end_time"], k_ev["end_time"]) - min(ev["start_time"], k_ev["start_time"]))
            t_iou = inter / union
            m_jac = _jaccard(s_ev, s_k)
            ov_coef = len(s_ev & s_k) / max(1, min(len(s_ev), len(s_k)))
            t_contain_ev_in_k = inter / dur_ev
            t_contain_k_in_ev = inter / dur_k
            t_contain_min = inter / min(dur_ev, dur_k)

            if k_ev["behavior"] == ev["behavior"]:
                if (t_iou >= 0.30 or t_contain_min >= 0.70) and ov_coef >= 0.50:
                    suppress = True
                    break
            else:
                if t_iou >= 0.70 and m_jac >= 0.70:
                    suppress = True
                    break
                if ov_coef >= 0.65:
                    if dur_k >= dur_ev and t_contain_ev_in_k >= 0.75:
                        suppress = True
                        break
                    if t_contain_k_in_ev >= 0.75 and (
                        (ev["behavior"] == "Dispersal" and dur_ev > dur_k)
                        or (dur_ev >= 1.35 * dur_k and ev["confidence"] >= 0.80 * k_ev["confidence"])
                    ):
                        evict_indices.append(idx)
                elif ov_coef >= 0.50:
                    if (
                        k_ev["behavior"] == "Dispersal"
                        and dur_k >= 6.0
                        and dur_k > dur_ev
                        and ev["behavior"] in ("Group locomotion", "Social clustering")
                        and t_contain_ev_in_k >= 0.75
                    ):
                        suppress = True
                        break
                    if (
                        ev["behavior"] == "Dispersal"
                        and dur_ev >= 6.0
                        and dur_ev > dur_k
                        and k_ev["behavior"] in ("Group locomotion", "Social clustering")
                        and t_contain_k_in_ev >= 0.75
                    ):
                        evict_indices.append(idx)

        if not suppress:
            if evict_indices:
                evict_set = set(evict_indices)
                kept = [k_ev for idx, k_ev in enumerate(kept) if idx not in evict_set]
            kept.append(ev)

    kept.sort(key=lambda e: (e["start_time"], e["behavior"]))
    return kept


class GroupV3Bundle:
    """Loaded v3 dual neural ensembles + MonotonicPhysicsGBDT + PerBehaviorFusion."""

    def __init__(
        self,
        hg_models: list[torch.nn.Module],
        ms_models: list[torch.nn.Module],
        gbdt: MonotonicPhysicsGBDTEnsemble,
        fusion: PerBehaviorFusionModel,
        device: torch.device,
        precision: str = "fp32",
    ) -> None:
        self.hg_models = hg_models
        self.ms_models = ms_models
        self.gbdt = gbdt
        self.fusion = fusion
        self.device = device
        self.precision = precision

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "cpu",
        precision: str = "fp32",
        compile_models: bool = False,
        train_cache_path: str | Path | None = None,
    ) -> "GroupV3Bundle":
        mdir = Path(model_dir)
        dev = torch.device(device)

        def _load_family(sub: str, default_arch: str) -> list[torch.nn.Module]:
            paths = sorted((mdir / sub).glob("seed_*.pt"))
            if not paths:
                raise FileNotFoundError(f"No checkpoints matching seed_*.pt in {mdir / sub}")
            loaded = []
            for cp in paths:
                ckpt = torch.load(cp, map_location=dev, weights_only=False)
                m = build_group_v3_model(
                    ckpt.get("model_name", default_arch),
                    dim=int(ckpt.get("dim", 64)),
                    dropout=float(ckpt.get("dropout", 0.22)),
                ).to(dev).eval()
                m.load_state_dict(ckpt["state_dict"])
                if compile_models and hasattr(torch, "compile") and dev.type == "cuda":
                    m = torch.compile(m, mode="reduce-overhead")
                loaded.append(m)
            return loaded

        hg_models = _load_family("st_hypergraph_v3", "st_hypergraph_v3")
        ms_models = _load_family("mstcn_hyperpool_v3", "mstcn_hyperpool_v3")

        gbdt = load_or_refit_gbdt_v3(
            mdir / "gbdt_v3.pkl",
            train_samples_path=train_cache_path or (mdir / "cache" / "train_samples.pkl"),
            config_path=mdir / "gbdt_config_v3.json",
        )
        fusion_cfg = json.loads((mdir / "fusion_config_v3.json").read_text(encoding="utf-8"))
        fusion = PerBehaviorFusionModel(fusion_cfg)
        return cls(hg_models, ms_models, gbdt, fusion, dev, precision=precision)


def generate_v3_video_proposals(clip10: Resampled10HzClip) -> list[dict[str, Any]]:
    """Generate multi-scale sliding-window subgroup proposals matching v2 recall."""
    t_len = len(clip10.timestamps_10hz)
    if t_len < 20:
        return []
    wins: list[tuple[int, int]] = []
    if t_len <= 115:
        wins.append((0, t_len))
    win_specs = [(45, 22), (75, 35), (120, 50)]
    if t_len > 150:
        win_specs.append((150, 75))
    for win_len, stride in win_specs:
        if t_len < max(win_len - 5, 25):
            continue
        if t_len <= win_len:
            wins.append((0, t_len))
            continue
        starts = list(range(0, t_len - win_len + 1, stride))
        if starts[-1] != t_len - win_len:
            starts.append(t_len - win_len)
        for st in starts:
            wins.append((st, st + win_len))

    seen_win: set[tuple[int, int]] = set()
    proposals: list[dict[str, Any]] = []
    for st, en in wins:
        if (st, en) in seen_win:
            continue
        seen_win.add((st, en))
        for grp in propose_window_subgroups(clip10, st, en):
            proposals.append({"start_step": st, "end_step": en, "member_indices": grp})
    return proposals


@torch.no_grad()
def score_proposals_v3(
    bundle: GroupV3Bundle,
    clip10: Resampled10HzClip,
    proposals: list[dict[str, Any]],
    *,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score Stage-1 proposals with HG + MSTCN + MonotonicPhysicsGBDT -> fused OvR probs [P, 5]."""
    if not proposals:
        return (
            np.zeros((0, 5), dtype=np.float32),
            np.zeros((0, 1, 5), dtype=np.float32),
            np.zeros((0, 1), dtype=np.float32),
        )

    feat_items: list[dict[str, np.ndarray]] = []
    tab_rows: list[np.ndarray] = []
    for prop in proposals:
        item = slice_or_resample_subgroup(clip10, prop["member_indices"], prop["start_step"], prop["end_step"])
        feat_items.append(extract_saturated_subgroup_tensors(item))
        tab_rows.append(extract_physics_tabular_v3(item))

    x_tab = np.stack(tab_rows, axis=0)
    p_gbdt = bundle.gbdt.predict_ovr_probs(x_tab)  # [P, 4]

    use_amp = bundle.device.type == "cuda" and bundle.precision in ("fp16", "bf16")
    amp_dtype = torch.bfloat16 if bundle.precision == "bf16" else torch.float16

    p_hg_list, f_hg_list, m_hg_list = [], [], []
    p_ms_list, f_ms_list, m_ms_list = [], [], []
    max_t = max(it["node_feats"].shape[1] for it in feat_items)
    max_k = max(it["node_feats"].shape[0] for it in feat_items)

    for st_i in range(0, len(feat_items), batch_size):
        batch = collate_feature_dicts(feat_items[st_i:st_i + batch_size])
        nf = batch["node_feats"].to(bundle.device)
        ef = batch["edge_feats"].to(bundle.device)
        hf = batch["hyper_feats"].to(bundle.device)
        nm = batch["node_mask"].to(bundle.device)
        tm = batch["time_mask"].to(bundle.device)
        mm = batch["mouse_mask"].to(bundle.device)
        dur = batch["duration_s"].to(bundle.device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            hg_c, hg_f, hg_m = 0.0, 0.0, 0.0
            for mdl in bundle.hg_models:
                out = mdl(nf, ef, hf, nm, tm, mm, dur)
                hg_c = hg_c + torch.sigmoid(out["clip_ovr_logits"]).float() / len(bundle.hg_models)
                hg_f = hg_f + torch.sigmoid(out["frame_ovr_logits"]).float() / len(bundle.hg_models)
                hg_m = hg_m + torch.sigmoid(out["member_logits"]).float() / len(bundle.hg_models)

            ms_c, ms_f, ms_m = 0.0, 0.0, 0.0
            for mdl in bundle.ms_models:
                out = mdl(nf, ef, hf, nm, tm, mm, dur)
                ms_c = ms_c + torch.sigmoid(out["clip_ovr_logits"]).float() / len(bundle.ms_models)
                ms_f = ms_f + torch.sigmoid(out["frame_ovr_logits"]).float() / len(bundle.ms_models)
                ms_m = ms_m + torch.sigmoid(out["member_logits"]).float() / len(bundle.ms_models)

        fc_hg = hg_f.cpu().numpy()
        fc_ms = ms_f.cpu().numpy()
        mc_hg = hg_m.cpu().numpy()
        mc_ms = ms_m.cpu().numpy()
        if fc_hg.shape[1] < max_t:
            pad_t = max_t - fc_hg.shape[1]
            fc_hg = np.pad(fc_hg, ((0, 0), (0, pad_t), (0, 0)))
            fc_ms = np.pad(fc_ms, ((0, 0), (0, pad_t), (0, 0)))
        if mc_hg.shape[1] < max_k:
            pad_k = max_k - mc_hg.shape[1]
            mc_hg = np.pad(mc_hg, ((0, 0), (0, pad_k)))
            mc_ms = np.pad(mc_ms, ((0, 0), (0, pad_k)))

        p_hg_list.append(hg_c.cpu().numpy())
        p_ms_list.append(ms_c.cpu().numpy())
        f_hg_list.append(fc_hg)
        f_ms_list.append(fc_ms)
        m_hg_list.append(mc_hg)
        m_ms_list.append(mc_ms)

    p_hg = np.concatenate(p_hg_list, axis=0)
    p_ms = np.concatenate(p_ms_list, axis=0)
    f_hg = np.concatenate(f_hg_list, axis=0)
    f_ms = np.concatenate(f_ms_list, axis=0)
    m_probs = 0.5 * (np.concatenate(m_hg_list, axis=0) + np.concatenate(m_ms_list, axis=0))

    fused_ovr = bundle.fusion.fuse_ovr_probs(p_hg, p_ms, p_gbdt)  # [P, 4]
    _, clip_probs_5 = bundle.fusion.decode_5class(fused_ovr)      # [P, 5]

    frame_ovr = np.zeros_like(f_hg)
    for b_idx in range(4):
        w_hg, w_ms, w_gb = bundle.fusion.weights[b_idx]
        w_neural = max(float(w_hg + w_ms), 1e-6)
        frame_ovr[:, :, b_idx] = (w_hg * f_hg[:, :, b_idx] + w_ms * f_ms[:, :, b_idx]) / w_neural
    f_none = np.clip(1.0 - np.max(frame_ovr, axis=-1, keepdims=True), 0.0, 1.0)
    frame_probs_5 = np.concatenate([f_none, frame_ovr], axis=-1).astype(np.float32)
    return clip_probs_5, frame_probs_5, m_probs.astype(np.float32)


def decode_video_group_events_v3(
    clip10: Resampled10HzClip,
    proposals: list[dict[str, Any]],
    clip_probs: np.ndarray,    # [P, 5]
    frame_probs: np.ndarray,   # [P, T_max, 5]
    member_probs: np.ndarray,  # [P, K_max]
    *,
    class_thresholds: dict[str, float] | None = None,
    member_threshold: float = 0.35,
    enforce_rules: bool = True,
    physics_bounds: dict[str, dict[str, float]] | None = None,
    stats_json: str | Path | None = None,
    zone_trace: Any = None,
) -> list[dict[str, Any]]:
    """Decode Stage-1 v3 proposals using exact dataset folder names, physical gates, ID recovery & NMS."""
    if class_thresholds is None:
        class_thresholds = {name: 0.45 for name in DATASET_BEHAVIOR_NAMES[1:]}
    if physics_bounds is None:
        physics_bounds = load_v3_physics_bounds(stats_json)

    thr_vec = np.array(
        [float(class_thresholds.get(name, 0.45)) for name in DATASET_BEHAVIOR_NAMES[1:]],
        dtype=np.float32,
    )

    win_dets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, prop in enumerate(proposals):
        probs = clip_probs[i]
        eligible_pos = [
            pos for pos in range(4)
            if float(probs[pos + 1]) >= float(thr_vec[pos])
        ]
        if not eligible_pos:
            continue
        eligible_pos.sort(
            key=lambda pos: float(probs[pos + 1]),
            reverse=True,
        )

        mem_idx = list(prop["member_indices"])
        k_len = len(mem_idx)
        m_scores = member_probs[i, :k_len]
        kept_pos = [j for j in range(k_len) if float(m_scores[j]) >= member_threshold]
        refined_idx = [mem_idx[j] for j in kept_pos] if len(kept_pos) >= 3 else mem_idx

        st, en = int(prop["start_step"]), int(prop["end_step"])
        has_rec = bool(prop.get("has_recovered_ids", False))
        chosen_pos: int | None = None
        if enforce_rules:
            win_metrics = compute_physical_metrics(clip10, refined_idx, st, en)
            for pos in eligible_pos:
                cname = DATASET_BEHAVIOR_NAMES[pos + 1]
                if _passes_v3_physical_gate(
                    cname,
                    win_metrics,
                    physics_bounds,
                    allow_recovered_min_count=(has_rec and cname in ("Huddling", "Dispersal")),
                ):
                    chosen_pos = pos
                    break
            if chosen_pos is None:
                continue
        else:
            chosen_pos = eligible_pos[0]

        cls_id = chosen_pos + 1
        cls_name = DATASET_BEHAVIOR_NAMES[cls_id]
        score = float(probs[cls_id])
        t_real = min(en - st, frame_probs.shape[1])
        win_dets[cls_name].append({
            "behavior": cls_name,
            "score": score,
            "member_indices": refined_idx,
            "mouse_ids": [clip10.ids[idx] for idx in refined_idx],
            "start_step": st,
            "end_step": en,
            "frame_curve": frame_probs[i, :t_real, cls_id],
            "has_recovered_ids": has_rec,
        })

    events: list[dict[str, Any]] = []
    t_total = len(clip10.timestamps_10hz)
    for cls_name, dets in win_dets.items():
        dets.sort(key=lambda d: (d["start_step"], -d["score"]))
        clusters: list[list[dict[str, Any]]] = []
        for det in dets:
            placed = False
            for cl in clusters:
                cl_end = max(x["end_step"] for x in cl)
                cl_members = set().union(*(x["mouse_ids"] for x in cl))
                if det["start_step"] <= cl_end + 10 and _jaccard(det["mouse_ids"], cl_members) >= 0.45:
                    cl.append(det)
                    placed = True
                    break
            if not placed:
                clusters.append([det])

        for cl in clusters:
            best_det = max(cl, key=lambda x: x["score"])
            st = min(x["start_step"] for x in cl)
            en = max(x["end_step"] for x in cl)
            has_rec = any(x.get("has_recovered_ids", False) for x in cl)
            mem_votes: dict[int, float] = defaultdict(float)
            total_w = 0.0
            for x in cl:
                total_w += x["score"]
                for idx in x["member_indices"]:
                    mem_votes[idx] += x["score"]
            merged_idx = sorted([idx for idx, w in mem_votes.items() if w >= 0.40 * total_w])
            if len(merged_idx) < 3:
                merged_idx = sorted(best_det["member_indices"])

            curve_sum = np.zeros(en - st, dtype=np.float32)
            curve_cnt = np.zeros(en - st, dtype=np.float32)
            for x in cl:
                xs, xe = x["start_step"] - st, x["end_step"] - st
                c_res = x["frame_curve"]
                if len(c_res) != (xe - xs):
                    c_res = np.interp(
                        np.linspace(0, len(c_res) - 1, xe - xs),
                        np.arange(len(c_res)),
                        c_res,
                    ).astype(np.float32)
                curve_sum[xs:xe] += c_res * x["score"]
                curve_cnt[xs:xe] += x["score"]
            curve = curve_sum / np.maximum(curve_cnt, 1e-6)
            if (en - st) > 120:
                active_steps = np.flatnonzero(curve >= 0.30)
                if len(active_steps) >= 20:
                    st_ref = st + int(active_steps[0])
                    en_ref = st + int(active_steps[-1]) + 1
                    st, en = st_ref, en_ref

            st = max(0, min(st, t_total - 1))
            en = max(st + 1, min(en, t_total))
            metrics = compute_physical_metrics(clip10, merged_idx, st, en)
            if enforce_rules and not _passes_v3_physical_gate(
                cls_name,
                metrics,
                physics_bounds,
                allow_recovered_min_count=(has_rec and cls_name in ("Huddling", "Dispersal")),
            ):
                continue

            start_frame = int(clip10.raw_frame_bounds[st, 0])
            end_frame = int(clip10.raw_frame_bounds[en - 1, 1]) - 1
            events.append({
                "mouse_ids": [int(clip10.ids[idx]) for idx in merged_idx],
                "recovered_mouse_ids": [],
                "behavior": cls_name,
                "behavior_zh": DATASET_BEHAVIOR_ZH[cls_name],
                "start_time": round(float(st / TARGET_HZ), 3),
                "end_time": round(float(en / TARGET_HZ), 3),
                "duration_s": round(float(metrics["duration_s"]), 3),
                "start_frame": start_frame,
                "end_frame": end_frame,
                "confidence": round(float(best_det["score"]), 4),
                "metrics": metrics,
            })

    if zone_trace is not None:
        events = enrich_events_with_recovered_ids(clip10, events, zone_trace)
    return _nms_events_v3(events)


def predict_video_directory_v3(
    directory: str | Path,
    bundle: GroupV3Bundle,
    *,
    physics_bounds: dict[str, dict[str, float]] | None = None,
    stats_json: str | Path | None = None,
    enforce_rules: bool = True,
    use_id_recovery: bool = True,
) -> dict[str, Any]:
    """End-to-end Group v3 prediction from raw clip directory (tracks.json + metadata.json)."""
    clip = load_group_clip(directory, require_annotations=False)
    clip10 = resample_tracks_10hz(clip)
    proposals = generate_v3_video_proposals(clip10)
    trace = RegionOccupancyTracker().analyze(clip10) if use_id_recovery else None
    if use_id_recovery and trace is not None:
        proposals = augment_proposals_with_zone_recovery(clip10, proposals, trace)

    c_probs, f_probs, m_probs = score_proposals_v3(bundle, clip10, proposals)
    class_thresholds = {
        name: float(bundle.fusion.thresholds[idx])
        for idx, name in enumerate(DATASET_BEHAVIOR_NAMES[1:])
    }
    bounds = physics_bounds if physics_bounds is not None else load_v3_physics_bounds(stats_json)
    events = decode_video_group_events_v3(
        clip10,
        proposals,
        c_probs,
        f_probs,
        m_probs,
        class_thresholds=class_thresholds,
        enforce_rules=enforce_rules,
        physics_bounds=bounds,
        zone_trace=trace if use_id_recovery else None,
    )
    return {
        "clip_id": clip.clip_id,
        "session_id": clip.session_id,
        "duration_s": round(clip10.duration_s, 3),
        "num_proposals": len(proposals),
        "events": events,
    }
