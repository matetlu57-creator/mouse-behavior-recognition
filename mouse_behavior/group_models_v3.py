"""Group v3 per-behavior saturated deep + monotonic physics GBDT + fusion models."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import pickle
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .group_features_v3 import (
    EDGE_V3_DIM,
    HYPER_V3_DIM,
    MONOTONIC_CST_V3,
    NODE_V3_DIM,
    extract_physics_tabular_v3,
)
from .group_models import (
    _DualDilatedMSTCNStage,
    _EdgeBiasedGraphBlock,
    _MaskedPartialConv1dBlock,
    _masked_mean,
)
from .group_data import DATASET_BEHAVIOR_NAMES, synth_physics_sample


def _masked_max(values: Tensor, mask: Tensor, dim: int) -> Tensor:
    has_any = mask.any(dim=dim)
    filled = values.masked_fill(~mask.unsqueeze(-1), -1e4)
    out = filled.amax(dim=dim)
    return torch.where(has_any.unsqueeze(-1), out, torch.zeros_like(out))


class _ClipAndMemberHeadsV3(nn.Module):
    """Clip-level OvR logits (4 behaviors) with saturated biological duration bounds + member head."""

    def __init__(self, dim: int, num_behaviors: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.attn_score = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))
        self.dur_proj = nn.Linear(3, dim // 4)
        clip_in = dim * 5 + dim // 4
        self.clip_mlp = nn.Sequential(
            nn.LayerNorm(clip_in),
            nn.Linear(clip_in, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, num_behaviors),
        )
        self.member_mlp = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(
        self,
        h_seq: Tensor,
        node_seq: Tensor,
        time_mask: Tensor,
        node_mask: Tensor,
        mouse_mask: Tensor,
        duration_s: Tensor,
    ) -> tuple[Tensor, Tensor]:
        bsz, t_len, _ = h_seq.shape
        raw_a = self.attn_score(h_seq).squeeze(-1).float()
        raw_a = raw_a.masked_fill(~time_mask, -1e4)
        a_w = torch.softmax(raw_a, dim=-1) * time_mask
        a_w = (a_w / a_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(h_seq.dtype)
        h_attn = (h_seq * a_w.unsqueeze(-1)).sum(dim=1)
        h_mean = _masked_mean(h_seq, time_mask, dim=1)
        h_max = _masked_max(h_seq, time_mask, dim=1)

        lengths = time_mask.sum(dim=1).clamp_min(1)
        q_lens = (lengths // 4).clamp_min(1)
        t_idx = torch.arange(t_len, device=h_seq.device).unsqueeze(0)
        start_mask = time_mask & (t_idx < q_lens.unsqueeze(1))
        end_mask = time_mask & (t_idx >= (lengths - q_lens).unsqueeze(1))
        h_start = _masked_mean(h_seq, start_mask, dim=1)
        h_end = _masked_mean(h_seq, end_mask, dim=1)
        h_delta = h_end - h_start

        d = duration_s.clamp_min(0.0)
        sat_3 = torch.sigmoid((d - 3.0) / 0.35)
        sat_5 = torch.sigmoid((d - 5.0) / 0.45)
        clip_8 = torch.clamp(d, max=8.0) / 8.0
        dur_feats = torch.stack([sat_3, sat_5, clip_8], dim=-1)
        dur_emb = F.gelu(self.dur_proj(dur_feats))

        clip_feat = torch.cat([h_attn, h_max, h_start, h_end, h_delta, dur_emb], dim=-1)
        clip_ovr_logits = self.clip_mlp(clip_feat)

        node_pool = _masked_mean(node_seq, node_mask, dim=2)
        grp_exp = h_mean.unsqueeze(1).expand_as(node_pool)
        mem_feat = torch.cat([node_pool, grp_exp, node_pool * grp_exp], dim=-1)
        member_logits = self.member_mlp(mem_feat).squeeze(-1) * mouse_mask
        return clip_ovr_logits, member_logits


class SaturatedSTHyperGraphV3(nn.Module):
    """v3 Primary Spatio-Temporal Graph Transformer with OvR behavior heads & SSL reconstruction head."""

    def __init__(
        self,
        node_dim: int = NODE_V3_DIM,
        edge_dim: int = EDGE_V3_DIM,
        hyper_dim: int = HYPER_V3_DIM,
        dim: int = 64,
        num_heads: int = 4,
        num_graph_layers: int = 2,
        num_behaviors: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hyper_dim = hyper_dim
        self.dim = dim
        self.num_behaviors = num_behaviors

        self.node_in = nn.Sequential(nn.Linear(node_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.node_temporal = nn.ModuleList([
            _MaskedPartialConv1dBlock(dim, d, dropout) for d in (1, 2, 4)
        ])
        self.graph_layers = nn.ModuleList([
            _EdgeBiasedGraphBlock(dim, edge_dim, num_heads, dropout)
            for _ in range(num_graph_layers)
        ])
        self.pool_attn = nn.Linear(dim, 1)
        self.hyper_in = nn.Sequential(nn.Linear(hyper_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(dim * 3, dim), nn.LayerNorm(dim), nn.GELU())
        self.stage1 = _DualDilatedMSTCNStage(dim, dim, num_behaviors, (1, 2, 4, 8, 16), dropout)
        self.stage2 = _DualDilatedMSTCNStage(dim + num_behaviors, dim, num_behaviors, (1, 2, 4, 8), dropout)
        self.heads = _ClipAndMemberHeadsV3(dim, num_behaviors=num_behaviors, dropout=dropout)
        self.ssl_head = nn.Linear(dim, hyper_dim)

    def forward(
        self,
        node_feats: Tensor,
        edge_feats: Tensor,
        hyper_feats: Tensor,
        node_mask: Tensor,
        time_mask: Tensor,
        mouse_mask: Tensor,
        duration_s: Tensor,
    ) -> dict[str, Tensor]:
        bsz, k_cnt, t_len, _ = node_feats.shape
        x = self.node_in(node_feats) * node_mask.unsqueeze(-1)
        x_flat = x.reshape(bsz * k_cnt, t_len, self.dim)
        m_flat = node_mask.reshape(bsz * k_cnt, t_len)
        for blk in self.node_temporal:
            x_flat = blk(x_flat, m_flat)
        x = x_flat.reshape(bsz, k_cnt, t_len, self.dim)

        for gl in self.graph_layers:
            x = gl(x, edge_feats, node_mask)

        raw_w = self.pool_attn(x).squeeze(-1).float()
        raw_w = raw_w.masked_fill(~node_mask, -1e4)
        w = torch.softmax(raw_w, dim=1) * node_mask
        w = (w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)).to(x.dtype)
        g_attn = (x * w.unsqueeze(-1)).sum(dim=1)
        g_mean = _masked_mean(x, node_mask, dim=1)
        h_emb = self.hyper_in(hyper_feats) * time_mask.unsqueeze(-1)

        z = self.fuse(torch.cat([g_attn, g_mean, h_emb], dim=-1)) * time_mask.unsqueeze(-1)
        s1_logits, s1_h = self.stage1(z, time_mask)
        s2_in = torch.cat([s1_h, torch.sigmoid(s1_logits)], dim=-1) * time_mask.unsqueeze(-1)
        frame_ovr_logits, s2_h = self.stage2(s2_in, time_mask)

        clip_ovr_logits, member_logits = self.heads(
            s2_h, x, time_mask, node_mask, mouse_mask, duration_s
        )
        ssl_pred = self.ssl_head(s2_h) * time_mask.unsqueeze(-1)
        return {
            "clip_ovr_logits": clip_ovr_logits,
            "frame_ovr_logits": frame_ovr_logits,
            "stage1_frame_ovr_logits": s1_logits,
            "member_logits": member_logits,
            "ssl_pred": ssl_pred,
        }


class SaturatedMSTCNHyperPoolV3(nn.Module):
    """v3 MS-TCN++ Hypergraph Pool backbone with OvR behavior heads & SSL reconstruction head."""

    def __init__(
        self,
        node_dim: int = NODE_V3_DIM,
        edge_dim: int = EDGE_V3_DIM,
        hyper_dim: int = HYPER_V3_DIM,
        dim: int = 64,
        num_behaviors: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hyper_dim = hyper_dim
        self.dim = dim
        self.num_behaviors = num_behaviors

        self.node_mlp = nn.Sequential(nn.Linear(node_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.edge_mlp = nn.Sequential(nn.Linear(edge_dim, dim // 2), nn.LayerNorm(dim // 2), nn.GELU())
        self.hyper_mlp = nn.Sequential(nn.Linear(hyper_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.in_proj = nn.Sequential(nn.Linear(dim * 3 + dim // 2, dim), nn.LayerNorm(dim), nn.GELU())
        self.stage1 = _DualDilatedMSTCNStage(dim, dim, num_behaviors, (1, 2, 4, 8, 16), dropout)
        self.stage2 = _DualDilatedMSTCNStage(dim + num_behaviors, dim, num_behaviors, (1, 2, 4, 8, 16), dropout)
        self.heads = _ClipAndMemberHeadsV3(dim, num_behaviors=num_behaviors, dropout=dropout)
        self.ssl_head = nn.Linear(dim, hyper_dim)

    def forward(
        self,
        node_feats: Tensor,
        edge_feats: Tensor,
        hyper_feats: Tensor,
        node_mask: Tensor,
        time_mask: Tensor,
        mouse_mask: Tensor,
        duration_s: Tensor,
    ) -> dict[str, Tensor]:
        n_emb = self.node_mlp(node_feats) * node_mask.unsqueeze(-1)
        n_mean = _masked_mean(n_emb, node_mask, dim=1)
        n_max = _masked_max(n_emb, node_mask, dim=1)

        pair_mask = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1)).flatten(1, 2)
        e_emb = self.edge_mlp(edge_feats).flatten(1, 2)
        e_mean = _masked_mean(e_emb, pair_mask, dim=1)
        h_emb = self.hyper_mlp(hyper_feats) * time_mask.unsqueeze(-1)

        z = self.in_proj(torch.cat([n_mean, n_max, e_mean, h_emb], dim=-1)) * time_mask.unsqueeze(-1)
        s1_logits, s1_h = self.stage1(z, time_mask)
        s2_in = torch.cat([s1_h, torch.sigmoid(s1_logits)], dim=-1) * time_mask.unsqueeze(-1)
        frame_ovr_logits, s2_h = self.stage2(s2_in, time_mask)

        clip_ovr_logits, member_logits = self.heads(
            s2_h, n_emb, time_mask, node_mask, mouse_mask, duration_s
        )
        ssl_pred = self.ssl_head(s2_h) * time_mask.unsqueeze(-1)
        return {
            "clip_ovr_logits": clip_ovr_logits,
            "frame_ovr_logits": frame_ovr_logits,
            "stage1_frame_ovr_logits": s1_logits,
            "member_logits": member_logits,
            "ssl_pred": ssl_pred,
        }


def build_group_v3_model(name: str, **kwargs: Any) -> nn.Module:
    key = str(name).strip().lower()
    if key in ("st_hypergraph_v3", "saturated_st_hypergraph_v3"):
        return SaturatedSTHyperGraphV3(**kwargs)
    if key in ("mstcn_hyperpool_v3", "saturated_mstcn_hyperpool_v3"):
        return SaturatedMSTCNHyperPoolV3(**kwargs)
    raise ValueError(f"Unknown Group v3 model: {name}")


class GroupV3ONNXWrapper(nn.Module):
    """ONNX-traceable wrapper returning (clip_ovr_probs, frame_ovr_probs, member_probs)."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(
        self,
        node_feats: Tensor,
        edge_feats: Tensor,
        hyper_feats: Tensor,
        node_mask: Tensor,
        time_mask: Tensor,
        mouse_mask: Tensor,
        duration_s: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        out = self.backbone(
            node_feats,
            edge_feats,
            hyper_feats,
            node_mask,
            time_mask,
            mouse_mask,
            duration_s,
        )
        return (
            torch.sigmoid(out["clip_ovr_logits"]),
            torch.sigmoid(out["frame_ovr_logits"]),
            torch.sigmoid(out["member_logits"]),
        )


DEFAULT_SYNTH_MULTIPLIERS: dict[int, int] = {
    1: 8,   # Social clustering
    2: 2,   # Huddling
    3: 10,  # Group locomotion
    4: 5,   # Dispersal
}


class MonotonicPhysicsGBDTEnsemble:
    """Four OvR HistGradientBoosting experts with per-behavior physical monotonic constraints."""

    def __init__(
        self,
        *,
        max_iter: int = 200,
        learning_rate: float = 0.04,
        max_leaf_nodes: int = 12,
        min_samples_leaf: int = 4,
        l2_regularization: float = 2.5,
        seed: int = 42,
    ) -> None:
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.seed = seed
        self.classifiers: dict[int, HistGradientBoostingClassifier] = {}

    def fit_from_samples(
        self,
        samples: Sequence[dict[str, Any]],
        *,
        synth_multipliers: dict[int, int] | None = None,
        seed: int | None = None,
        n_seeds: int = 1,
    ) -> "MonotonicPhysicsGBDTEnsemble":
        mult = dict(DEFAULT_SYNTH_MULTIPLIERS if synth_multipliers is None else synth_multipliers)
        rng = np.random.default_rng(self.seed if seed is None else seed)

        x_list = [extract_physics_tabular_v3(s) for s in samples]
        y_list = [int(s["label_id"]) for s in samples]

        for s in samples:
            cid = int(s["label_id"])
            rep = int(mult.get(cid, 0))
            if rep > 0:
                cname = DATASET_BEHAVIOR_NAMES[cid]
                for _ in range(rep):
                    syn = synth_physics_sample(s, cname, rng)
                    x_list.append(extract_physics_tabular_v3(syn))
                    y_list.append(cid)

        x_tr = np.stack(x_list, axis=0)
        y_tr = np.asarray(y_list, dtype=np.int64)

        self.classifiers = {}
        self._bag_classifiers: dict[int, list[HistGradientBoostingClassifier]] = {}
        for cls in (1, 2, 3, 4):
            yb = (y_tr == cls).astype(np.int64)
            pos_w = min(4.0, max(1.0, (len(yb) - int(yb.sum())) / max(int(yb.sum()), 1) * 0.35))
            sw = np.where(yb == 1, pos_w, 1.0)
            bag: list[HistGradientBoostingClassifier] = []
            for s_idx in range(max(1, n_seeds)):
                clf = HistGradientBoostingClassifier(
                    max_iter=self.max_iter,
                    learning_rate=self.learning_rate,
                    max_leaf_nodes=self.max_leaf_nodes,
                    min_samples_leaf=self.min_samples_leaf,
                    l2_regularization=self.l2_regularization,
                    monotonic_cst=MONOTONIC_CST_V3[cls],
                    random_state=(self.seed if seed is None else seed) + cls * 31 + s_idx,
                )
                clf.fit(x_tr, yb, sample_weight=sw)
                bag.append(clf)
            self._bag_classifiers[cls] = bag
            self.classifiers[cls] = bag[0]
        return self

    def predict_ovr_probs(self, x_tab: np.ndarray) -> np.ndarray:
        """Predict independent OvR probabilities [N, 4] for behaviors 1..4."""
        out = np.zeros((x_tab.shape[0], 4), dtype=np.float32)
        bags = getattr(self, "_bag_classifiers", None)
        for idx, cls in enumerate((1, 2, 3, 4)):
            if bags and cls in bags:
                probs = np.mean([c.predict_proba(x_tab)[:, 1] for c in bags[cls]], axis=0)
            else:
                probs = self.classifiers[cls].predict_proba(x_tab)[:, 1]
            out[:, idx] = probs.astype(np.float32)
        return out


class PerBehaviorFusionModel:
    """Combines (STHyperGraphV3, MSTCNHyperPoolV3, MonotonicPhysicsGBDT) per behavior."""

    def __init__(self, fusion_config: dict[str, Any] | None = None) -> None:
        cfg = fusion_config or {}
        per_cls = cfg.get("per_class", {})
        self.weights = np.zeros((4, 3), dtype=np.float32)  # [cls_idx, (hg, mstcn, gbdt)]
        self.temperatures = np.ones(4, dtype=np.float32)
        self.thresholds = np.full(4, 0.50, dtype=np.float32)
        for i, name in enumerate(DATASET_BEHAVIOR_NAMES[1:]):
            entry = per_cls.get(name, {})
            w = entry.get("weights", [0.34, 0.33, 0.33])
            w_arr = np.asarray(w, dtype=np.float32)
            w_arr = w_arr / max(float(w_arr.sum()), 1e-6)
            self.weights[i] = w_arr
            self.temperatures[i] = max(0.2, float(entry.get("temperature", 1.0)))
            self.thresholds[i] = float(entry.get("threshold", 0.50))

    @staticmethod
    def _apply_binary_temp(probs: np.ndarray, temp: np.ndarray | float) -> np.ndarray:
        p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
        logits = np.log(p / (1.0 - p)) / temp
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)

    def fuse_ovr_probs(
        self,
        p_hg: np.ndarray,     # [N, 4]
        p_mstcn: np.ndarray,  # [N, 4]
        p_gbdt: np.ndarray,   # [N, 4]
    ) -> np.ndarray:
        n = p_hg.shape[0]
        fused = np.zeros((n, 4), dtype=np.float32)
        for i in range(4):
            w_hg, w_ms, w_gb = self.weights[i]
            raw = w_hg * p_hg[:, i] + w_ms * p_mstcn[:, i] + w_gb * p_gbdt[:, i]
            fused[:, i] = self._apply_binary_temp(raw, float(self.temperatures[i]))
        return fused

    def decode_5class(self, ovr_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decode [N, 4] OvR probabilities into (preds [N] in 0..4, 5-class pseudo-probs [N, 5])."""
        thr = self.thresholds[None, :]
        eligible = ovr_probs >= thr
        eligible_scores = np.where(eligible, ovr_probs, -1.0)
        best_idx = np.argmax(eligible_scores, axis=1)
        preds = np.where(eligible.any(axis=1), best_idx + 1, 0)
        p_none = np.clip(1.0 - np.max(ovr_probs, axis=1), 0.0, 1.0)[:, None]
        probs_5 = np.concatenate([p_none, ovr_probs], axis=1)
        return preds.astype(np.int64), probs_5.astype(np.float32)

    @classmethod
    def fit_from_oof(
        cls,
        y_oof: np.ndarray,       # [N] in 0..4
        p_hg_oof: np.ndarray,    # [N, 4]
        p_mstcn_oof: np.ndarray, # [N, 4]
        p_gbdt_oof: np.ndarray,  # [N, 4]
    ) -> tuple["PerBehaviorFusionModel", dict[str, Any]]:
        """Fit optimal convex weights, binary temperature, and OvR threshold per behavior on Train OOF."""
        from sklearn.metrics import average_precision_score, precision_recall_fscore_support

        weight_grid: list[tuple[float, float, float]] = []
        for w0 in np.linspace(0.0, 1.0, 11):
            for w1 in np.linspace(0.0, 1.0 - w0 + 1e-9, 11):
                w2 = 1.0 - w0 - w1
                if -1e-6 <= w2 <= 1.0 + 1e-6:
                    weight_grid.append((round(float(w0), 2), round(float(w1), 2), round(max(0.0, float(w2)), 2)))

        per_class_cfg: dict[str, Any] = {}
        for i, name in enumerate(DATASET_BEHAVIOR_NAMES[1:]):
            cid = i + 1
            yb = (y_oof == cid).astype(np.int64)
            is_small_support = int(yb.sum()) < 20
            w_f1, w_f05 = (0.35, 0.65) if is_small_support else (0.60, 0.40)
            r_floor_w = 0.35 if is_small_support else 0.45
            r_floor_t = 0.35 if is_small_support else 0.50
            thr_grid_w = np.linspace(0.55, 0.85, 16) if is_small_support else np.linspace(0.30, 0.78, 17)
            thr_grid_t = np.linspace(0.55, 0.85, 31) if is_small_support else np.linspace(0.30, 0.82, 27)

            best_w = (0.34, 0.33, 0.33)
            best_w_score = -1.0
            for w0, w1, w2 in weight_grid:
                blend = w0 * p_hg_oof[:, i] + w1 * p_mstcn_oof[:, i] + w2 * p_gbdt_oof[:, i]
                ap = float(average_precision_score(yb, blend)) if yb.any() else 0.0
                best_tf = 0.0
                for thr in thr_grid_w:
                    pr = (blend >= thr).astype(np.int64)
                    p_v, r_v, f1_v, _ = precision_recall_fscore_support(yb, pr, average="binary", zero_division=0)
                    f05_v = (1.25 * p_v * r_v) / max(0.25 * p_v + r_v, 1e-8)
                    val_sc = w_f1 * float(f1_v) + w_f05 * float(f05_v)
                    if r_v >= r_floor_w and val_sc >= best_tf - 1e-4:
                        best_tf = val_sc
                total_sc = 0.50 * ap + 0.50 * best_tf
                if total_sc > best_w_score:
                    best_w_score = total_sc
                    best_w = (w0, w1, w2)

            raw_blend = best_w[0] * p_hg_oof[:, i] + best_w[1] * p_mstcn_oof[:, i] + best_w[2] * p_gbdt_oof[:, i]
            # Fit temperature via binary NLL minimization on OOF
            logits = np.log(np.clip(raw_blend, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(raw_blend, 1e-6, 1.0 - 1e-6)))
            best_t = 1.0
            best_nll = float("inf")
            for cand_t in np.linspace(0.5, 2.5, 41):
                p_t = 1.0 / (1.0 + np.exp(-np.clip(logits / cand_t, -30.0, 30.0)))
                nll = float(-np.mean(yb * np.log(np.clip(p_t, 1e-6, 1.0)) + (1 - yb) * np.log(np.clip(1.0 - p_t, 1e-6, 1.0))))
                if nll < best_nll:
                    best_nll = nll
                    best_t = float(cand_t)

            cal_prob = cls._apply_binary_temp(raw_blend, best_t)
            best_thr = float(thr_grid_t[0])
            best_sc = -1.0
            fallback_thr = float(thr_grid_t[0])
            fallback_sc = -1.0
            for thr in thr_grid_t:
                pr = (cal_prob >= thr).astype(np.int64)
                p_v, r_v, f1_v, _ = precision_recall_fscore_support(yb, pr, average="binary", zero_division=0)
                f05_v = (1.25 * p_v * r_v) / max(0.25 * p_v + r_v, 1e-8)
                sc = w_f1 * float(f1_v) + w_f05 * float(f05_v)
                if sc >= fallback_sc - 1e-4:
                    fallback_sc = max(fallback_sc, sc)
                    fallback_thr = float(thr)
                if r_v >= r_floor_t and sc >= best_sc - 1e-4:
                    best_sc = max(best_sc, sc)
                    best_thr = float(thr)
            chosen_thr = best_thr if best_sc >= 0.0 else fallback_thr
            per_class_cfg[name] = {
                "weights": list(best_w),
                "temperature": round(best_t, 3),
                "threshold": round(chosen_thr, 3),
                "oof_ap": round(float(average_precision_score(yb, cal_prob)) if yb.any() else 0.0, 4),
            }

        cfg = {"per_class": per_class_cfg}
        return cls(copy.deepcopy(cfg)), cfg


def load_or_refit_gbdt_v3(
    gbdt_path: str | Path,
    train_samples_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> MonotonicPhysicsGBDTEnsemble:
    """Load pickled MonotonicPhysicsGBDTEnsemble, falling back to deterministic refit on sklearn version mismatch."""
    import warnings

    gpath = Path(gbdt_path)
    cfg: dict[str, Any] = {}
    if config_path is not None and Path(config_path).is_file():
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))

    if gpath.is_file():
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with gpath.open("rb") as handle:
                    loaded = pickle.load(handle)
                has_ver_warn = any("InconsistentVersionWarning" in type(w.message).__name__ for w in caught)
                if not has_ver_warn:
                    return loaded
        except Exception:
            pass

    tpath = Path(train_samples_path) if train_samples_path is not None else gpath.parent / "cache" / "train_samples.pkl"
    if not tpath.is_file():
        if gpath.is_file():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with gpath.open("rb") as handle:
                    return pickle.load(handle)
        raise FileNotFoundError(f"Neither usable {gpath} nor fallback {tpath} found.")

    with tpath.open("rb") as handle:
        train_samples = pickle.load(handle)
    mult_raw = cfg.get("synth_multipliers") or DEFAULT_SYNTH_MULTIPLIERS
    synth_mult = {int(k): int(v) for k, v in mult_raw.items()}
    gbdt = MonotonicPhysicsGBDTEnsemble(
        max_iter=int(cfg.get("max_iter", 200)),
        learning_rate=float(cfg.get("learning_rate", 0.04)),
        max_leaf_nodes=int(cfg.get("max_leaf_nodes", 12)),
        min_samples_leaf=int(cfg.get("min_samples_leaf", 4)),
        l2_regularization=float(cfg.get("l2_regularization", 2.5)),
        seed=int(cfg.get("seed", 42)),
    )
    gbdt.fit_from_samples(
        train_samples,
        synth_multipliers=synth_mult,
        seed=int(cfg.get("seed", 42)),
        n_seeds=int(cfg.get("n_seeds", 5)),
    )
    return gbdt
