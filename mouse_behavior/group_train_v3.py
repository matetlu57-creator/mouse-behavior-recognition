"""Group v3 training pipeline: SSL pretraining, OvR focal + ID-dropout consistency, 4-fold CV & fusion."""
from __future__ import annotations

from collections import Counter
import copy
import math
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .group_data import DATASET_BEHAVIOR_NAMES, synth_physics_sample
from .group_features_v3 import extract_saturated_subgroup_tensors
from .group_train import ModelEMA, assign_session_fold
from .group_video import collate_feature_dicts


_CONT_NODE_COLS = list(range(23))
_CONT_EDGE_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 10, 12, 13, 14]
_CONT_HYPER_COLS = [i for i in range(34) if i != 1]

_SYNTH_ON_THE_FLY_PROB: dict[int, float] = {
    1: 0.55,  # Social clustering
    2: 0.25,  # Huddling
    3: 0.65,  # Group locomotion
    4: 0.35,  # Dispersal
}


def _append_one_distractor_v3(sample: dict[str, Any], pick: int) -> dict[str, Any] | None:
    dist_payload = sample.get("distractors")
    if dist_payload is None:
        return None
    c = sample["center_xy"]
    if c.shape[0] > 6 or dist_payload["center_xy"].shape[0] <= pick:
        return None
    if dist_payload["center_xy"].shape[1] != c.shape[1]:
        return None
    return {
        **sample,
        "center_xy": np.concatenate([c, dist_payload["center_xy"][pick:pick + 1]], axis=0),
        "velocity_xy": np.concatenate([sample["velocity_xy"], dist_payload["velocity_xy"][pick:pick + 1]], axis=0),
        "heading_xy": np.concatenate([sample["heading_xy"], dist_payload["heading_xy"][pick:pick + 1]], axis=0),
        "torso_ratio": np.concatenate([sample["torso_ratio"], dist_payload["torso_ratio"][pick:pick + 1]], axis=0),
        "mean_conf": np.concatenate([sample["mean_conf"], dist_payload["mean_conf"][pick:pick + 1]], axis=0),
        "valid_mask": np.concatenate([sample["valid_mask"], dist_payload["valid_mask"][pick:pick + 1]], axis=0),
        "kps_xy": np.concatenate([sample["kps_xy"], dist_payload["kps_xy"][pick:pick + 1]], axis=0),
        "kps_mask": np.concatenate([sample["kps_mask"], dist_payload["kps_mask"][pick:pick + 1]], axis=0),
        "gt_member_mask": np.concatenate([sample["gt_member_mask"], np.array([0.0], dtype=np.float32)], axis=0),
    }


def _fast_augment_v3_tensors(feats: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """<0.1 ms SE(2)-safe v3 tensor augmentation: burst occlusion, jitter on continuous cols & permutation."""
    nf = feats["node_feats"].copy()
    ef = feats["edge_feats"].copy()
    hf = feats["hyper_feats"].copy()
    nm = feats["node_mask"].copy()
    tm = feats["time_mask"].copy()
    mm = feats["mouse_mask"].copy()
    gt_m = feats["gt_member_mask"].copy()
    k_cnt, t_len = nf.shape[:2]

    # Random burst occlusion of 1 mouse (simulating Huddling / Dispersal tracker dropout)
    if k_cnt >= 4 and t_len >= 20 and rng.random() < 0.35:
        drop_idx = int(rng.integers(0, k_cnt))
        drop_len = int(rng.integers(max(2, t_len // 10), max(3, t_len // 4)))
        drop_st = int(rng.integers(0, max(1, t_len - drop_len)))
        nm[drop_idx, drop_st:drop_st + drop_len] = False
        nf[drop_idx, drop_st:drop_st + drop_len] = 0.0
        ef[drop_idx, :, drop_st:drop_st + drop_len] = 0.0
        ef[:, drop_idx, drop_st:drop_st + drop_len] = 0.0
        mm[drop_idx] = bool(nm[drop_idx].any())

    # Mild Gaussian jitter on continuous saturated columns only (never corrupt binary flags)
    nf[..., _CONT_NODE_COLS] += (
        rng.normal(0.0, 0.015, size=nf[..., _CONT_NODE_COLS].shape).astype(np.float32) * nm[..., None]
    )
    pair_m = nm[:, None, :] & nm[None, :, :]
    ef[..., _CONT_EDGE_COLS] += (
        rng.normal(0.0, 0.012, size=ef[..., _CONT_EDGE_COLS].shape).astype(np.float32) * pair_m[..., None]
    )
    hf[..., _CONT_HYPER_COLS] += (
        rng.normal(0.0, 0.012, size=hf[..., _CONT_HYPER_COLS].shape).astype(np.float32) * tm[:, None]
    )

    perm = rng.permutation(k_cnt)
    return {
        "node_feats": nf[perm],
        "edge_feats": ef[perm][:, perm],
        "hyper_feats": hf,
        "node_mask": nm[perm],
        "time_mask": tm,
        "mouse_mask": mm[perm],
        "gt_member_mask": gt_m[perm],
        "duration_s": feats["duration_s"],
    }


class SubgroupDatasetV3(Dataset):
    """Dataset wrapper for Group v3 with saturated tensors and physics synthesis augmentation."""

    def __init__(
        self,
        samples: Sequence[dict[str, Any]],
        *,
        augment: bool = False,
        seed: int = 42,
        distractor_prob: float = 0.25,
    ) -> None:
        self.samples = list(samples)
        self.augment = augment
        self.distractor_prob = distractor_prob
        self.rng = np.random.default_rng(seed)
        self._cached: list[dict[str, np.ndarray]] = []
        self._dist_variants: list[list[dict[str, np.ndarray]]] = []
        for s in self.samples:
            clean = s.get("_precomputed_v3_clean")
            if clean is None:
                clean = extract_saturated_subgroup_tensors(s)
                s["_precomputed_v3_clean"] = clean
            self._cached.append(clean)
            if augment:
                d_vars = s.get("_precomputed_v3_dist")
                if d_vars is None:
                    d_vars = []
                    if s.get("is_positive", False) and s.get("distractors") is not None:
                        n_d = min(2, s["distractors"]["center_xy"].shape[0])
                        for pick in range(n_d):
                            aug_raw = _append_one_distractor_v3(s, pick)
                            if aug_raw is not None:
                                d_vars.append(extract_saturated_subgroup_tensors(aug_raw))
                    s["_precomputed_v3_dist"] = d_vars
                self._dist_variants.append(d_vars)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        s = self.samples[index]
        label_id = int(s["label_id"])
        if not self.augment:
            feats = self._cached[index]
        else:
            synth_p = _SYNTH_ON_THE_FLY_PROB.get(label_id, 0.0)
            if synth_p > 0.0 and self.rng.random() < synth_p:
                syn_raw = synth_physics_sample(s, DATASET_BEHAVIOR_NAMES[label_id], self.rng)
                base = extract_saturated_subgroup_tensors(syn_raw)
            else:
                d_vars = self._dist_variants[index]
                if d_vars and self.rng.random() < self.distractor_prob:
                    base = d_vars[int(self.rng.integers(0, len(d_vars)))]
                else:
                    base = self._cached[index]
            feats = _fast_augment_v3_tensors(base, self.rng)
        return {
            **feats,
            "label_id": label_id,
            "is_positive": bool(s.get("is_positive", label_id > 0)),
            "sample_weight": float(s.get("sample_weight", 1.0)),
        }


def collate_train_batch_v3(items: list[dict[str, Any]]) -> dict[str, Tensor]:
    batch = collate_feature_dicts(items)
    batch["labels"] = torch.tensor([x["label_id"] for x in items], dtype=torch.long)
    batch["is_positive"] = torch.tensor([x["is_positive"] for x in items], dtype=torch.bool)
    batch["sample_weights"] = torch.tensor([x["sample_weight"] for x in items], dtype=torch.float32)
    return batch


def compute_ovr_pos_weights(labels: Sequence[int], *, cap: float = 6.0) -> Tensor:
    """Compute moderate per-behavior OvR positive weights for classes 1..4."""
    arr = np.asarray(labels, dtype=np.int64)
    n = max(1, len(arr))
    weights = np.ones(4, dtype=np.float32)
    for idx, cls in enumerate((1, 2, 3, 4)):
        pos = int((arr == cls).sum())
        neg = max(1, n - pos)
        w = (neg / max(pos, 1)) ** 0.50
        weights[idx] = float(np.clip(w, 1.0, cap))
    return torch.tensor(weights, dtype=torch.float32)


def _asymmetric_focal_ovr_bce(
    logits: Tensor,       # [B, 4]
    targets: Tensor,      # [B, 4] smoothed in [0, 1]
    pos_mask: Tensor,     # [B, 4] hard bool
    pos_weight: Tensor,   # [4]
    gamma_pos: float = 1.0,
    gamma_neg: float = 2.0,
) -> Tensor:
    probs = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.where(pos_mask, probs, 1.0 - probs)
    gamma = torch.where(pos_mask, gamma_pos, gamma_neg)
    mod = (1.0 - pt).pow(gamma)
    pw = torch.where(pos_mask, pos_weight.unsqueeze(0), torch.ones_like(logits))
    return (bce * mod * pw).mean()


def compute_group_v3_loss(
    outputs: dict[str, Tensor],
    batch: dict[str, Tensor],
    pos_weight: Tensor,
    *,
    label_smoothing: float = 0.02,
    frame_weight: float = 0.60,
    member_weight: float = 0.35,
    tv_weight: float = 0.08,
) -> Tensor:
    """Multi-task OvR Focal BCE + MS-TCN frame supervision + TV smoothness + member BCE."""
    labels = batch["labels"]  # [B] in 0..4
    bsz = labels.shape[0]
    time_mask = batch["time_mask"]
    mouse_mask = batch["mouse_mask"]
    gt_member = batch["gt_member_mask"]
    sw = batch["sample_weights"].unsqueeze(-1)  # [B, 1]

    hard_ovr = torch.zeros((bsz, 4), device=labels.device, dtype=torch.bool)
    for cls in (1, 2, 3, 4):
        hard_ovr[:, cls - 1] = labels == cls
    smooth_ovr = hard_ovr.float() * (1.0 - label_smoothing) + 0.5 * label_smoothing

    clip_loss = _asymmetric_focal_ovr_bce(
        outputs["clip_ovr_logits"], smooth_ovr, hard_ovr, pos_weight
    )

    # Frame-level OvR supervision
    t_len = time_mask.shape[1]
    frame_logits = outputs["frame_ovr_logits"]
    frame_targets = smooth_ovr.unsqueeze(1).expand(bsz, t_len, 4)
    frame_hard = hard_ovr.unsqueeze(1).expand(bsz, t_len, 4)
    tm_exp = time_mask.unsqueeze(-1).float()
    denom = tm_exp.sum().clamp_min(1.0) * 4.0

    f_bce = F.binary_cross_entropy_with_logits(frame_logits, frame_targets, reduction="none")
    f_pw = torch.where(frame_hard, pos_weight.view(1, 1, 4), torch.ones_like(f_bce))
    frame_loss = (f_bce * f_pw * tm_exp * sw.unsqueeze(-1)).sum() / denom

    s1_bce = F.binary_cross_entropy_with_logits(outputs["stage1_frame_ovr_logits"], frame_targets, reduction="none")
    s1_loss = (s1_bce * f_pw * tm_exp * sw.unsqueeze(-1)).sum() / denom

    # Temporal TV smoothness on frame probabilities
    if t_len >= 2:
        p_f = torch.sigmoid(frame_logits)
        pair_tm = (time_mask[:, 1:] & time_mask[:, :-1]).unsqueeze(-1).float()
        tv_loss = (torch.abs(p_f[:, 1:] - p_f[:, :-1]) * pair_tm).sum() / (pair_tm.sum().clamp_min(1.0) * 4.0)
    else:
        tv_loss = logits_zero(frame_logits)

    # Member participation BCE on positives + corrupted-member negatives
    has_member_sup = (labels > 0) | (gt_member.sum(dim=1) > 0)
    if has_member_sup.any():
        mem_mask = mouse_mask & has_member_sup.unsqueeze(1)
        m_bce = F.binary_cross_entropy_with_logits(outputs["member_logits"], gt_member, reduction="none")
        mem_loss = (m_bce * mem_mask.float()).sum() / mem_mask.float().sum().clamp_min(1.0)
    else:
        mem_loss = logits_zero(outputs["member_logits"])

    return clip_loss + frame_weight * (frame_loss + 0.35 * s1_loss) + tv_weight * tv_loss + member_weight * mem_loss


def logits_zero(t: Tensor) -> Tensor:
    return t.sum() * 0.0


def id_dropout_consistency_loss(
    model: nn.Module,
    batch: dict[str, Tensor],
    full_clip_logits: Tensor,
    rng: np.random.Generator,
) -> Tensor:
    """Enforce consistent clip OvR probabilities when 1 mouse track is occluded in >=4-mouse positives."""
    valid_mice = batch["mouse_mask"].sum(dim=1)
    pos_idx = torch.nonzero((batch["labels"] > 0) & (valid_mice >= 4), as_tuple=False).squeeze(-1)
    if pos_idx.numel() == 0:
        return logits_zero(full_clip_logits)

    nf = batch["node_feats"][pos_idx].clone()
    ef = batch["edge_feats"][pos_idx].clone()
    hf = batch["hyper_feats"][pos_idx]
    nm = batch["node_mask"][pos_idx].clone()
    tm = batch["time_mask"][pos_idx]
    mm = batch["mouse_mask"][pos_idx].clone()
    dur = batch["duration_s"][pos_idx]

    sub_b, k_cnt, t_len = nm.shape
    for b_i in range(sub_b):
        real_t = max(4, int(tm[b_i].sum().item()))
        valid_k = torch.nonzero(mm[b_i], as_tuple=False).squeeze(-1)
        if valid_k.numel() < 4:
            continue
        pick = int(valid_k[int(rng.integers(0, int(valid_k.numel())))].item())
        drop_len = int(np.clip(round(float(rng.uniform(0.20, 0.45)) * real_t), 2, max(3, real_t // 2)))
        drop_st = int(rng.integers(0, max(1, real_t - drop_len)))
        nm[b_i, pick, drop_st:drop_st + drop_len] = False
        nf[b_i, pick, drop_st:drop_st + drop_len] = 0.0
        ef[b_i, pick, :, drop_st:drop_st + drop_len] = 0.0
        ef[b_i, :, pick, drop_st:drop_st + drop_len] = 0.0
        mm[b_i, pick] = bool(nm[b_i, pick].any().item())

    occ_out = model(nf, ef, hf, nm, tm, mm, dur)
    target_p = torch.sigmoid(full_clip_logits[pos_idx].detach()).clamp(1e-4, 1.0 - 1e-4)
    return F.binary_cross_entropy_with_logits(occ_out["clip_ovr_logits"], target_p)


class _SSLPoolDataset(Dataset):
    def __init__(self, samples: Sequence[dict[str, Any]]) -> None:
        self.cached = []
        for s in samples:
            c = s.get("_precomputed_v3_clean")
            if c is None:
                c = extract_saturated_subgroup_tensors(s)
                s["_precomputed_v3_clean"] = c
            self.cached.append({**c, "label_id": 0, "is_positive": False, "sample_weight": 1.0})

    def __len__(self) -> int:
        return len(self.cached)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.cached[idx]


def pretrain_ssl_v3(
    model: nn.Module,
    ssl_samples: Sequence[dict[str, Any]],
    *,
    device: str | torch.device = "cpu",
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict[str, float]:
    """Self-supervised temporal masked hyper-feature reconstruction strictly on Train SSL pool."""
    if not ssl_samples:
        return {"ssl_final_loss": 0.0}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ds = _SSLPoolDataset(ssl_samples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_train_batch_v3)

    dev = torch.device(device)
    model = model.to(dev)
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        ep_loss = 0.0
        steps = 0
        for batch in loader:
            nf = batch["node_feats"].to(dev)
            ef = batch["edge_feats"].to(dev)
            hf = batch["hyper_feats"].to(dev)
            nm = batch["node_mask"].to(dev)
            tm = batch["time_mask"].to(dev)
            mm = batch["mouse_mask"].to(dev)
            dur = batch["duration_s"].to(dev)

            bsz, t_len, _ = hf.shape
            mask_span = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
            for i in range(bsz):
                rt = max(4, int(tm[i].sum().item()))
                ml = max(2, int(round(0.25 * rt)))
                st = int(rng.integers(0, max(1, rt - ml)))
                mask_span[i, st:st + ml] = True
            mask_span &= tm
            hf_masked = torch.where(mask_span.unsqueeze(-1), torch.zeros_like(hf), hf)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(nf, ef, hf_masked, nm, tm, mm, dur)
                pred_hf = out["ssl_pred"]
                loss = F.smooth_l1_loss(pred_hf[mask_span], hf[mask_span]) if mask_span.any() else logits_zero(pred_hf)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.detach().item())
            steps += 1
        final_loss = ep_loss / max(steps, 1)
    return {"ssl_final_loss": round(final_loss, 5)}


@torch.no_grad()
def predict_v3_ovr_probs(
    model: nn.Module,
    samples: Sequence[dict[str, Any]],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (clip_ovr_probs [N, 4], labels [N], member_probs [N, K_max])."""
    dev = torch.device(device)
    ds = SubgroupDatasetV3(samples, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_train_batch_v3)
    model = model.to(dev).eval()

    probs_all, labels_all, mem_all = [], [], []
    max_k = max((s["center_xy"].shape[0] for s in samples), default=1)
    for batch in loader:
        out = model(
            batch["node_feats"].to(dev),
            batch["edge_feats"].to(dev),
            batch["hyper_feats"].to(dev),
            batch["node_mask"].to(dev),
            batch["time_mask"].to(dev),
            batch["mouse_mask"].to(dev),
            batch["duration_s"].to(dev),
        )
        probs_all.append(torch.sigmoid(out["clip_ovr_logits"]).cpu().numpy())
        labels_all.append(batch["labels"].numpy())
        mp = torch.sigmoid(out["member_logits"]).cpu().numpy()
        if mp.shape[1] < max_k:
            mp = np.pad(mp, ((0, 0), (0, max_k - mp.shape[1])))
        mem_all.append(mp)
    return (
        np.concatenate(probs_all, axis=0).astype(np.float32),
        np.concatenate(labels_all, axis=0).astype(np.int64),
        np.concatenate(mem_all, axis=0).astype(np.float32),
    )


def compute_v3_metrics(
    ovr_probs: np.ndarray,  # [N, 4] for behaviors 1..4
    y_true: np.ndarray,     # [N] in 0..4
    preds: np.ndarray,      # [N] in 0..4
) -> dict[str, Any]:
    """Compute v3 metrics keyed exclusively by exact dataset folder names."""
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, preds, labels=[0, 1, 2, 3, 4], zero_division=0
    )
    per_class: dict[str, dict[str, Any]] = {}
    ap_vals: list[float] = []
    f1_pos_vals: list[float] = []

    for cid, name in enumerate(DATASET_BEHAVIOR_NAMES):
        row: dict[str, Any] = {
            "precision": round(float(p_cls[cid]), 4),
            "recall": round(float(r_cls[cid]), 4),
            "f1": round(float(f1_cls[cid]), 4),
            "support": int(sup_cls[cid]),
        }
        yb = (y_true == cid).astype(np.int64)
        score_col = (1.0 - np.max(ovr_probs, axis=1)) if cid == 0 else ovr_probs[:, cid - 1]
        ap = float(average_precision_score(yb, score_col)) if yb.any() else 0.0
        row["pr_auc"] = round(ap, 4)
        if cid >= 1:
            ap_vals.append(ap)
            f1_pos_vals.append(float(f1_cls[cid]))
        per_class[name] = row

    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2, 3, 4]).tolist()
    return {
        "accuracy": round(float((preds == y_true).mean()), 4),
        "macro_f1_4pos": round(float(np.mean(f1_pos_vals)), 4),
        "macro_pr_auc_4pos": round(float(np.mean(ap_vals)), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "label_order": list(DATASET_BEHAVIOR_NAMES),
    }


def train_one_v3_model(
    model_name: str,
    build_fn: Any,
    train_samples: Sequence[dict[str, Any]],
    ssl_samples: Sequence[dict[str, Any]],
    *,
    val_samples: Sequence[dict[str, Any]] | None = None,
    device: str | torch.device = "cpu",
    epochs: int = 55,
    ssl_epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    seed: int = 42,
    dim: int = 64,
    dropout: float = 0.22,
    save_path: str | None = None,
) -> dict[str, Any]:
    """Train one v3 model (optional SSL pretrain -> supervised EMA with ID-dropout consistency)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    model = build_fn(model_name, dim=dim, dropout=dropout).to(dev)
    ssl_stats = pretrain_ssl_v3(
        model, ssl_samples, device=dev, epochs=ssl_epochs, batch_size=batch_size, lr=1e-3, seed=seed
    ) if (ssl_samples and ssl_epochs > 0) else {"ssl_final_loss": 0.0}

    ds_tr = SubgroupDatasetV3(train_samples, augment=True, seed=seed)
    loader_tr = DataLoader(
        ds_tr, batch_size=batch_size, shuffle=True, collate_fn=collate_train_batch_v3, drop_last=False
    )
    pos_w = compute_ovr_pos_weights([int(s["label_id"]) for s in train_samples]).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)
    ema = ModelEMA(model, decay=0.995)

    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        ep_loss = 0.0
        steps = 0
        for batch in loader_tr:
            nf = batch["node_feats"].to(dev)
            ef = batch["edge_feats"].to(dev)
            hf = batch["hyper_feats"].to(dev)
            nm = batch["node_mask"].to(dev)
            tm = batch["time_mask"].to(dev)
            mm = batch["mouse_mask"].to(dev)
            dur = batch["duration_s"].to(dev)
            gpu_batch = {
                "labels": batch["labels"].to(dev),
                "gt_member_mask": batch["gt_member_mask"].to(dev),
                "sample_weights": batch["sample_weights"].to(dev),
                "time_mask": tm,
                "mouse_mask": mm,
                "node_feats": nf,
                "edge_feats": ef,
                "hyper_feats": hf,
                "node_mask": nm,
                "duration_s": dur,
            }
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(nf, ef, hf, nm, tm, mm, dur)
                loss = compute_group_v3_loss(out, gpu_batch, pos_w)
                if rng.random() < 0.40:
                    cons = id_dropout_consistency_loss(model, gpu_batch, out["clip_ovr_logits"], rng)
                    loss = loss + 0.15 * cons
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            ep_loss += float(loss.detach().item())
            steps += 1
        scheduler.step()
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            history.append({"epoch": float(epoch + 1), "train_loss": round(ep_loss / max(steps, 1), 5)})

    eval_model = copy.deepcopy(ema.shadow).to(dev).eval()
    if save_path is not None:
        torch.save(
            {
                "model_name": model_name,
                "dim": dim,
                "dropout": dropout,
                "seed": seed,
                "state_dict": eval_model.state_dict(),
                "ssl_stats": ssl_stats,
                "behavior_names": list(DATASET_BEHAVIOR_NAMES),
            },
            save_path,
        )

    out_payload: dict[str, Any] = {
        "model": eval_model,
        "ssl_stats": ssl_stats,
        "history": history,
    }
    if val_samples:
        p_val, y_val, mem_val = predict_v3_ovr_probs(eval_model, val_samples, device=dev, batch_size=64)
        out_payload["val_ovr_probs"] = p_val
        out_payload["val_labels"] = y_val
        out_payload["val_member_probs"] = mem_val
    return out_payload
