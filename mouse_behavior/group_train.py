"""Training, 4-fold session-grouped CV, threshold tuning, and cross-domain evaluation."""
from __future__ import annotations

from collections import Counter
import copy
import math
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_fscore_support
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .group_data import GROUP_LABEL_NAMES
from .group_features import augment_subgroup_raw, extract_subgroup_tensors
from .group_models import build_group_v2_model
from .group_video import collate_feature_dicts


# Balanced 4-fold session partition on F:\人工数据集 where EVERY fold contains all 4 positive classes
MANUAL_4FOLD_SESSIONS: list[set[str]] = [
    {"WIN_20260822_19_11_27_Pro", "WIN_20260822_14_13_59_Pro", "WIN_20260920_09_26_52_Pro"},
    {"large_arena_2", "WIN_20260822_18_03_51_Pro"},
    {"WIN_20260919_18_26_07_Pro", "WIN_20260821_14_24_14_Pro", "WIN_20260920_10_31_19_Pro"},
    {"WIN_20260919_19_28_18_Pro", "WIN_20260822_18_53_17_Pro", "WIN_20260918_10_05_46_Pro"},
]


def assign_session_fold(session_id: str) -> int:
    for fold_idx, sess_set in enumerate(MANUAL_4FOLD_SESSIONS):
        if session_id in sess_set:
            return fold_idx
    return abs(hash(session_id)) % len(MANUAL_4FOLD_SESSIONS)


_NODE_SCALE_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 18]
_EDGE_SCALE_COLS = [0, 2, 3, 7]
_HYPER_SCALE_COLS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 19, 20, 22, 25]


def _append_one_distractor(sample: dict[str, Any], pick: int) -> dict[str, Any] | None:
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


def _fast_augment_feats(feats: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """<0.1 ms invariant tensor augmentation: permutation, burst occlusion, scale & mild noise."""
    nf = feats["node_feats"].copy()
    ef = feats["edge_feats"].copy()
    hf = feats["hyper_feats"].copy()
    nm = feats["node_mask"].copy()
    tm = feats["time_mask"].copy()
    mm = feats["mouse_mask"].copy()
    gt_m = feats["gt_member_mask"].copy()
    k_cnt, t_len = nf.shape[:2]

    # 1. Isotropic scale jitter (+/- 10%)
    s = float(rng.uniform(0.90, 1.10))
    nf[..., _NODE_SCALE_COLS] *= s
    ef[..., _EDGE_SCALE_COLS] *= s
    hf[..., _HYPER_SCALE_COLS] *= s

    # 2. Random burst occlusion of 1 mouse (simulating Huddling tracker dropout)
    if k_cnt >= 4 and t_len >= 20 and rng.random() < 0.35:
        drop_idx = int(rng.integers(0, k_cnt))
        drop_len = int(rng.integers(max(2, t_len // 10), max(3, t_len // 4)))
        drop_st = int(rng.integers(0, max(1, t_len - drop_len)))
        nm[drop_idx, drop_st:drop_st + drop_len] = False
        nf[drop_idx, drop_st:drop_st + drop_len] = 0.0
        ef[drop_idx, :, drop_st:drop_st + drop_len] = 0.0
        ef[:, drop_idx, drop_st:drop_st + drop_len] = 0.0
        mm[drop_idx] = bool(nm[drop_idx].any())

    # 3. Mild Gaussian jitter masked by validity
    nf += rng.normal(0.0, 0.025, size=nf.shape).astype(np.float32) * nm[..., None]
    pair_m = nm[:, None, :] & nm[None, :, :]
    ef += rng.normal(0.0, 0.02, size=ef.shape).astype(np.float32) * pair_m[..., None]
    hf += rng.normal(0.0, 0.02, size=hf.shape).astype(np.float32) * tm[:, None]

    # 4. Random mouse slot permutation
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


class SubgroupDataset(Dataset):
    """Dataset wrapper with precomputed base tensors + ultra-fast in-tensor augmentation."""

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
            clean = s.get("_precomputed_clean")
            if clean is None:
                clean = extract_subgroup_tensors(s)
                s["_precomputed_clean"] = clean
            self._cached.append(clean)
            if augment:
                d_vars = s.get("_precomputed_dist")
                if d_vars is None:
                    d_vars = []
                    if s.get("is_positive", False) and s.get("distractors") is not None:
                        n_d = min(2, s["distractors"]["center_xy"].shape[0])
                        for pick in range(n_d):
                            aug_raw = _append_one_distractor(s, pick)
                            if aug_raw is not None:
                                d_vars.append(extract_subgroup_tensors(aug_raw))
                    s["_precomputed_dist"] = d_vars
                self._dist_variants.append(d_vars)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        s = self.samples[index]
        if not self.augment:
            feats = self._cached[index]
        else:
            d_vars = self._dist_variants[index]
            if d_vars and self.rng.random() < self.distractor_prob:
                base = d_vars[int(self.rng.integers(0, len(d_vars)))]
            else:
                base = self._cached[index]
            feats = _fast_augment_feats(base, self.rng)
        return {
            **feats,
            "label_id": int(s["label_id"]),
            "is_positive": bool(s["is_positive"]),
            "sample_weight": float(s.get("sample_weight", 1.0)),
        }


def collate_train_batch(items: list[dict[str, Any]]) -> dict[str, Tensor]:
    batch = collate_feature_dicts(items)
    batch["labels"] = torch.tensor([x["label_id"] for x in items], dtype=torch.long)
    batch["is_positive"] = torch.tensor([x["is_positive"] for x in items], dtype=torch.bool)
    batch["sample_weight"] = torch.tensor([x.get("sample_weight", 1.0) for x in items], dtype=torch.float32)
    return batch


def compute_class_weights(
    labels: Sequence[int],
    num_classes: int = 5,
    *,
    power: float = 0.55,
    max_weight: float = 5.0,
) -> Tensor:
    counts = Counter(labels)
    raw = [(1.0 / max(1, counts.get(c, 1))) ** power for c in range(num_classes)]
    w_t = torch.tensor(raw, dtype=torch.float32)
    w_t = w_t / w_t.min().clamp_min(1e-6)
    w_t = w_t.clamp(max=max_weight)
    return w_t / w_t.mean()


def focal_ce_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    class_weights: Tensor | None = None,
    gamma: float = 1.5,
    label_smoothing: float = 0.05,
    reduction: str = "mean",
) -> Tensor:
    num_classes = logits.shape[-1]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    with torch.no_grad():
        smooth = torch.full_like(log_probs, label_smoothing / max(1, num_classes - 1))
        smooth.scatter_(-1, targets.unsqueeze(-1), 1.0 - label_smoothing)

    p_t = probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).clamp(1e-6, 1.0)
    focal = (1.0 - p_t) ** gamma
    ce = -(smooth * log_probs).sum(dim=-1)
    loss = focal * ce
    if class_weights is not None:
        cw = class_weights.to(logits.device)[targets]
        loss = loss * cw
    if reduction == "none":
        return loss
    return loss.mean()


def compute_group_v2_loss(
    outputs: dict[str, Tensor],
    batch: dict[str, Tensor],
    class_weights: Tensor,
) -> Tensor:
    labels = batch["labels"]
    time_mask = batch["time_mask"]
    mouse_mask = batch["mouse_mask"]
    gt_member = batch["gt_member_mask"]
    is_pos = batch["is_positive"]

    sample_weight = batch.get("sample_weight")
    clip_raw = focal_ce_loss(outputs["clip_logits"], labels, class_weights=class_weights, reduction="none")
    if sample_weight is not None:
        clip_loss = (clip_raw * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)
    else:
        clip_loss = clip_raw.mean()

    # Frame-level dense supervision
    f_logits = outputs["frame_logits"]
    bsz, t_len, num_c = f_logits.shape
    f_targets = labels.unsqueeze(1).expand(bsz, t_len)
    f_raw = focal_ce_loss(
        f_logits.reshape(-1, num_c),
        f_targets.reshape(-1),
        class_weights=class_weights,
        gamma=1.0,
        label_smoothing=0.05,
        reduction="none",
    ).reshape(bsz, t_len)
    frame_loss = (f_raw * time_mask).sum() / time_mask.sum().clamp_min(1)

    if "stage1_frame_logits" in outputs:
        s1_raw = focal_ce_loss(
            outputs["stage1_frame_logits"].reshape(-1, num_c),
            f_targets.reshape(-1),
            class_weights=class_weights,
            gamma=1.0,
            label_smoothing=0.05,
            reduction="none",
        ).reshape(bsz, t_len)
        frame_loss = frame_loss + 0.4 * ((s1_raw * time_mask).sum() / time_mask.sum().clamp_min(1))

    # Temporal smoothness TV loss
    if t_len >= 2:
        f_probs = torch.softmax(f_logits, dim=-1)
        t_pair = time_mask[:, 1:] & time_mask[:, :-1]
        tv = (f_probs[:, 1:] - f_probs[:, :-1]).abs().mean(dim=-1)
        tv_loss = (tv * t_pair).sum() / t_pair.sum().clamp_min(1)
    else:
        tv_loss = clip_loss.new_zeros(())

    # Member participation loss on positive samples (distinguishes core group from injected bystanders)
    mem_logits = outputs["member_logits"]
    pos_mouse_mask = mouse_mask & is_pos.unsqueeze(1)
    if pos_mouse_mask.any():
        mem_bce = F.binary_cross_entropy_with_logits(mem_logits, gt_member, reduction="none")
        member_loss = (mem_bce * pos_mouse_mask).sum() / pos_mouse_mask.sum().clamp_min(1)
    else:
        member_loss = clip_loss.new_zeros(())

    return clip_loss + 0.35 * frame_loss + 0.05 * tv_loss + 0.25 * member_loss


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for s_p, m_p in zip(self.shadow.state_dict().values(), model.state_dict().values()):
            if s_p.dtype.is_floating_point:
                s_p.mul_(self.decay).add_(m_p.detach(), alpha=1.0 - self.decay)
            else:
                s_p.copy_(m_p)


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    samples: Sequence[dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    ds = SubgroupDataset(samples, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_train_batch)
    model.eval()
    logits_list: list[np.ndarray] = []
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items()}
        out = model(
            b["node_feats"], b["edge_feats"], b["hyper_feats"],
            b["node_mask"], b["time_mask"], b["mouse_mask"], b["duration_s"],
        )
        logits_list.append(out["clip_logits"].cpu().numpy())
    return np.concatenate(logits_list, axis=0)


def apply_logit_calibration(
    logits: np.ndarray,
    calibration: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply temperature scaling and prior log-odds calibration to raw logits."""
    z = logits.astype(np.float64)
    if calibration is not None:
        temp = max(1e-3, float(calibration.get("temperature", 1.0)))
        z = z / temp
        offset = calibration.get("prior_offset")
        if offset is not None:
            z = z + np.asarray(offset, dtype=np.float64)[None, :]
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return (e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-12)).astype(np.float32)


def fit_temperature_and_prior_calibration(
    oof_logits: np.ndarray,
    oof_labels: np.ndarray,
) -> dict[str, Any]:
    """Fit temperature scaling strictly on Train OOF logits (no negative prior offsets)."""
    logits_t = torch.from_numpy(oof_logits.astype(np.float32))
    labels_t = torch.from_numpy(oof_labels.astype(np.int64))
    n_classes = oof_logits.shape[-1]

    best_temp = 1.0
    best_nll = float("inf")
    for cand_t in np.linspace(0.5, 4.0, 71):
        nll = float(F.cross_entropy(logits_t / float(cand_t), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_temp = float(cand_t)

    prior_offset = [0.0] * n_classes
    return {
        "temperature": round(best_temp, 4),
        "prior_alpha": 0.0,
        "prior_offset": prior_offset,
        "oof_nll_raw": round(float(F.cross_entropy(logits_t, labels_t).item()), 4),
        "oof_nll_calibrated": round(best_nll, 4),
    }


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    samples: Sequence[dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
    calibration: dict[str, Any] | None = None,
) -> np.ndarray:
    logits = predict_logits(model, samples, device, batch_size=batch_size)
    return apply_logit_calibration(logits, calibration)


def decode_probs_with_thresholds(
    probs: np.ndarray,
    thresholds: Sequence[float] | None = None,
) -> np.ndarray:
    """Predict class 0..4 using per-positive-class thresholds and enforcing probs[c] >= probs[0]."""
    if thresholds is None:
        return np.argmax(probs, axis=-1)
    thr = np.asarray(thresholds, dtype=np.float32)  # [4] for classes 1..4
    pos_probs = probs[:, 1:]
    eligible = (pos_probs >= thr[None, :]) & (pos_probs >= probs[:, 0:1])
    ratios = np.where(eligible, pos_probs / np.maximum(thr[None, :], 1e-4), 0.0)
    best_pos = np.argmax(ratios, axis=-1)
    preds = np.where(eligible.any(axis=-1), best_pos + 1, 0)
    return preds


def tune_thresholds_on_oof(
    oof_probs: np.ndarray,
    oof_labels: np.ndarray,
    *,
    min_class_precision: float = 0.45,
    min_class_recall: float = 0.45,
) -> list[float]:
    """Recall-balanced coordinate search of thresholds [c1..c4] strictly on Train OOF."""
    best_thr = [0.40, 0.40, 0.40, 0.40]
    neg_mask = oof_labels == 0
    for _ in range(3):
        for idx in range(4):
            cands = np.linspace(0.25, 0.70, 19)
            evals: list[tuple[float, float, float, float]] = []
            for cand in cands:
                trial = list(best_thr)
                trial[idx] = float(cand)
                preds = decode_probs_with_thresholds(oof_probs, trial)
                prec, rec, f1, _ = precision_recall_fscore_support(
                    oof_labels, preds, labels=[0, 1, 2, 3, 4], zero_division=0
                )
                pos_f1 = float(np.mean(f1[1:]))
                all_f1 = float(np.mean(f1))
                f05_vals = [
                    (1.25 * prec[c] * rec[c]) / max(0.25 * prec[c] + rec[c], 1e-8)
                    for c in range(1, 5)
                ]
                pos_f05 = float(np.mean(f05_vals))
                neg_fp_rate = float((preds[neg_mask] != 0).mean()) if neg_mask.any() else 0.0
                score = 0.65 * pos_f1 + 0.25 * pos_f05 + 0.10 * all_f1 - 0.15 * neg_fp_rate
                evals.append((float(cand), score, float(prec[idx + 1]), float(rec[idx + 1])))

            safe = [e for e in evals if e[2] >= min_class_precision and e[3] >= min_class_recall]
            pool = safe if safe else evals
            best_cand = max(pool, key=lambda e: e[1])[0]
            best_thr[idx] = best_cand
    return [round(x, 3) for x in best_thr]


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    preds = decode_probs_with_thresholds(probs, thresholds)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, preds, labels=[0, 1, 2, 3, 4], zero_division=0
    )
    per_class: dict[str, dict[str, Any]] = {}
    for c, name in enumerate(GROUP_LABEL_NAMES):
        y_bin = (y_true == c).astype(np.int32)
        pr_auc = float(average_precision_score(y_bin, probs[:, c])) if y_bin.sum() > 0 else 0.0
        per_class[name] = {
            "precision": round(float(prec[c]), 4),
            "recall": round(float(rec[c]), 4),
            "f1": round(float(f1[c]), 4),
            "pr_auc": round(pr_auc, 4),
            "support": int(sup[c]),
        }
    macro_f1_5 = float(np.mean(f1))
    macro_f1_4 = float(np.mean(f1[1:]))
    macro_pr_auc_4 = float(np.mean([per_class[n]["pr_auc"] for n in GROUP_LABEL_NAMES[1:]]))
    acc = float((preds == y_true).mean())
    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2, 3, 4]).tolist()
    return {
        "accuracy": round(acc, 4),
        "macro_f1_5": round(macro_f1_5, 4),
        "macro_f1_4": round(macro_f1_4, 4),
        "macro_pr_auc_4": round(macro_pr_auc_4, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "thresholds": list(thresholds) if thresholds is not None else None,
    }


def train_one_model(
    model_name: str,
    train_samples: Sequence[dict[str, Any]],
    val_samples: Sequence[dict[str, Any]] | None,
    *,
    device: torch.device,
    epochs: int = 65,
    batch_size: int = 24,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    model_kwargs: dict[str, Any] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train a single group model with balanced sampling, cosine LR, and EMA."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    kwargs = dict(model_kwargs or {})
    model = build_group_v2_model(model_name, **kwargs).to(device)
    ema = ModelEMA(model, decay=0.985)

    train_ds = SubgroupDataset(train_samples, augment=True, seed=seed, distractor_prob=0.25)
    labels = [int(s["label_id"]) for s in train_samples]
    cw = compute_class_weights(labels, num_classes=5, power=0.55, max_weight=5.0).to(device)

    # Standard shuffled DataLoader (no stacked WeightedRandomSampler prior amplification)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g, collate_fn=collate_train_batch)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    best_state = copy.deepcopy(ema.shadow.state_dict())
    best_score = -1.0
    best_epoch = 0
    val_labels = np.array([int(s["label_id"]) for s in val_samples], dtype=np.int64) if val_samples else None
    val_loader = (
        DataLoader(SubgroupDataset(val_samples, augment=False), batch_size=batch_size, shuffle=False, collate_fn=collate_train_batch)
        if val_samples else None
    )

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in loader:
            b = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(
                b["node_feats"], b["edge_feats"], b["hyper_feats"],
                b["node_mask"], b["time_mask"], b["mouse_mask"], b["duration_s"],
            )
            loss = compute_group_v2_loss(out, b, cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)
            total_loss += float(loss.item())
            steps += 1
        scheduler.step()

        if val_loader is not None and val_labels is not None and ((ep % 5 == 0) or ep == epochs):
            ema.shadow.eval()
            probs_list: list[np.ndarray] = []
            with torch.no_grad():
                for vb in val_loader:
                    vb_dev = {k: v.to(device) for k, v in vb.items()}
                    vout = ema.shadow(
                        vb_dev["node_feats"], vb_dev["edge_feats"], vb_dev["hyper_feats"],
                        vb_dev["node_mask"], vb_dev["time_mask"], vb_dev["mouse_mask"], vb_dev["duration_s"],
                    )
                    probs_list.append(torch.softmax(vout["clip_logits"], dim=-1).cpu().numpy())
            probs = np.concatenate(probs_list, axis=0)
            m = compute_classification_metrics(val_labels, probs)
            score = 0.6 * m["macro_f1_4"] + 0.4 * m["macro_pr_auc_4"]
            if score >= best_score:
                best_score = score
                best_epoch = ep
                best_state = copy.deepcopy(ema.shadow.state_dict())

    if val_samples is None:
        best_state = copy.deepcopy(ema.shadow.state_dict())
        best_epoch = epochs

    best_model = build_group_v2_model(model_name, **kwargs).to(device)
    best_model.load_state_dict(best_state)
    best_model.eval()
    return best_model, {"best_epoch": best_epoch, "best_val_score": round(best_score, 4)}
