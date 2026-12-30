"""V3-SOTA losses: Asymmetric Loss, Soft-Dice, Truncated MSE, 10-class / 3-way aux, and KD."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def _zero(ref: Tensor) -> Tensor:
    return ref.sum() * 0.0


def masked_asl_bce_loss(
    logits: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    pos_weight: Tensor | float | None = None,
    sample_weight: Tensor | None = None,
    gamma_neg: float = 1.5,
    gamma_pos: float = 0.0,
    clip: float = 0.03,
    label_smoothing: float = 0.02,
) -> tuple[Tensor, float]:
    """Asymmetric BCE loss with per-frame weight support and bounded pos_weight."""
    target = torch.as_tensor(target, dtype=logits.dtype, device=logits.device)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    if sample_weight is not None:
        w_f = torch.as_tensor(sample_weight, dtype=logits.dtype, device=logits.device)
        w_f = torch.broadcast_to(w_f, logits.shape)
        eff_mask = mask & (w_f > 0.0)
    else:
        w_f = None
        eff_mask = mask

    cnt_int = int(eff_mask.sum().item())
    if cnt_int == 0:
        return _zero(logits), 0.0

    z = logits[eff_mask]
    y = target[eff_mask]
    smooth = float(label_smoothing)
    y_sm = y * (1.0 - smooth) + 0.5 * smooth if smooth > 0.0 else y

    if float(gamma_neg) <= 0.0 and float(gamma_pos) <= 0.0 and float(clip) <= 0.0:
        pw = None
        if pos_weight is not None:
            pw = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
            pw = torch.broadcast_to(pw, logits.shape)[eff_mask]
        loss_vec = F.binary_cross_entropy_with_logits(z, y_sm, pos_weight=pw, reduction="none")
    else:
        prob = z.sigmoid()
        p_pos = prob.clamp(min=1e-6, max=1.0 - 1e-6)
        p_neg = (1.0 - prob)
        if clip > 0.0:
            p_neg = (p_neg + float(clip)).clamp(max=1.0)
        p_neg = p_neg.clamp(min=1e-6)
        loss_pos = -y_sm * torch.log(p_pos)
        loss_neg = -(1.0 - y_sm) * torch.log(p_neg)
        if gamma_pos > 0.0:
            loss_pos = ((1.0 - p_pos).clamp(min=0.0) ** float(gamma_pos)) * loss_pos
        if gamma_neg > 0.0:
            pt_neg = (1.0 - p_neg).clamp(min=0.0)
            loss_neg = (pt_neg ** float(gamma_neg)) * loss_neg
        if pos_weight is not None:
            pw = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
            pw = torch.broadcast_to(pw, logits.shape)[eff_mask]
            loss_pos = loss_pos * pw
        loss_vec = loss_pos + loss_neg

    if w_f is not None:
        wm = w_f[eff_mask]
        denom = float(wm.sum().item())
        return (loss_vec * wm).sum() / max(denom, 1e-6), denom
    return loss_vec.mean(), float(cnt_int)


def masked_soft_dice_loss(
    logits: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    sample_weight: Tensor | None = None,
    eps: float = 1.0,
) -> Tensor:
    """Class-balanced masked Soft-Dice loss directly aligned with Macro F1."""
    mask = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    if not bool(mask.any().item()):
        return _zero(logits)
    probs = logits.sigmoid()
    target = torch.as_tensor(target, dtype=logits.dtype, device=logits.device)
    if sample_weight is not None:
        w = torch.as_tensor(sample_weight, dtype=logits.dtype, device=logits.device)
        w = torch.where(mask, torch.broadcast_to(w, logits.shape), 0.0)
    else:
        w = mask.to(dtype=logits.dtype)

    num_classes = logits.shape[-1]
    losses = []
    reduce_dims = tuple(range(logits.ndim - 1))
    inter = (w * probs * target).sum(dim=reduce_dims)
    den_p = (w * probs).sum(dim=reduce_dims)
    den_t = (w * target).sum(dim=reduce_dims)
    has_known = mask.any(dim=reduce_dims)
    for c in range(num_classes):
        if bool(has_known[c].item()):
            dice = (2.0 * inter[c] + eps) / (den_p[c] + den_t[c] + eps)
            losses.append(1.0 - dice)
    if not losses:
        return _zero(logits)
    return torch.stack(losses).mean()


def masked_truncated_mse_loss(
    logits: Tensor,
    observation_mask: Tensor,
    *,
    tau: float = 4.0,
) -> Tensor:
    """MS-TCN truncated MSE smoothness over consecutive observed log-probabilities."""
    if logits.ndim != 4 or logits.shape[2] < 2:
        return _zero(logits)
    pair_mask = observation_mask[:, :, 1:] & observation_mask[:, :, :-1]
    if not bool(pair_mask.any().item()):
        return _zero(logits)
    log_p = F.logsigmoid(logits)
    diff = (log_p[:, :, 1:, :] - log_p[:, :, :-1, :]).abs().clamp(max=float(tau))
    sq = diff * diff
    return sq[pair_mask.unsqueeze(-1).expand_as(sq)].mean()


def masked_aux_10class_loss(
    aux_logits: Tensor,
    aux_targets: Tensor,
    observation_mask: Tensor,
    *,
    label_smoothing: float = 0.05,
) -> Tensor:
    """10-class source_behavior auxiliary CE loss over frames with aux_targets >= 0."""
    valid = (aux_targets >= 0) & observation_mask
    if not bool(valid.any().item()):
        return _zero(aux_logits)
    flat_logits = aux_logits[valid]
    flat_targets = aux_targets[valid].long()
    return F.cross_entropy(flat_logits, flat_targets, label_smoothing=float(label_smoothing))


def masked_soft_3way_loss(
    three_logits: Tensor,
    binary_target: Tensor,
    binary_known: Tensor,
    observation_mask: Tensor,
    *,
    label_smoothing: float = 0.05,
) -> Tensor:
    """Soft 3-way (0=neither, 1=grooming, 2=rear_climb) regularizer excluding double-positive overlaps."""
    both_known = binary_known[..., 0] & binary_known[..., 1] & observation_mask
    g_pos = binary_target[..., 0] > 0.5
    r_pos = binary_target[..., 1] > 0.5
    valid = both_known & ~(g_pos & r_pos)
    if not bool(valid.any().item()):
        return _zero(three_logits)
    cls_y = torch.zeros_like(observation_mask, dtype=torch.long)
    cls_y = torch.where(g_pos, torch.ones_like(cls_y), cls_y)
    cls_y = torch.where(r_pos, torch.full_like(cls_y, 2), cls_y)
    return F.cross_entropy(three_logits[valid], cls_y[valid], label_smoothing=float(label_smoothing))


def masked_binary_kd_loss(
    student_logits: Tensor,
    teacher_probs: Tensor,
    mask: Tensor,
    *,
    temperature: float = 2.0,
) -> Tensor:
    """Temperature-scaled binary KL divergence between student logits and teacher probabilities."""
    mask = torch.as_tensor(mask, dtype=torch.bool, device=student_logits.device)
    if not bool(mask.any().item()):
        return _zero(student_logits)
    t_val = float(temperature)
    p_clamped = teacher_probs[mask].clamp(min=1e-4, max=1.0 - 1e-4)
    t_logits = torch.log(p_clamped / (1.0 - p_clamped))
    p_soft = (t_logits / t_val).sigmoid()
    s_scaled = student_logits[mask] / t_val
    q_soft = s_scaled.sigmoid().clamp(min=1e-6, max=1.0 - 1e-6)
    kl = p_soft * (torch.log(p_soft.clamp(min=1e-6)) - torch.log(q_soft)) + (1.0 - p_soft) * (
        torch.log((1.0 - p_soft).clamp(min=1e-6)) - torch.log((1.0 - q_soft).clamp(min=1e-6))
    )
    return kl.mean() * (t_val * t_val)
