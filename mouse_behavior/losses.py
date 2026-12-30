"""Losses that never turn absent annotations into negative labels.

Group supervision is a set: target row order has no semantic meaning. Only
explicitly complete samples supervise unmatched queries as absent groups.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from torch.nn import functional as F


def _zero(tensor: Tensor) -> Tensor:
    """An exact differentiable zero, including when unobserved values are NaN."""
    return tensor.reshape(-1)[:0].sum()


def masked_bce_with_logits(
    logits: Tensor,
    target: Tensor,
    mask: Tensor,
    pos_weight: Tensor | float | None = None,
) -> tuple[Tensor, int]:
    """Mean BCE over known elements and the number of supervised elements.

    Target and mask must have the same shape as logits. Unknown targets/logits
    are never evaluated, so placeholders such as NaN cannot pollute the loss.
    ``pos_weight`` follows PyTorch broadcasting against the original shape.
    """
    if not logits.is_floating_point():
        raise TypeError("logits must be a floating-point tensor")
    target = torch.as_tensor(target, dtype=logits.dtype, device=logits.device)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    if logits.shape != target.shape or logits.shape != mask.shape:
        raise ValueError("logits, target, and mask must have identical shapes")
    count = int(mask.sum().item())
    if count == 0:
        return _zero(logits), 0
    known_logits, known_target = logits[mask], target[mask]
    if not torch.isfinite(known_logits).all():
        raise ValueError("Known logits must be finite")
    if not torch.isfinite(known_target).all() or not (
        (known_target >= 0) & (known_target <= 1)
    ).all():
        raise ValueError("Known BCE targets must be finite and between 0 and 1")
    weight = None
    if pos_weight is not None:
        weight = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
        try:
            weight = torch.broadcast_to(weight, logits.shape)[mask]
        except RuntimeError as exc:
            raise ValueError("pos_weight is not broadcastable to logits") from exc
        if not torch.isfinite(weight).all() or (weight < 0).any():
            raise ValueError("Known pos_weight values must be finite and nonnegative")
    return F.binary_cross_entropy_with_logits(
        known_logits, known_target, pos_weight=weight, reduction="mean"
    ), count


def masked_temporal_max(logits: Tensor, observation_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Pool [B,N,T,K] over observed times; all-missing mice return zero/False.

    This is a clip-presence pooling operation, not a source of frame labels.
    """
    if logits.ndim != 4 or not logits.is_floating_point():
        raise ValueError("logits must be a floating tensor shaped [B,N,T,K]")
    mask = torch.as_tensor(observation_mask, device=logits.device, dtype=torch.bool)
    if tuple(mask.shape) != tuple(logits.shape[:3]):
        raise ValueError("observation_mask must have shape [B,N,T]")
    valid = mask.any(dim=2)
    if logits.shape[2] == 0:
        return logits.sum(dim=2), valid
    pooled = logits.masked_fill(~mask[..., None], -torch.inf).amax(dim=2)
    pooled = torch.where(valid[..., None], pooled, torch.zeros_like(pooled))
    return pooled, valid


def _matrix(value: Any, width: int, name: str, reference: Tensor, *, mask: bool = False) -> Tensor:
    dtype = torch.bool if mask else reference.dtype
    tensor = torch.as_tensor(value, device=reference.device, dtype=dtype)
    if tensor.ndim == 1 and tensor.numel() == 0:
        tensor = tensor.reshape(0, width)
    if tensor.ndim != 2 or tensor.shape[1] != width:
        raise ValueError(f"{name} must have shape [G,{width}]")
    return tensor


def _validate_known_target(target: Tensor, mask: Tensor, name: str) -> None:
    values = target[mask]
    if not torch.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError(f"Known {name} targets must be finite and between 0 and 1")


def _known_pairwise_cost(logits: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Detached normalized known-element BCE cost, shape [Q,G]."""
    q, width = logits.shape
    g = target.shape[0]
    if width == 0:
        return logits.new_zeros((q, g), dtype=torch.float32)
    expanded_mask = mask[None].expand(q, g, width)
    expanded_logits = logits.detach().float()[:, None].expand(q, g, width)
    expanded_target = target.detach().float()[None].expand(q, g, width)
    # Zero both operands at unknown positions before evaluating BCE.
    safe_logits = torch.where(expanded_mask, expanded_logits, 0.0)
    safe_target = torch.where(expanded_mask, expanded_target, 0.0)
    if not torch.isfinite(safe_logits).all():
        raise ValueError("Known group matching logits must be finite")
    costs = F.binary_cross_entropy_with_logits(safe_logits, safe_target, reduction="none")
    costs = torch.where(expanded_mask, costs, 0.0)
    return costs.sum(-1) / mask.sum(-1).clamp_min(1)[None]


def _canonical_order(members: Tensor, member_mask: Tensor, behaviors: Tensor, behavior_mask: Tensor) -> list[int]:
    """Make tied Hungarian assignments independent of target storage order."""
    keys = torch.cat(
        [member_mask.float(), torch.where(member_mask, members, 0.0).float(),
         behavior_mask.float(), torch.where(behavior_mask, behaviors, 0.0).float()],
        dim=1,
    ).detach().cpu().tolist()
    return sorted(range(len(keys)), key=lambda i: tuple(keys[i]))


def _canonical_queries(cost: Tensor, presence: Tensor, members: Tensor, member_mask: Tensor,
                       behaviors: Tensor, behavior_mask: Tensor) -> list[int]:
    """Resolve cost ties reproducibly when otherwise equivalent queries move.

    Reordering does not alter the Hungarian cost matrix values. Presence is
    only a deterministic tie-ordering key, never an extra matching cost.
    """
    keys = torch.cat(
        [cost.float(), -presence.detach().float()[:, None],
         torch.where(member_mask.any(0)[None], members.detach(), 0.0).float(),
         torch.where(behavior_mask.any(0)[None], behaviors.detach(), 0.0).float()],
        dim=1,
    )
    rows = torch.nan_to_num(keys).cpu().tolist()
    return sorted(range(len(rows)), key=lambda i: tuple(rows[i]))


def group_set_loss(
    outputs: Mapping[str, Tensor], targets: Sequence[Mapping[str, Any]]
) -> tuple[Tensor, dict[str, Any]]:
    """Partially supervised Hungarian set loss for multiple possibly overlapping groups.

    Outputs are presence [B,Q], members [B,Q,N], and behaviors [B,Q,K]. Optional
    query_mask [B,Q] excludes invalid queries from all supervision and matching;
    optional mouse_mask [B,N] removes unobservable mice from member supervision.
    Missing output masks default to all True. Each
    target has members/member_mask [G,N], behaviors/behavior_mask [G,K], and
    scalar flags ``complete`` (default False) and ``sample_valid`` (default
    True). The three batch-global mean BCE components have equal weight.

    Matching uses ONLY normalized known member and behavior BCE. Unknown
    entries never contribute. Completely unspecified target rows are skipped
    and disable unmatched-query negatives for their sample. A genuinely
    complete empty target set supervises every valid query as absent. No behavior
    names or implied negatives are introduced by this function.
    """
    required = ("presence_logits", "member_logits", "behavior_logits")
    if any(key not in outputs for key in required):
        raise ValueError(f"outputs must contain {required}")
    presence, member, behavior = (outputs[key] for key in required)
    if presence.ndim != 2 or member.ndim != 3 or behavior.ndim != 3:
        raise ValueError("Expected presence [B,Q], member [B,Q,N], behavior [B,Q,K]")
    if member.shape[:2] != presence.shape or behavior.shape[:2] != presence.shape:
        raise ValueError("All group output tensors must share [B,Q]")
    if not all(x.is_floating_point() for x in (presence, member, behavior)):
        raise TypeError("All group logits must be floating-point tensors")
    if len({x.device for x in (presence, member, behavior)}) != 1:
        raise ValueError("All group output tensors must be on the same device")
    batch, queries = presence.shape
    if queries == 0:
        raise ValueError("At least one group query is required")
    if len(targets) != batch:
        raise ValueError("targets length must equal output batch size")
    query_mask = torch.as_tensor(
        outputs.get("query_mask", torch.ones_like(presence, dtype=torch.bool)),
        device=presence.device, dtype=torch.bool,
    )
    mouse_mask = torch.as_tensor(
        outputs.get("mouse_mask", torch.ones((batch, member.shape[2]), device=member.device, dtype=torch.bool)),
        device=member.device, dtype=torch.bool,
    )
    if query_mask.shape != presence.shape:
        raise ValueError("query_mask must have shape [B,Q]")
    if mouse_mask.shape != (batch, member.shape[2]):
        raise ValueError("mouse_mask must have shape [B,N]")
    zero = _zero(presence) + _zero(member) + _zero(behavior)
    sums = {"presence": zero, "member": zero, "behavior": zero}
    counts = {"presence": 0, "member": 0, "behavior": 0}
    stats: dict[str, Any] = {
        "valid_samples": 0, "skipped_samples": 0, "matched_groups": 0,
        "skipped_unknown_groups": 0, "ignored_unmatched_queries": 0,
        "complete_samples": 0,
    }

    for b, target in enumerate(targets):
        valid_query_indices = torch.nonzero(query_mask[b], as_tuple=False).flatten()
        valid_queries = valid_query_indices.numel()
        if not bool(target.get("sample_valid", True)) or valid_queries == 0:
            stats["skipped_samples"] += 1
            continue
        stats["valid_samples"] += 1
        mt = _matrix(target["members"], member.shape[2], "members", member)
        mm = _matrix(target["member_mask"], member.shape[2], "member_mask", member, mask=True)
        bt = _matrix(target["behaviors"], behavior.shape[2], "behaviors", behavior)
        bm = _matrix(target["behavior_mask"], behavior.shape[2], "behavior_mask", behavior, mask=True)
        groups = mt.shape[0]
        if any(x.shape[0] != groups for x in (mm, bt, bm)):
            raise ValueError("All group target tensors must have the same G")
        if groups > valid_queries:
            raise ValueError(
                f"Sample {b} has G={groups} target groups but only valid Q={valid_queries} "
                f"queries (total Q={queries})"
            )
        mm = mm & mouse_mask[b][None]
        _validate_known_target(mt, mm, "member")
        _validate_known_target(bt, bm, "behavior")
        known_group = mm.any(-1) | bm.any(-1)
        unknown_groups = int((~known_group).sum().item())
        stats["skipped_unknown_groups"] += unknown_groups
        complete = bool(target.get("complete", False)) and unknown_groups == 0
        stats["complete_samples"] += int(complete)
        mt, mm, bt, bm = (x[known_group] for x in (mt, mm, bt, bm))
        order = _canonical_order(mt, mm, bt, bm)
        mt, mm, bt, bm = (x[order] for x in (mt, mm, bt, bm))
        matched = mt.shape[0]
        if matched:
            with torch.no_grad():
                valid_members = member[b, valid_query_indices]
                valid_behaviors = behavior[b, valid_query_indices]
                valid_presence = presence[b, valid_query_indices]
                cost = _known_pairwise_cost(valid_members, mt, mm)
                cost = cost + _known_pairwise_cost(valid_behaviors, bt, bm)
                query_order = _canonical_queries(cost, valid_presence, valid_members, mm, valid_behaviors, bm)
                ordered_query_index, target_index = linear_sum_assignment(cost[query_order].cpu().numpy())
                query_index = [query_order[i] for i in ordered_query_index]
            qi = valid_query_indices[torch.as_tensor(query_index, dtype=torch.long, device=presence.device)]
            ti = torch.as_tensor(target_index, dtype=torch.long, device=presence.device)
            for name, prediction, truth, known in (
                ("member", member[b, qi], mt[ti], mm[ti]),
                ("behavior", behavior[b, qi], bt[ti], bm[ti]),
            ):
                component, count = masked_bce_with_logits(prediction, truth, known)
                sums[name] = sums[name] + component * count
                counts[name] += count
        else:
            qi = torch.empty(0, dtype=torch.long, device=presence.device)
        stats["matched_groups"] += matched
        presence_target = torch.zeros_like(presence[b])
        presence_mask = query_mask[b].clone() if complete else torch.zeros_like(query_mask[b])
        presence_target[qi] = 1.0
        presence_mask[qi] = True
        if not complete:
            stats["ignored_unmatched_queries"] += valid_queries - matched
        component, count = masked_bce_with_logits(presence[b], presence_target, presence_mask)
        sums["presence"] = sums["presence"] + component * count
        counts["presence"] += count

    total = zero
    for name in sums:
        component = sums[name] / max(counts[name], 1)
        total = total + component
        stats[f"{name}_count"] = counts[name]
        stats[f"loss_{name}"] = float(component.detach().cpu())
    stats["supervised_count"] = sum(counts.values())
    return total, stats


def masked_focal_bce_with_logits(
    logits: Tensor,
    target: Tensor,
    mask: Tensor,
    pos_weight: Tensor | float | None = None,
    gamma: float = 0.0,
    label_smoothing: float = 0.0,
) -> tuple[Tensor, int]:
    """Masked BCE with optional pos_weight, focal modulation, and label smoothing."""
    if not logits.is_floating_point():
        raise TypeError("logits must be a floating-point tensor")
    target = torch.as_tensor(target, dtype=logits.dtype, device=logits.device)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    if logits.shape != target.shape or logits.shape != mask.shape:
        raise ValueError("logits, target, and mask must have identical shapes")
    count = int(mask.sum().item())
    if count == 0:
        return _zero(logits), 0
    known_logits = logits[mask]
    known_target = target[mask]
    if not torch.isfinite(known_logits).all():
        raise ValueError("Known logits must be finite")
    if not torch.isfinite(known_target).all() or not (
        (known_target >= 0) & (known_target <= 1)
    ).all():
        raise ValueError("Known BCE targets must be finite and between 0 and 1")
    weight = None
    if pos_weight is not None:
        weight = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
        weight = torch.broadcast_to(weight, logits.shape)[mask]
        if not torch.isfinite(weight).all() or (weight < 0).any():
            raise ValueError("Known pos_weight values must be finite and nonnegative")
    smooth = float(label_smoothing)
    if smooth < 0.0 or smooth >= 0.5:
        raise ValueError("label_smoothing must be in [0, 0.5)")
    smoothed_target = known_target * (1.0 - smooth) + 0.5 * smooth if smooth > 0.0 else known_target
    bce = F.binary_cross_entropy_with_logits(
        known_logits, smoothed_target, pos_weight=weight, reduction="none"
    )
    g = float(gamma)
    if g > 0.0:
        prob = known_logits.sigmoid()
        p_t = known_target * prob + (1.0 - known_target) * (1.0 - prob)
        bce = ((1.0 - p_t).clamp(min=0.0, max=1.0) ** g) * bce
    return bce.mean(), count


def masked_temporal_tv_loss(logits: Tensor, observation_mask: Tensor) -> Tensor:
    """Temporal total-variation penalty on consecutive observed probabilities."""
    if logits.ndim != 4 or logits.shape[2] < 2:
        return _zero(logits)
    pair_mask = observation_mask[:, :, 1:] & observation_mask[:, :, :-1]
    if not bool(pair_mask.any().item()):
        return _zero(logits)
    probs = logits.sigmoid()
    diff = (probs[:, :, 1:, :] - probs[:, :, :-1, :]).abs()
    return diff[pair_mask.unsqueeze(-1).expand_as(diff)].mean()
