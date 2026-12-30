"""A SkeleTR-inspired mouse adaptation for set-valued group predictions.

This is a new, untrained PyTorch implementation, not a faithful reproduction of
the official SkeleTR model or an import of its human-action checkpoints.  One
locally consistent mouse tracklet is supplied per mouse and analysis window;
the original paper's sampler of many short human tracklets is not reproduced.

The fixed keypoint order is nose, left ear, right ear, base of neck, left hip,
right hip, base of tail.  Coordinates use one fixed cage coordinate system.
Only the pose branch is body-centred.  Scene coordinates, visible-keypoint
envelope boxes and real time differences remain available to both variants.
These boxes are computed from keypoints, not supplied detector bounding boxes.
Confidence is a quality feature, never a third spatial coordinate.  When the
observed points defining the body centre change, derived local and centre
velocities for that transition are unavailable and represented by zeros.

The baseline and improved variants have the same encoder and query heads.
``relative_geometry=True`` adds a learned relative-geometry attention bias.
No group labels, candidate groups, heuristic spatial clusters or global animal
identities are supplied to the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


KEYPOINT_NAMES = (
    "nose", "left_ear", "right_ear", "base_of_neck", "left_hip",
    "right_hip", "base_of_tail",
)
MOUSE7_EDGES = ((0, 3), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6))
MOUSE7_PARTS = ((0, 1, 2), (3, 4, 5), (6,))


@dataclass(frozen=True)
class GroupModelConfig:
    """Model sizes; all widths are deliberately small for the initial model.

    ``max_animals`` limits mouse slots, not a budget of temporal tokens.
    A mouse contributes at most ``temporal_bins + 4`` tokens.  Use the same
    values in both variants when comparing their recognition performance.
    """

    dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    num_queries: int = 6
    num_behaviors: int = 4
    temporal_bins: int = 8
    max_animals: int = 20
    dropout: float = 0.1
    relative_geometry: bool = False

    def __post_init__(self) -> None:
        for name in (
            "dim", "num_heads", "num_layers", "num_queries", "num_behaviors",
            "temporal_bins", "max_animals",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.dim % self.num_heads:
            raise ValueError("dim must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")


def _masked_mean(
    values: Tensor, valid: Tensor, dim: Any, keepdim: bool = False,
) -> Tensor:
    """Mean feature vectors; a wholly missing reduction returns exact zeros."""
    weight = valid.to(values.dtype).unsqueeze(-1)
    numerator = (values * weight).sum(dim=dim, keepdim=keepdim)
    denominator = weight.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)
    return numerator / denominator


def _time_pool(values: Tensor, valid: Tensor, bins: int) -> Tuple[Tensor, Tensor]:
    """Pool [B,N,T,D] to chronological bins, excluding missing observations."""
    batch, animals, length, channels = values.shape
    weight = valid.to(values.dtype).reshape(batch * animals, 1, length)
    numerator = (values * valid[..., None]).reshape(
        batch * animals, length, channels,
    ).transpose(1, 2)
    numerator = F.adaptive_avg_pool1d(numerator, bins)
    denominator = F.adaptive_avg_pool1d(weight, bins)
    pooled = numerator / denominator.clamp_min(torch.finfo(values.dtype).eps)
    pooled = pooled.transpose(1, 2).reshape(batch, animals, bins, channels)
    bin_valid = denominator.reshape(batch, animals, bins) > 0
    return pooled * bin_valid[..., None], bin_valid


def _time_velocity(values: Tensor, valid: Tensor, seconds: Tensor) -> Tensor:
    """Backward differences along axis 2; never differentiate across a gap.

    ``values`` is [B,N,T,D] or [B,N,T,V,D], and ``valid`` omits its last axis.
    Non-positive time intervals are unavailable derivatives rather than jumps.
    """
    if values.shape[2] == 1:
        return torch.zeros_like(values)
    dt = seconds[:, 1:] - seconds[:, :-1]
    interval_valid = torch.isfinite(dt) & (dt > 1e-6)
    safe_dt = torch.where(interval_valid, dt, torch.ones_like(dt))
    dt_shape = (values.shape[0], 1, values.shape[2] - 1) + (1,) * (values.ndim - 3)
    mask_shape = (values.shape[0], 1, values.shape[2] - 1) + (1,) * (valid.ndim - 3)
    pair_valid = valid[:, :, 1:] & valid[:, :, :-1]
    pair_valid = pair_valid & interval_valid.reshape(mask_shape)
    difference = (values[:, :, 1:] - values[:, :, :-1]) / safe_dt.reshape(dt_shape)
    difference = torch.where(pair_valid[..., None], difference, torch.zeros_like(difference))
    return torch.cat((torch.zeros_like(values[:, :, :1]), difference), dim=2)


class _MouseGraphBlock(nn.Module):
    """Shared mouse7 convolution with only observed neighbours in its mean."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        adjacency = torch.eye(7)
        for first, second in MOUSE7_EDGES:
            adjacency[first, second] = adjacency[second, first] = 1
        self.register_buffer("adjacency", adjacency)
        self.norm = nn.LayerNorm(dim)
        self.self_projection = nn.Linear(dim, dim)
        self.neighbour_projection = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: Tensor, valid: Tensor) -> Tensor:
        normalized = self.norm(values) * valid[..., None]
        adjacency = self.adjacency.to(normalized.dtype)
        neighbours = torch.einsum("vw,bntwd->bntvd", adjacency, normalized)
        counts = torch.einsum("vw,bntw->bntv", adjacency, valid.to(normalized.dtype))
        neighbours = neighbours / counts.clamp_min(1.0)[..., None]
        update = self.self_projection(normalized) + self.neighbour_projection(neighbours)
        return (values + self.dropout(F.gelu(update))) * valid[..., None]


class _MaskedTemporalBlock(nn.Module):
    """A partial temporal convolution, independent of mouse slot ordering."""

    def __init__(self, dim: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.dilation = dilation
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(
            dim, dim, kernel_size=3, padding=dilation, dilation=dilation,
            groups=dim, bias=False,
        )
        self.projection = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: Tensor, valid: Tensor) -> Tensor:
        batch, animals, length, joints, dim = values.shape
        normalized = self.norm(values) * valid[..., None]
        flattened = normalized.permute(0, 1, 3, 4, 2).reshape(-1, dim, length)
        mask = valid.permute(0, 1, 3, 2).reshape(-1, 1, length).to(flattened.dtype)
        counts = F.conv1d(
            mask, torch.ones(1, 1, 3, device=mask.device, dtype=mask.dtype),
            padding=self.dilation, dilation=self.dilation,
        )
        update = self.conv(flattened) * (3.0 / counts.clamp_min(1.0))
        update = update.reshape(batch, animals, joints, dim, length)
        update = update.permute(0, 1, 4, 2, 3)
        update = self.projection(F.gelu(update))
        return (values + self.dropout(update)) * valid[..., None]


class _MaskedAttention(nn.Module):
    """Attention with an explicit all-keys-missing path and optional bias."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, queries: Tensor, memory: Tensor, query_mask: Tensor,
        memory_mask: Tensor, bias: Optional[Tensor] = None,
    ) -> Tensor:
        batch, query_count, dim = queries.shape
        memory_count = memory.shape[1]
        query = self.query(queries).reshape(batch, query_count, self.heads, self.head_dim)
        key = self.key(memory).reshape(batch, memory_count, self.heads, self.head_dim)
        value = self.value(memory).reshape(batch, memory_count, self.heads, self.head_dim)
        query, key, value = (item.transpose(1, 2) for item in (query, key, value))
        # FP32 scores prevent half-precision overflow and make the masked path
        # well-defined.  All-missing rows use zero weights, never softmax(-inf).
        logits = torch.matmul(query.float(), key.float().transpose(-1, -2))
        logits = logits * (self.head_dim ** -0.5)
        if bias is not None:
            logits = logits + bias.float()
        allowed = memory_mask[:, None, None, :]
        logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1) * allowed
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        weights = self.dropout(weights)
        attended = torch.matmul(weights, value.float()).to(value.dtype)
        attended = attended.transpose(1, 2).reshape(batch, query_count, dim)
        output = self.output(attended)
        output_valid = query_mask & memory_mask.any(dim=-1, keepdim=True)
        return output * output_valid[..., None]


class _EncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(dim)
        self.attention = _MaskedAttention(dim, heads, dropout)
        self.feedforward_norm = nn.LayerNorm(dim)
        self.feedforward = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: Tensor, valid: Tensor, bias: Optional[Tensor]) -> Tensor:
        normalized = self.attention_norm(values)
        update = self.attention(normalized, normalized, valid, valid, bias)
        values = (values + self.dropout(update)) * valid[..., None]
        update = self.feedforward(self.feedforward_norm(values))
        return (values + self.dropout(update)) * valid[..., None]


class _RelativeGeometryBias(nn.Module):
    """Learn attention biases from displacement, distance, velocity and time."""

    def __init__(self, heads: int) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, heads))
        # The improvement starts as a zero bias, not an arbitrary spatial rule.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, geometry: Tensor) -> Tensor:
        # geometry: centre x/y, velocity x/y, relative time in actual seconds.
        displacement = geometry[:, :, None, :2] - geometry[:, None, :, :2]
        distance = torch.sqrt(displacement.square().sum(dim=-1, keepdim=True) + 1e-8)
        velocity = geometry[:, :, None, 2:4] - geometry[:, None, :, 2:4]
        elapsed = geometry[:, :, None, 4:5] - geometry[:, None, :, 4:5]
        features = torch.cat((displacement, distance, velocity, elapsed), dim=-1)
        features = features.to(self.network[0].weight.dtype)
        bias = 4.0 * torch.tanh(self.network(features))
        return bias.permute(0, 3, 1, 2)


class GroupBehaviorModel(nn.Module):
    """Predict a set of groups at the centre time of an analysis window.

    Inputs:
        xy: [B,N,T,7,2], coordinates in a fixed cage coordinate system.
        confidence: [B,N,T,7], keypoint confidence (not z).
        point_mask: [B,N,T,7], explicit observation validity.
        time: [B,T], real timestamps in seconds, in chronological order.
        animal_mask: [B,N], real tracklet slots versus padding slots.
        time_mask: optional [B,T], true for the unpadded frame prefix.  An
            internal frame with no detections still has time_mask=True; its
            point_mask is false.  Only right padding may have time_mask=False.

    Outputs:
        presence_logits: [B,Q]
        member_logits: [B,Q,N]
        behavior_logits: [B,Q,num_behaviors]
        query_mask: [B,Q], a prediction is supported by some window evidence.
        mouse_mask: [B,N], a real slot has at least one usable observation.

    An unsupported logit is exactly zero, a neutral value.  Training losses and
    prediction decoding MUST apply the returned masks; sigmoid(0) is not a
    claim of presence or membership.  The model does not decide minimum group
    size or solve assignment; matched supervision and decoding do that outside
    this module.  No pretrained weights are included.

    The query time is index ``(real_length - 1) // 2``.  Samples with different
    unpadded lengths are encoded separately so batching does not change the
    query time, pooling bins or duration.  A batch with a common real length
    uses a vectorized path.  Permutation and padding invariance refer to eval
    mode; independent dropout draws naturally differ during training.
    """

    def __init__(
        self, config: Optional[GroupModelConfig | Mapping[str, Any]] = None,
        **overrides: Any,
    ) -> None:
        super().__init__()
        if config is not None and overrides:
            raise ValueError("Pass a config or keyword settings, not both")
        if config is None:
            config = GroupModelConfig(**overrides)
        elif isinstance(config, Mapping):
            config = GroupModelConfig(**config)
        if not isinstance(config, GroupModelConfig):
            raise TypeError("config must be GroupModelConfig or a mapping")
        self.config = config
        dim = config.dim
        # Local x/y, local velocity x/y, confidence.  Masking is separate.
        self.pose_projection = nn.Linear(5, dim)
        self.graph_blocks = nn.ModuleList([
            _MouseGraphBlock(dim, config.dropout),
            _MouseGraphBlock(dim, config.dropout),
        ])
        self.temporal_blocks = nn.ModuleList([
            _MaskedTemporalBlock(dim, 1, config.dropout),
            _MaskedTemporalBlock(dim, 2, config.dropout),
        ])
        # Visible-keypoint envelope(4), centre(2), relative time(1),
        # confidence(1), duration(1).  Detector boxes are not model inputs.
        self.scene_embedding = nn.Sequential(nn.Linear(9, dim), nn.GELU(), nn.Linear(dim, dim))
        self.token_types = nn.Embedding(5, dim)  # global, time, head, torso, tail
        self.encoder = nn.ModuleList([
            _EncoderBlock(dim, config.num_heads, config.dropout)
            for _ in range(config.num_layers)
        ])
        self.geometry_bias = _RelativeGeometryBias(config.num_heads) if config.relative_geometry else None
        self.queries = nn.Parameter(torch.empty(config.num_queries, dim))
        nn.init.normal_(self.queries, std=0.02)
        self.query_time = nn.Linear(2, dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.query_norm = nn.LayerNorm(dim)
        self.query_attention = _MaskedAttention(dim, config.num_heads, config.dropout)
        self.query_feedforward = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())
        self.presence_head = nn.Linear(dim, 1)
        self.behavior_head = nn.Linear(dim, config.num_behaviors)
        self.member_query = nn.Linear(dim, dim, bias=False)
        self.member_mouse = nn.Linear(dim, dim, bias=False)

    def _check_shapes(
        self, xy: Tensor, confidence: Tensor, point_mask: Tensor,
        time: Tensor, animal_mask: Tensor,
    ) -> None:
        if xy.ndim != 5 or xy.shape[-2:] != (7, 2):
            raise ValueError("xy must have shape [B,N,T,7,2]")
        batch, animals, length = xy.shape[:3]
        if batch < 1 or length < 1 or not 1 <= animals <= self.config.max_animals:
            raise ValueError(f"Require B,T >= 1 and 1 <= N <= {self.config.max_animals}")
        if confidence.shape != xy.shape[:-1] or point_mask.shape != xy.shape[:-1]:
            raise ValueError("confidence and point_mask must have shape [B,N,T,7]")
        if time.shape != (batch, length) or animal_mask.shape != (batch, animals):
            raise ValueError("time must be [B,T] and animal_mask must be [B,N]")
        if any(item.device != xy.device for item in (confidence, point_mask, time, animal_mask)):
            raise ValueError("All inputs must be on the same device")

    def _tokens(
        self, features: Tensor, valid: Tensor, frame_scene: Tensor,
        frame_geometry: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, int]:
        batch, animals, length = features.shape[:3]
        bins = min(length, self.config.temporal_bins)
        frame_valid = valid.any(dim=-1)
        frame_features = _masked_mean(features, valid, dim=3)
        global_features = _masked_mean(frame_features, frame_valid, dim=2)[:, :, None]
        global_valid = frame_valid.any(dim=2, keepdim=True)
        temporal_features, temporal_valid = _time_pool(frame_features, frame_valid, bins)
        temporal_scene, _ = _time_pool(frame_scene, frame_valid, bins)
        temporal_geometry, _ = _time_pool(frame_geometry, frame_valid, bins)
        global_scene = _masked_mean(frame_scene, frame_valid, dim=2)[:, :, None]
        global_geometry = _masked_mean(frame_geometry, frame_valid, dim=2)[:, :, None]
        parts, part_validity, part_scene, part_geometry = [], [], [], []
        for indices in MOUSE7_PARTS:
            part_mask = valid[..., list(indices)]
            parts.append(_masked_mean(features[..., list(indices), :], part_mask, dim=(2, 3)))
            part_validity.append(part_mask.any(dim=3).any(dim=2))
            observed_frames = part_mask.any(dim=3)
            part_scene.append(_masked_mean(frame_scene, observed_frames, dim=2))
            part_geometry.append(_masked_mean(frame_geometry, observed_frames, dim=2))
        tokens = torch.cat((global_features, temporal_features, torch.stack(parts, dim=2)), dim=2)
        token_mask = torch.cat((global_valid, temporal_valid, torch.stack(part_validity, dim=2)), dim=2)
        scenes = torch.cat((global_scene, temporal_scene, torch.stack(part_scene, dim=2)), dim=2)
        geometry = torch.cat((global_geometry, temporal_geometry, torch.stack(part_geometry, dim=2)), dim=2)
        types = torch.tensor([0] + [1] * bins + [2, 3, 4], device=features.device)
        scene_embedding = self.scene_embedding(scenes.to(self.scene_embedding[0].weight.dtype))
        tokens = (tokens + scene_embedding + self.token_types(types)[None, None]) * token_mask[..., None]
        return tokens, token_mask, geometry, bins

    def forward(
        self, xy: Tensor, confidence: Tensor, point_mask: Tensor,
        time: Tensor, animal_mask: Tensor, time_mask: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        self._check_shapes(xy, confidence, point_mask, time, animal_mask)
        if time_mask is None:
            return self._forward_window(xy, confidence, point_mask, time, animal_mask)
        batch, _, length = xy.shape[:3]
        if time_mask.shape != (batch, length) or time_mask.device != xy.device:
            raise ValueError("time_mask must be [B,T] on the same device as xy")
        time_mask = time_mask.bool()
        lengths = time_mask.sum(dim=1)
        prefix_mask = torch.arange(length, device=xy.device)[None] < lengths[:, None]
        if not torch.equal(time_mask, prefix_mask):
            raise ValueError(
                "time_mask describes right padding only; internal missing "
                "detections must use point_mask=False with time_mask=True"
            )
        # Taking actual prefixes is essential: a masked padded suffix must not
        # shift the central target, temporal bins or the duration embedding.
        # The all-padding case uses one entirely masked frame for safe tensor
        # shapes and returns no valid prediction.
        if bool((lengths == lengths[0]).all()):
            stop = max(int(lengths[0]), 1)
            return self._forward_window(
                xy[:, :, :stop], confidence[:, :, :stop],
                point_mask[:, :, :stop].bool() & time_mask[:, None, :stop, None],
                time[:, :stop], animal_mask,
            )
        outputs = []
        for index, real_length in enumerate(lengths.tolist()):
            stop = max(real_length, 1)
            outputs.append(self._forward_window(
                xy[index:index + 1, :, :stop],
                confidence[index:index + 1, :, :stop],
                point_mask[index:index + 1, :, :stop].bool()
                & time_mask[index:index + 1, None, :stop, None],
                time[index:index + 1, :stop], animal_mask[index:index + 1],
            ))
        return {key: torch.cat([output[key] for output in outputs], dim=0) for key in outputs[0]}

    def _forward_window(
        self, xy: Tensor, confidence: Tensor, point_mask: Tensor,
        time: Tensor, animal_mask: Tensor,
    ) -> dict[str, Tensor]:
        batch, animals, length = xy.shape[:3]
        # Keep feature construction in FP32.  Subtract the time origin before
        # downcasting float64 timestamps, preserving small real time intervals.
        time_work = time.to(torch.float64 if time.dtype == torch.float64 else torch.float32)
        time_valid = torch.isfinite(time_work)
        time_work = torch.nan_to_num(time_work, nan=0.0, posinf=0.0, neginf=0.0)
        centre_index = (length - 1) // 2
        seconds = (time_work - time_work[:, centre_index:centre_index + 1]).float()
        valid = point_mask.bool() & animal_mask.bool()[:, :, None, None]
        valid = valid & torch.isfinite(xy).all(dim=-1) & torch.isfinite(confidence)
        valid = valid & time_valid[:, None, :, None]
        xy = torch.nan_to_num(xy.float(), nan=0.0, posinf=0.0, neginf=0.0)
        xy = torch.where(valid[..., None], xy, torch.zeros_like(xy))
        confidence = torch.nan_to_num(confidence.float(), nan=0.0, posinf=0.0, neginf=0.0)
        confidence = confidence.clamp(0.0, 1.0) * valid
        frame_valid = valid.any(dim=-1)
        mouse_valid = frame_valid.any(dim=-1) & animal_mask.bool()
        scene_valid = mouse_valid.any(dim=-1) & time_valid[:, centre_index]

        torso_valid = valid[..., [3, 4, 5]]
        torso_center = _masked_mean(xy[..., [3, 4, 5], :], torso_valid, dim=3)
        all_center = _masked_mean(xy, valid, dim=3)
        has_torso = torso_valid.any(dim=-1)
        center = torch.where(has_torso[..., None], torso_center, all_center)
        # A stationary animal's estimated centre can move when one anchor
        # disappears.  Track the exact observed set used by the centre, not
        # only whether a torso estimate or fallback estimate was selected.
        torso_support = torch.zeros_like(valid)
        torso_support[..., [3, 4, 5]] = torso_valid
        center_support = torch.where(has_torso[..., None], torso_support, valid)
        stable_center = torch.zeros_like(frame_valid)
        stable_center[:, :, 1:] = (
            center_support[:, :, 1:] == center_support[:, :, :-1]
        ).all(dim=-1)
        local_pose = (xy - center[..., None, :]) * valid[..., None]
        local_velocity = _time_velocity(local_pose, valid, seconds)
        # Zero means unavailable here, not measured stillness.  Absolute
        # positions, pose coordinates, confidence and time remain unchanged.
        local_velocity = local_velocity * stable_center[..., None, None]
        pose_features = torch.cat((local_pose, local_velocity, confidence[..., None]), dim=-1)
        features = self.pose_projection(pose_features.to(self.pose_projection.weight.dtype))
        features = features * valid[..., None]
        for graph, temporal in zip(self.graph_blocks, self.temporal_blocks):
            features = temporal(graph(features, valid), valid)

        # This is the envelope of visible keypoints, not a detector's box.
        lower = torch.where(valid[..., None], xy, torch.full_like(xy, float("inf"))).amin(dim=3)
        upper = torch.where(valid[..., None], xy, torch.full_like(xy, -float("inf"))).amax(dim=3)
        lower = torch.where(frame_valid[..., None], lower, torch.zeros_like(lower))
        upper = torch.where(frame_valid[..., None], upper, torch.zeros_like(upper))
        center_velocity = _time_velocity(center, frame_valid, seconds) * stable_center[..., None]
        first = torch.where(time_valid, seconds, torch.full_like(seconds, float("inf"))).amin(dim=1)
        last = torch.where(time_valid, seconds, torch.full_like(seconds, -float("inf"))).amax(dim=1)
        duration = torch.where(time_valid.any(dim=1), last - first, torch.ones_like(first)).clamp_min(1e-3)
        relative = (seconds / duration[:, None])[:, None, :, None].expand(batch, animals, length, 1)
        log_duration = torch.log1p(duration)
        duration_feature = log_duration[:, None, None, None].expand(batch, animals, length, 1)
        mean_confidence = _masked_mean(confidence[..., None], valid, dim=3)
        frame_scene = torch.cat((lower, upper, center, relative, mean_confidence, duration_feature), dim=-1)
        frame_scene = frame_scene * frame_valid[..., None]
        elapsed = seconds[:, None, :, None].expand(batch, animals, length, 1)
        frame_geometry = torch.cat((center, center_velocity, elapsed), dim=-1) * frame_valid[..., None]
        tokens, token_mask, geometry, bins = self._tokens(features, valid, frame_scene, frame_geometry)
        tokens_per_mouse = tokens.shape[2]
        memory = tokens.reshape(batch, -1, self.config.dim)
        memory_mask = token_mask.reshape(batch, -1)
        flattened_geometry = geometry.reshape(batch, -1, 5)
        bias = self.geometry_bias(flattened_geometry) if self.geometry_bias is not None else None
        for layer in self.encoder:
            memory = layer(memory, memory_mask, bias)

        query_mask = scene_valid[:, None].expand(batch, self.config.num_queries)
        # Relative query time is zero: outputs describe the window's centre,
        # not a class label for every action occurring anywhere in the window.
        query_time_features = torch.stack((torch.zeros_like(log_duration), log_duration), dim=-1)
        query_condition = self.query_time(query_time_features.to(self.query_time.weight.dtype))
        queries = (self.queries[None].expand(batch, -1, -1) + query_condition[:, None]) * query_mask[..., None]
        queries = queries + self.query_attention(
            self.query_norm(queries), self.memory_norm(memory), query_mask, memory_mask,
        )
        queries = (queries + self.query_feedforward(queries)) * query_mask[..., None]

        contextual = memory.reshape(batch, animals, tokens_per_mouse, self.config.dim)
        temporal = contextual[:, :, 1:1 + bins]
        temporal_mask = token_mask[:, :, 1:1 + bins]
        temporal_seconds = geometry[:, :, 1:1 + bins, 4]
        # Smoothly select mouse representations near the query time, retaining
        # context for an animal briefly hidden at the central frame.
        scale = (duration / max(bins, 1)).clamp_min(1e-3)[:, None, None]
        central_weight = torch.exp(-temporal_seconds.abs() / scale) * temporal_mask
        central_weight = central_weight / central_weight.sum(dim=2, keepdim=True).clamp_min(1e-12)
        mouse_features = (temporal * central_weight[..., None]).sum(dim=2) * mouse_valid[..., None]
        member_logits = torch.einsum(
            "bqd,bnd->bqn", self.member_query(queries), self.member_mouse(mouse_features),
        ) * (self.config.dim ** -0.5)
        member_valid = query_mask[..., None] & mouse_valid[:, None]
        return {
            "presence_logits": self.presence_head(queries).squeeze(-1) * query_mask,
            "member_logits": member_logits * member_valid,
            "behavior_logits": self.behavior_head(queries) * query_mask[..., None],
            "query_mask": query_mask,
            "mouse_mask": mouse_valid,
        }


SkeleTRInspiredGroupModel = GroupBehaviorModel

__all__ = [
    "GroupModelConfig", "GroupBehaviorModel", "SkeleTRInspiredGroupModel",
    "KEYPOINT_NAMES", "MOUSE7_EDGES", "MOUSE7_PARTS",
]
