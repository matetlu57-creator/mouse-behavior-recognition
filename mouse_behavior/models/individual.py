"""Small individual-behavior models with one shared model for every mouse.

All public models accept ``features[B, N, T, F]`` and a boolean
``observation_mask[B, N, T]``. They return raw ``logits[B, N, T, K]``.
The caller chooses which annotated time points contribute to the loss; for an
offline center-window experiment, supervise the center time point only.

Missing time points remain on the time axis. Their features and returned logits
are zeroed. A zero logit is *not* a negative label: callers must also apply the
observation and annotation masks when calculating losses or exporting labels.
This module does not invent confidence scores or download pretrained weights.

The multiscale TCN is an architecture candidate, not a claim of improvement.
Its input features are exactly the same as the plain TCN's input features.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


__all__ = [
    "IndividualTCN",
    "MultiScaleIndividualTCN",
    "IndividualBiLSTM",
    "IndividualTransformer",
    "build_individual_model",
]


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    return value


def _dropout_probability(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("dropout must be a number in [0, 1).")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value < 1.0:
        raise ValueError("dropout must be a finite number in [0, 1).")
    return value


class _IndividualModel(nn.Module):
    """Validate the common interface and flatten mice into the batch axis."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.input_dim = _positive_int("input_dim", input_dim)
        self.num_classes = _positive_int("num_classes", num_classes)

    def _prepare(
        self, features: Tensor, observation_mask: Tensor
    ) -> tuple[Tensor, Tensor, tuple[int, int, int]]:
        if not isinstance(features, Tensor) or not isinstance(observation_mask, Tensor):
            raise TypeError("features and observation_mask must be torch tensors.")
        if features.ndim != 4:
            raise ValueError("features must have shape [batch, mice, time, features].")
        if not features.is_floating_point():
            raise TypeError("features must use a floating-point dtype.")
        batch, mice, time, channels = features.shape
        if min(batch, mice, time) < 1:
            raise ValueError("batch, mice, and time dimensions must all be nonempty.")
        if channels != self.input_dim:
            raise ValueError(
                f"Expected input_dim={self.input_dim}, received {channels} features."
            )
        if tuple(observation_mask.shape) != (batch, mice, time):
            raise ValueError("observation_mask must match features.shape[:3].")
        if observation_mask.dtype != torch.bool:
            raise TypeError("observation_mask must have dtype torch.bool.")
        if observation_mask.device != features.device:
            raise ValueError("features and observation_mask must be on the same device.")

        # torch.where, rather than multiplication, also removes NaNs at wholly
        # unobserved time points. Nonfinite values at observed points are errors.
        clean = torch.where(observation_mask.unsqueeze(-1), features, 0.0)
        if not bool(torch.isfinite(clean).all().item()):
            raise ValueError("Observed feature values must be finite; repair them upstream.")
        return (
            clean.reshape(batch * mice, time, channels),
            observation_mask.reshape(batch * mice, time),
            (batch, mice, time),
        )

    def _finish(
        self, logits: Tensor, mask: Tensor, shape: tuple[int, int, int]
    ) -> Tensor:
        batch, mice, time = shape
        logits = logits.masked_fill(~mask.unsqueeze(-1), 0.0)
        return logits.reshape(batch, mice, time, self.num_classes)


def _build_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation {name!r}; choose 'relu' or 'gelu'.")


class _ChannelGroupNorm1d(nn.Module):
    """Per-frame channel group norm over ``[B, C, T]`` with zero cross-time leakage."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))

    def forward(self, x: Tensor) -> Tensor:
        b, c, t = x.shape
        g = self.num_groups
        xg = x.view(b, g, c // g, t)
        mean = xg.mean(dim=2, keepdim=True)
        var = xg.var(dim=2, unbiased=False, keepdim=True)
        xn = ((xg - mean) * torch.rsqrt(var + self.eps)).view(b, c, t)
        return xn * self.weight + self.bias


class _TemporalResidualBlock(nn.Module):
    """Two symmetric dilated convolutions without changing time resolution."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
        *,
        norm: str = "none",
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if norm not in {"none", "group"}:
            raise ValueError(f"Unsupported norm {norm!r}; choose 'none' or 'group'.")
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(
            input_dim, hidden_dim, kernel_size, padding=padding, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size, padding=padding, dilation=dilation
        )
        if norm == "group":
            groups = min(8, hidden_dim)
            if hidden_dim % groups != 0:
                groups = 1
            self.norm1: nn.Module | None = _ChannelGroupNorm1d(groups, hidden_dim)
            self.norm2: nn.Module | None = _ChannelGroupNorm1d(groups, hidden_dim)
        else:
            self.norm1 = None
            self.norm2 = None
        self.residual = (
            nn.Identity()
            if input_dim == hidden_dim
            else nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
        )
        self.activation = _build_activation(activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: Tensor, mask: Tensor) -> Tensor:
        # Mask after each convolution, not just the input. Otherwise bias terms
        # at padded frames can leak into observed neighbors in the next layer.
        hidden = self.conv1(features)
        if self.norm1 is not None:
            hidden = self.norm1(hidden.masked_fill(~mask, 0.0))
        hidden = self.dropout(self.activation(hidden))
        hidden = hidden.masked_fill(~mask, 0.0)
        hidden = self.conv2(hidden)
        if self.norm2 is not None:
            hidden = self.norm2(hidden.masked_fill(~mask, 0.0))
        hidden = self.dropout(self.activation(hidden))
        hidden = hidden.masked_fill(~mask, 0.0)
        hidden = self.activation(hidden + self.residual(features))
        return hidden.masked_fill(~mask, 0.0)


class _TCNModel(_IndividualModel):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        *,
        hidden_dim: int,
        dropout: float,
        kernel_size: int,
        dilations: Sequence[int],
        multiscale: bool,
        norm: str = "none",
        activation: str = "relu",
        use_mlp_head: bool = False,
    ) -> None:
        super().__init__(input_dim, num_classes)
        hidden_dim = _positive_int("hidden_dim", hidden_dim)
        kernel_size = _positive_int("kernel_size", kernel_size)
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd for symmetric same-length padding.")
        dropout = _dropout_probability(dropout)
        self.dilations = tuple(_positive_int("dilation", value) for value in dilations)
        if not self.dilations:
            raise ValueError("dilations must contain at least one positive integer.")
        self.kernel_size = kernel_size
        self.multiscale = multiscale
        self.use_mlp_head = bool(use_mlp_head)
        self.blocks = nn.ModuleList(
            _TemporalResidualBlock(
                self.input_dim if index == 0 else hidden_dim,
                hidden_dim,
                kernel_size,
                dilation,
                dropout,
                norm=norm,
                activation=activation,
            )
            for index, dilation in enumerate(self.dilations)
        )
        head_dim = hidden_dim * (len(self.blocks) if multiscale else 1)
        if self.use_mlp_head:
            self.head_proj: nn.Module | None = nn.Conv1d(head_dim, hidden_dim, kernel_size=1)
            groups = min(8, hidden_dim)
            if hidden_dim % groups != 0:
                groups = 1
            self.head_norm: nn.Module | None = (
                _ChannelGroupNorm1d(groups, hidden_dim) if norm == "group" else None
            )
            self.head_act: nn.Module | None = _build_activation(activation)
            self.head_drop: nn.Module | None = nn.Dropout(dropout)
            self.output_head = nn.Conv1d(hidden_dim, self.num_classes, kernel_size=1)
        else:
            self.head_proj = None
            self.head_norm = None
            self.head_act = None
            self.head_drop = None
            self.output_head = nn.Conv1d(head_dim, self.num_classes, kernel_size=1)

    @property
    def receptive_field(self) -> int:
        """Number of input samples in the largest theoretical receptive field."""
        return 1 + 2 * (self.kernel_size - 1) * sum(self.dilations)

    def forward(self, features: Tensor, observation_mask: Tensor) -> Tensor:
        flat, mask, shape = self._prepare(features, observation_mask)
        hidden = flat.transpose(1, 2)
        convolution_mask = mask.unsqueeze(1)
        scale_outputs = []
        for block in self.blocks:
            hidden = block(hidden, convolution_mask)
            if self.multiscale:
                scale_outputs.append(hidden)
        if self.multiscale:
            hidden = torch.cat(scale_outputs, dim=1)
        if self.head_proj is not None:
            hidden = self.head_proj(hidden).masked_fill(~convolution_mask, 0.0)
            if self.head_norm is not None:
                hidden = self.head_norm(hidden)
            assert self.head_act is not None and self.head_drop is not None
            hidden = self.head_drop(self.head_act(hidden)).masked_fill(~convolution_mask, 0.0)
        logits = self.output_head(hidden).transpose(1, 2)
        return self._finish(logits, mask, shape)


class IndividualTCN(_TCNModel):
    """Plain offline TCN baseline using the final residual block's features.

    Defaults: four blocks, two convolutions per block, kernel 3, dilations
    1/2/4/8, width 64, and dropout 0.1. The receptive field is 61 samples,
    spanning 2 seconds only when the actual sampling frequency is 30 Hz.
    Symmetric padding uses future context; this is not a causal live model.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        kernel_size: int = 3,
        dilations: Sequence[int] = (1, 2, 4, 8),
        norm: str = "none",
        activation: str = "relu",
        use_mlp_head: bool = False,
    ) -> None:
        super().__init__(
            input_dim,
            num_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            kernel_size=kernel_size,
            dilations=dilations,
            multiscale=False,
            norm=norm,
            activation=activation,
            use_mlp_head=use_mlp_head,
        )


class MultiScaleIndividualTCN(_TCNModel):
    """TCN candidate concatenating all residual-block outputs before the head.

    It uses the same inputs and residual blocks as IndividualTCN. With the
    defaults, the head receives features with 5/13/29/61-sample receptive
    fields. Whether this helps must be measured on held-out mouse data.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        kernel_size: int = 3,
        dilations: Sequence[int] = (1, 2, 4, 8),
        norm: str = "none",
        activation: str = "relu",
        use_mlp_head: bool = False,
    ) -> None:
        super().__init__(
            input_dim,
            num_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            kernel_size=kernel_size,
            dilations=dilations,
            multiscale=True,
            norm=norm,
            activation=activation,
            use_mlp_head=use_mlp_head,
        )


def _observed_bounds(mask: Tensor) -> tuple[Tensor, Tensor]:
    """Return first/last observed indices; every row must have an observation."""
    first = mask.to(torch.int64).argmax(dim=1)
    last = mask.shape[1] - 1 - mask.flip(1).to(torch.int64).argmax(dim=1)
    return first, last


class IndividualBiLSTM(_IndividualModel):
    """Offline BiLSTM baseline retaining interior missing time steps.

    Only leading/trailing padding is trimmed before packing. Lengths are the
    span from first to last observation, never the count of observed frames;
    an interior gap therefore does not move later observations backward in
    time. Defaults are two layers and 48 hidden units per direction.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 48,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(input_dim, num_classes)
        self.hidden_dim = _positive_int("hidden_dim", hidden_dim)
        num_layers = _positive_int("num_layers", num_layers)
        dropout = _dropout_probability(dropout)
        self.recurrent = nn.LSTM(
            self.input_dim,
            self.hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_head = nn.Linear(2 * self.hidden_dim, self.num_classes)

    def forward(self, features: Tensor, observation_mask: Tensor) -> Tensor:
        flat, mask, shape = self._prepare(features, observation_mask)
        tracklets, time, channels = flat.shape
        active = mask.any(dim=1).nonzero(as_tuple=False).flatten()
        if active.numel() == 0:
            hidden = flat.new_zeros(tracklets, time, 2 * self.hidden_dim)
            return self._finish(self.output_head(hidden), mask, shape)

        active_features = flat.index_select(0, active)
        first, last = _observed_bounds(mask.index_select(0, active))
        lengths = last - first + 1
        offsets = torch.arange(int(lengths.max().item()), device=flat.device)
        positions = first.unsqueeze(1) + offsets.unsqueeze(0)
        in_span = offsets.unsqueeze(0) < lengths.unsqueeze(1)
        gather_indices = positions.clamp(max=time - 1).unsqueeze(-1)
        trimmed = active_features.gather(1, gather_indices.expand(-1, -1, channels))
        trimmed = trimmed.masked_fill(~in_span.unsqueeze(-1), 0.0)

        # Packing removes only external padding. Interior missing frames are
        # still represented by their zero feature vector and consume a step.
        packed = pack_padded_sequence(
            trimmed, lengths.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        packed_hidden, _ = self.recurrent(packed)
        encoded, _ = pad_packed_sequence(
            packed_hidden, batch_first=True, total_length=trimmed.shape[1]
        )
        hidden = encoded.new_zeros(tracklets, time, 2 * self.hidden_dim)
        rows = active.unsqueeze(1).expand_as(positions)
        hidden[rows[in_span], positions[in_span]] = encoded[in_span]
        return self._finish(self.output_head(hidden), mask, shape)


class IndividualTransformer(_IndividualModel):
    """Small offline temporal Transformer with explicit missing-key masking.

    Each mouse is encoded separately with shared parameters. Sinusoidal time
    positions retain interior gaps and start at the first observed frame, so
    adding external masked padding does not shift the observed positions.
    Entirely unobserved tracklets bypass attention to avoid all-masked rows.
    Defaults are width 64, four attention heads, and two encoder layers.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        feedforward_dim: int | None = None,
    ) -> None:
        super().__init__(input_dim, num_classes)
        self.hidden_dim = _positive_int("hidden_dim", hidden_dim)
        num_heads = _positive_int("num_heads", num_heads)
        num_layers = _positive_int("num_layers", num_layers)
        dropout = _dropout_probability(dropout)
        if self.hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        feedforward_dim = _positive_int(
            "feedforward_dim",
            2 * self.hidden_dim if feedforward_dim is None else feedforward_dim,
        )
        self.input_projection = nn.Linear(self.input_dim, self.hidden_dim)
        self.input_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(self.hidden_dim),
            enable_nested_tensor=False,
        )
        frequencies = torch.exp(
            torch.arange(0, self.hidden_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / self.hidden_dim)
        )
        self.register_buffer("position_frequencies", frequencies, persistent=False)
        self.output_head = nn.Linear(self.hidden_dim, self.num_classes)

    def _position_encoding(self, mask: Tensor, dtype: torch.dtype) -> Tensor:
        first, _ = _observed_bounds(mask)
        positions = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
        positions = (positions - first.unsqueeze(1)).clamp_min(0).to(torch.float32)
        angles = positions.unsqueeze(-1) * self.position_frequencies.float()
        encoding = torch.zeros(
            mask.shape[0], mask.shape[1], self.hidden_dim,
            device=mask.device, dtype=torch.float32,
        )
        encoding[..., 0::2] = torch.sin(angles)
        encoding[..., 1::2] = torch.cos(angles[..., : self.hidden_dim // 2])
        return encoding.to(dtype=dtype)

    def forward(self, features: Tensor, observation_mask: Tensor) -> Tensor:
        flat, mask, shape = self._prepare(features, observation_mask)
        tracklets, time, _ = flat.shape
        active = mask.any(dim=1).nonzero(as_tuple=False).flatten()
        if active.numel() == 0:
            hidden = flat.new_zeros(tracklets, time, self.hidden_dim)
            return self._finish(self.output_head(hidden), mask, shape)

        active_mask = mask.index_select(0, active)
        projected = self.input_projection(flat.index_select(0, active))
        projected = projected + self._position_encoding(active_mask, projected.dtype)
        projected = self.input_dropout(projected)
        projected = projected.masked_fill(~active_mask.unsqueeze(-1), 0.0)
        encoded = self.encoder(projected, src_key_padding_mask=~active_mask)
        hidden = encoded.new_zeros(tracklets, time, self.hidden_dim)
        hidden[active] = encoded
        return self._finish(self.output_head(hidden), mask, shape)


def build_individual_model(
    name: str, input_dim: int, num_classes: int, **kwargs: object
) -> nn.Module:
    """Build ``tcn``, ``multiscale_tcn``, ``bilstm``, or ``transformer``.

    Extra keyword arguments are passed to the selected constructor. Keep the
    feature list and supervision windows identical when comparing models.
    """
    constructors = {
        "tcn": IndividualTCN,
        "multiscale_tcn": MultiScaleIndividualTCN,
        "bilstm": IndividualBiLSTM,
        "transformer": IndividualTransformer,
    }
    if not isinstance(name, str):
        raise TypeError("name must be a model-name string.")
    normalized_name = name.strip().lower()
    if normalized_name not in constructors:
        choices = ", ".join(constructors)
        raise ValueError(f"Unknown individual model {name!r}; choose one of: {choices}.")
    return constructors[normalized_name](input_dim, num_classes, **kwargs)
