"""V3-SOTA multimodal visual encoders and linear-O(T) temporal behavior architectures."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .individual import _ChannelGroupNorm1d, _TemporalResidualBlock, _build_activation


def _drop_path(x: Tensor, drop_prob: float, training: bool) -> Tensor:
    if drop_prob <= 0.0 or not training:
        return x
    keep = 1.0 - float(drop_prob)
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep) / keep
    return x * mask


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, mult: float = 2.5, dropout: float = 0.1) -> None:
        super().__init__()
        inner = max(16, int(round(d_model * mult)))
        self.proj = nn.Linear(d_model, inner * 2)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(inner, d_model)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.proj(x).chunk(2, dim=-1)
        return self.out(self.drop(F.silu(a) * b))


def _apply_rope(x: Tensor, positions: Tensor) -> Tensor:
    """Apply rotary position embeddings to ``x`` of shape ``[B, H, T, D]``."""
    _, _, _, d = x.shape
    half = d // 2
    if half == 0:
        return x
    inv_freq = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / half
    )
    angles = positions.to(torch.float32)[..., None] * inv_freq[None, None, :]  # [B, T, half]
    cos = angles.cos().unsqueeze(1).to(x.dtype)
    sin = angles.sin().unsqueeze(1).to(x.dtype)
    x1, x2 = x[..., : 2 * half : 2], x[..., 1 : 2 * half : 2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    rot = torch.stack([y1, y2], dim=-1).flatten(-2)
    if 2 * half < d:
        return torch.cat([rot, x[..., 2 * half :]], dim=-1)
    return rot


class LocalWindowRoPEAttention(nn.Module):
    """Linear O(T*W) sliding-block self-attention with RoPE, padding-invariant & multi-hour safe."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        block_size: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.block_size = int(block_size)
        self.qkv = nn.Linear(self.d_model, self.d_model * 3)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = float(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """``x``: ``[M, T, D]``, ``mask``: ``[M, T]`` bool."""
        m, t, d = x.shape
        if t == 0 or m == 0:
            return x
        qkv = self.qkv(x).view(m, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [M, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(m, t)
        q = _apply_rope(q, pos)
        k = _apply_rope(k, pos)

        b = self.block_size
        if t <= 2 * b:
            # Safe global path within window budget; add self-valid fallback for fully masked rows
            eye_ok = torch.ones((t, t), device=x.device, dtype=torch.bool)
            key_ok = mask[:, None, None, :].expand(m, 1, t, t)
            # If a query frame is masked (~mask[m, t]), keep diagonal unmasked to avoid softmax(all -inf)=NaN
            diag = torch.eye(t, device=x.device, dtype=torch.bool)[None, None]
            attn_mask = (key_ok & eye_ok[None, None]) | diag
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=self.attn_drop if self.training else 0.0
            )
            out = out.transpose(1, 2).contiguous().view(m, t, d)
            return self.out_drop(self.proj(out)) * mask.unsqueeze(-1).to(out.dtype)

        pad_len = (b - (t % b)) % b
        t_pad = t + pad_len
        n_blk = t_pad // b
        if pad_len > 0:
            q_p = F.pad(q, (0, 0, 0, pad_len))
            k_p = F.pad(k, (0, 0, 0, pad_len))
            v_p = F.pad(v, (0, 0, 0, pad_len))
            m_p = F.pad(mask, (0, pad_len), value=False)
        else:
            q_p, k_p, v_p, m_p = q, k, v, mask

        # Query blocks reshaped to 4D [M*n_blk, H, b, Dh] for standard SDPA compatibility
        q_blk = (
            q_p.view(m, self.num_heads, n_blk, b, self.head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(m * n_blk, self.num_heads, b, self.head_dim)
        )
        # Key/Value padded by 1 block on each side -> unfold into 3*b windows
        k_pad_lr = F.pad(k_p, (0, 0, b, b))
        v_pad_lr = F.pad(v_p, (0, 0, b, b))
        m_pad_lr = F.pad(m_p, (b, b), value=False)

        k_win = (
            k_pad_lr.unfold(2, 3 * b, b)
            .permute(0, 2, 1, 4, 3)
            .reshape(m * n_blk, self.num_heads, 3 * b, self.head_dim)
        )
        v_win = (
            v_pad_lr.unfold(2, 3 * b, b)
            .permute(0, 2, 1, 4, 3)
            .reshape(m * n_blk, self.num_heads, 3 * b, self.head_dim)
        )
        m_win = m_pad_lr.unfold(1, 3 * b, b).reshape(m * n_blk, 1, 1, 3 * b)

        # Ensure query self-key inside center block (`b + j`) is unmasked when row is invalid to avoid NaNs
        center_eye = torch.zeros((b, 3 * b), device=x.device, dtype=torch.bool)
        center_eye[torch.arange(b, device=x.device), b + torch.arange(b, device=x.device)] = True
        attn_mask = m_win | center_eye[None, None, :, :]

        out = F.scaled_dot_product_attention(
            q_blk, k_win, v_win, attn_mask=attn_mask, dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.view(m, n_blk, self.num_heads, b, self.head_dim).permute(0, 2, 1, 3, 4)
        out = out.reshape(m, self.num_heads, t_pad, self.head_dim)[:, :, :t, :]
        out = out.transpose(1, 2).contiguous().view(m, t, d)
        return self.out_drop(self.proj(out)) * mask.unsqueeze(-1).to(out.dtype)


class _DepthwiseConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = _ChannelGroupNorm1d(1, d_model)
        self.pw1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.gn = _ChannelGroupNorm1d(min(8, d_model), d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        m_f = mask.unsqueeze(1).to(x.dtype)
        h = self.norm(x.transpose(1, 2)) * m_f
        a, b = self.pw1(h).chunk(2, dim=1)
        h = a * torch.sigmoid(b)
        h = h * m_f
        h = self.dw(h) * m_f
        h = F.silu(self.gn(h)) * m_f
        h = self.drop(self.pw2(h)) * m_f
        return h.transpose(1, 2)


class _ConformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        block_size: int = 64,
        kernel_size: int = 7,
        dropout: float = 0.15,
        drop_path: float = 0.15,
    ) -> None:
        super().__init__()
        self.dp = float(drop_path)
        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = SwiGLU(d_model, mult=2.0, dropout=dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = LocalWindowRoPEAttention(d_model, num_heads=num_heads, block_size=block_size, dropout=dropout)
        self.conv = _DepthwiseConvModule(d_model, kernel_size=kernel_size, dropout=dropout)
        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = SwiGLU(d_model, mult=2.0, dropout=dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        mf = mask.unsqueeze(-1).to(x.dtype)
        x = (x + _drop_path(0.5 * self.ff1(self.ff1_norm(x)), self.dp, self.training)) * mf
        x = (x + _drop_path(self.attn(self.attn_norm(x), mask), self.dp, self.training)) * mf
        x = (x + _drop_path(self.conv(x, mask), self.dp, self.training)) * mf
        x = (x + _drop_path(0.5 * self.ff2(self.ff2_norm(x)), self.dp, self.training)) * mf
        return self.final_norm(x) * mf


class GatedCrossModalFusion(nn.Module):
    """Independent LayerNorm stems + gated residual fusion + asymmetric modality dropout."""

    def __init__(
        self,
        pose_dim: int,
        vis_dim: int = 0,
        d_model: int = 128,
        dropout: float = 0.15,
        p_vis_drop: float = 0.15,
        p_pose_drop: float = 0.05,
    ) -> None:
        super().__init__()
        self.pose_dim = int(pose_dim)
        self.vis_dim = int(vis_dim)
        self.d_model = int(d_model)
        self.p_vis_drop = float(p_vis_drop)
        self.p_pose_drop = float(p_pose_drop)

        self.pose_stem = nn.Sequential(
            nn.LayerNorm(self.pose_dim),
            nn.Linear(self.pose_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if self.vis_dim > 0:
            self.vis_stem = nn.Sequential(
                nn.LayerNorm(self.vis_dim),
                nn.Linear(self.vis_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.vis_smooth = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=min(4, d_model))
            self.gate_proj = nn.Linear(d_model * 2, d_model)
        else:
            self.vis_stem = None

    def forward(
        self,
        pose: Tensor,
        mask: Tensor,
        vis_features: Tensor | None = None,
    ) -> Tensor:
        mf = mask.unsqueeze(-1).to(pose.dtype)
        h_pose = self.pose_stem(pose) * mf
        if self.vis_stem is None or vis_features is None:
            return h_pose

        h_vis = self.vis_stem(vis_features) * mf
        h_vis = self.vis_smooth(h_vis.transpose(1, 2)).transpose(1, 2) * mf
        if self.training:
            m_cnt = h_pose.shape[0]
            if self.p_vis_drop > 0.0:
                keep_v = (torch.rand((m_cnt, 1, 1), device=h_pose.device) >= self.p_vis_drop).to(h_pose.dtype)
                h_vis = h_vis * keep_v
            if self.p_pose_drop > 0.0:
                keep_p = (torch.rand((m_cnt, 1, 1), device=h_pose.device) >= self.p_pose_drop).to(h_pose.dtype)
                h_pose = h_pose * keep_p
        gate = torch.sigmoid(self.gate_proj(torch.cat([h_pose, h_vis], dim=-1)))
        return (h_pose + gate * h_vis) * mf


class DecoupledIndividualHead(nn.Module):
    """Behavior-decoupled output adapters for grooming vs rear_climb + 10-class & 3-way aux heads."""

    def __init__(self, d_model: int, num_classes: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        half = max(32, d_model // 2)
        self.task_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, half),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(half, 1),
                )
                for _ in range(num_classes)
            ]
        )
        self.aux10_head = nn.Linear(d_model, 10)
        self.aux3_head = nn.Linear(d_model, 3)

    def forward(self, h: Tensor) -> dict[str, Tensor]:
        logits = torch.cat([head(h) for head in self.task_heads], dim=-1)
        return {
            "logits": logits,
            "aux10_logits": self.aux10_head(h),
            "aux3_logits": self.aux3_head(h),
        }


class _BaseV3TemporalModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        *,
        vis_dim: int = 0,
        d_model: int = 128,
        dropout: float = 0.2,
        p_vis_drop: float = 0.15,
        p_pose_drop: float = 0.05,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.vis_dim = int(vis_dim)
        self.num_classes = int(num_classes)
        self.d_model = int(d_model)
        self.fusion = GatedCrossModalFusion(
            input_dim,
            vis_dim=vis_dim,
            d_model=d_model,
            dropout=dropout,
            p_vis_drop=p_vis_drop,
            p_pose_drop=p_pose_drop,
        )
        self.head = DecoupledIndividualHead(d_model, num_classes=num_classes, dropout=dropout)

    def _flatten(
        self,
        features: Tensor,
        observation_mask: Tensor,
        vis_features: Tensor | None,
    ) -> tuple[Tensor, Tensor | None, Tensor, tuple[int, ...]]:
        if features.ndim not in (3, 4):
            raise ValueError("features must be [B,N,T,D] or [N,T,D]")
        has_batch = features.ndim == 4
        if has_batch:
            b, n, t, _ = features.shape
            flat_p = features.reshape(b * n, t, -1)
            flat_m = observation_mask.reshape(b * n, t).bool()
            flat_v = vis_features.reshape(b * n, t, -1) if vis_features is not None else None
            shape = (b, n, t)
        else:
            n, t, _ = features.shape
            flat_p = features
            flat_m = observation_mask.bool()
            flat_v = vis_features
            shape = (n, t)
        return flat_p, flat_v, flat_m, shape

    def _restore(self, out_dict: dict[str, Tensor], mask: Tensor, shape: tuple[int, ...]) -> dict[str, Tensor]:
        mf = mask.unsqueeze(-1)
        restored: dict[str, Tensor] = {}
        for k, v in out_dict.items():
            if v is None:
                continue
            masked = v.masked_fill(~mf, 0.0) if v.ndim == 3 else v
            restored[k] = masked.reshape(*shape, -1) if v.ndim == 3 else masked.reshape(*shape, v.shape[-1])
        return restored


class LocalConformerV3(_BaseV3TemporalModel):
    def __init__(
        self,
        input_dim: int,
        num_classes: int = 2,
        *,
        vis_dim: int = 0,
        d_model: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        block_size: int = 64,
        kernel_size: int = 7,
        dropout: float = 0.2,
        drop_path: float = 0.15,
        p_vis_drop: float = 0.15,
        p_pose_drop: float = 0.05,
    ) -> None:
        super().__init__(
            input_dim,
            num_classes,
            vis_dim=vis_dim,
            d_model=d_model,
            dropout=dropout,
            p_vis_drop=p_vis_drop,
            p_pose_drop=p_pose_drop,
        )
        self.blocks = nn.ModuleList(
            [
                _ConformerBlock(
                    d_model,
                    num_heads=num_heads,
                    block_size=block_size,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    drop_path=drop_path * (i + 1) / max(1, num_layers),
                )
                for i in range(num_layers)
            ]
        )

    def forward(
        self,
        features: Tensor,
        observation_mask: Tensor,
        vis_features: Tensor | None = None,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        fp, fv, mask, shape = self._flatten(features, observation_mask, vis_features)
        m_cnt, t, _ = fp.shape
        active = mask.any(dim=1).nonzero(as_tuple=False).flatten()
        hidden = fp.new_zeros((m_cnt, t, self.d_model))
        if active.numel() > 0:
            am = mask.index_select(0, active)
            fv_a = fv.index_select(0, active) if fv is not None else None
            h = self.fusion(fp.index_select(0, active), am, fv_a)
            for blk in self.blocks:
                h = blk(h, am)
            hidden[active] = h.to(hidden.dtype)
        heads = self.head(hidden)
        heads["hidden"] = hidden
        restored = self._restore(heads, mask, shape)
        return restored if return_aux else restored["logits"]


class MSTCN2StageV3(_BaseV3TemporalModel):
    """Two-stage MS-TCN++ style residual dilated refinement network with deep supervision."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 2,
        *,
        vis_dim: int = 0,
        d_model: int = 128,
        dilations_stage1: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        dilations_stage2: tuple[int, ...] = (1, 2, 4, 8, 16),
        kernel_size: int = 3,
        dropout: float = 0.2,
        p_vis_drop: float = 0.15,
        p_pose_drop: float = 0.05,
    ) -> None:
        super().__init__(
            input_dim,
            num_classes,
            vis_dim=vis_dim,
            d_model=d_model,
            dropout=dropout,
            p_vis_drop=p_vis_drop,
            p_pose_drop=p_pose_drop,
        )
        self.stage1_blocks = nn.ModuleList(
            [
                _TemporalResidualBlock(
                    d_model,
                    d_model,
                    kernel_size=kernel_size,
                    dilation=int(d),
                    dropout=dropout,
                    norm="group",
                    activation="gelu",
                )
                for d in dilations_stage1
            ]
        )
        self.stage1_head = DecoupledIndividualHead(d_model, num_classes=num_classes, dropout=dropout)
        self.stage2_in = nn.Conv1d(num_classes + d_model, d_model, kernel_size=1)
        self.stage2_blocks = nn.ModuleList(
            [
                _TemporalResidualBlock(
                    d_model,
                    d_model,
                    kernel_size=kernel_size,
                    dilation=int(d),
                    dropout=dropout,
                    norm="group",
                    activation="gelu",
                )
                for d in dilations_stage2
            ]
        )

    def forward(
        self,
        features: Tensor,
        observation_mask: Tensor,
        vis_features: Tensor | None = None,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        fp, fv, mask, shape = self._flatten(features, observation_mask, vis_features)
        m_cnt, t, _ = fp.shape
        active = mask.any(dim=1).nonzero(as_tuple=False).flatten()
        hidden1 = fp.new_zeros((m_cnt, t, self.d_model))
        hidden2 = fp.new_zeros((m_cnt, t, self.d_model))
        if active.numel() > 0:
            am = mask.index_select(0, active)
            am_b = am.unsqueeze(1)
            am_f = am_b.to(fp.dtype)
            fv_a = fv.index_select(0, active) if fv is not None else None
            h0 = self.fusion(fp.index_select(0, active), am, fv_a)
            x1 = h0.transpose(1, 2) * am_f
            for blk in self.stage1_blocks:
                x1 = blk(x1, am_b)
            h1 = x1.transpose(1, 2)
            hidden1[active] = h1.to(hidden1.dtype)
            s1_out = self.stage1_head(h1)
            s1_prob = s1_out["logits"].sigmoid() * am.unsqueeze(-1).to(h1.dtype)
            x2_in = torch.cat([s1_prob, h1 * 0.25], dim=-1).transpose(1, 2) * am_f
            x2 = F.gelu(self.stage2_in(x2_in)) * am_f
            for blk in self.stage2_blocks:
                x2 = blk(x2, am_b)
            hidden2[active] = (x2.transpose(1, 2)).to(hidden2.dtype)
        else:
            s1_out = self.stage1_head(hidden1)

        out2 = self.head(hidden2)
        s1_full = self.stage1_head(hidden1)
        out2["stage1_logits"] = s1_full["logits"]
        out2["hidden"] = hidden2
        restored = self._restore(out2, mask, shape)
        return restored if return_aux else restored["logits"]


class _SEBlock1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        mf = mask.unsqueeze(1).to(x.dtype)
        cnt = mf.sum(dim=2).clamp_min(1.0)
        pooled = (x * mf).sum(dim=2) / cnt
        scale = self.fc(pooled).unsqueeze(2)
        return x * scale * mf


class BiGRUConvV3(_BaseV3TemporalModel):
    """Multi-scale conv + SE + 2-layer packed BiGRU preserving cross-resolution robustness."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 2,
        *,
        vis_dim: int = 0,
        d_model: int = 128,
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.25,
        p_vis_drop: float = 0.15,
        p_pose_drop: float = 0.05,
    ) -> None:
        super().__init__(
            input_dim,
            num_classes,
            vis_dim=vis_dim,
            d_model=d_model,
            dropout=dropout,
            p_vis_drop=p_vis_drop,
            p_pose_drop=p_pose_drop,
        )
        half = d_model // 2
        self.conv3 = nn.Conv1d(d_model, half, kernel_size=3, padding=1, groups=min(4, half))
        self.conv7 = nn.Conv1d(d_model, d_model - half, kernel_size=7, padding=3, groups=min(4, d_model - half))
        self.conv_norm = _ChannelGroupNorm1d(min(8, d_model), d_model)
        self.se = _SEBlock1d(d_model)
        self.gru = nn.GRU(
            d_model,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        features: Tensor,
        observation_mask: Tensor,
        vis_features: Tensor | None = None,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        fp, fv, mask, shape = self._flatten(features, observation_mask, vis_features)
        m_cnt, t, _ = fp.shape
        active = mask.any(dim=1).nonzero(as_tuple=False).flatten()
        hidden = fp.new_zeros((m_cnt, t, self.d_model))
        if active.numel() > 0:
            am = mask.index_select(0, active)
            am_f = am.unsqueeze(1).to(fp.dtype)
            fv_a = fv.index_select(0, active) if fv is not None else None
            h0 = self.fusion(fp.index_select(0, active), am, fv_a)
            xc = h0.transpose(1, 2) * am_f
            ms = torch.cat([self.conv3(xc), self.conv7(xc)], dim=1) * am_f
            ms = F.gelu(self.conv_norm(ms)) * am_f
            ms = self.se(ms, am)
            h_in = (h0 + ms.transpose(1, 2)) * am.unsqueeze(-1).to(h0.dtype)

            lengths = (
                am.long() * torch.arange(1, t + 1, device=am.device).unsqueeze(0)
            ).amax(dim=1).clamp_min(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                h_in.float(), lengths, batch_first=True, enforce_sorted=False
            )
            gru_out, _ = self.gru(packed)
            unpacked, _ = nn.utils.rnn.pad_packed_sequence(
                gru_out, batch_first=True, total_length=t
            )
            h_final = (h_in + self.out_proj(unpacked.to(h0.dtype))) * am.unsqueeze(-1).to(h0.dtype)
            hidden[active] = h_final.to(hidden.dtype)
        heads = self.head(hidden)
        heads["hidden"] = hidden
        restored = self._restore(heads, mask, shape)
        return restored if return_aux else restored["logits"]


def pool_dinov2_zone_tokens(
    patch_tokens: Tensor,
    cls_token: Tensor,
    target_mask: Tensor,
) -> Tensor:
    """Pool frozen DINOv2 spatial patch tokens into ``[cls, mask_weighted, head_top, body_center]`` = ``4*D``.

    ``patch_tokens``: ``[K, Hp*Wp, D]`` (or ``[K, Hp, Wp, D]``)
    ``cls_token``: ``[K, D]``
    ``target_mask``: ``[K, 1, H_img, W_img]`` in ``[0, 1]``
    """
    k_cnt = cls_token.shape[0]
    d = cls_token.shape[-1]
    if patch_tokens.ndim == 3:
        n_p = patch_tokens.shape[1]
        side = int(round(math.sqrt(n_p)))
        if side * side != n_p:
            raise ValueError(f"Expected square patch grid, got {n_p}")
        grid = patch_tokens.view(k_cnt, side, side, d).permute(0, 3, 1, 2)  # [K, D, S, S]
    else:
        grid = patch_tokens.permute(0, 3, 1, 2)
        side = grid.shape[-1]

    m_ds = F.adaptive_avg_pool2d(target_mask.to(grid.dtype), (side, side))  # [K, 1, S, S]
    w_mask = m_ds.clamp_min(1e-4)
    w_mask = w_mask / w_mask.sum(dim=(-2, -1), keepdim=True)
    mask_pool = (grid * w_mask).sum(dim=(-2, -1))

    # Top ~40% rows cover head/forepaws/wall interface after head-up normalization
    top_rows = max(1, (side * 2) // 5)
    head_w = m_ds[:, :, :top_rows, :].clamp_min(1e-4)
    head_w = head_w / head_w.sum(dim=(-2, -1), keepdim=True)
    head_pool = (grid[:, :, :top_rows, :] * head_w).sum(dim=(-2, -1))

    # Middle-lower rows cover torso/hips
    body_w = m_ds[:, :, top_rows:, :].clamp_min(1e-4)
    body_w = body_w / body_w.sum(dim=(-2, -1), keepdim=True)
    body_pool = (grid[:, :, top_rows:, :] * body_w).sum(dim=(-2, -1))

    return torch.cat([cls_token, mask_pool, head_pool, body_pool], dim=-1)


class TrainableDiffConvStem(nn.Module):
    """Lightweight trainable 3-ch temporal-diff + target-mask micro-motion encoder."""

    def __init__(self, out_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(128, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, diff_and_mask: Tensor) -> Tensor:
        """``diff_and_mask``: ``[K, 3, H, W]`` (``[diff_prev, diff_next, target_mask]``)."""
        feat = self.net(diff_and_mask)  # [K, 64, h', w']
        h_mid = max(1, feat.shape[-2] // 2)
        top_pool = feat[:, :, :h_mid, :].mean(dim=(-2, -1))
        glb_pool = feat.mean(dim=(-2, -1))
        return self.proj(torch.cat([top_pool, glb_pool], dim=-1))


class DINOv2MaskDiffEncoder(nn.Module):
    """Candidate A: Frozen DINOv2-Small-Reg4 zone-pooled tokens + trainable diff-conv stem."""

    def __init__(
        self,
        dinov2_backbone: nn.Module | None = None,
        dino_dim: int = 384,
        diff_out_dim: int = 64,
        out_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.backbone = dinov2_backbone
        if self.backbone is not None:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()
        self.dino_proj = nn.Sequential(
            nn.LayerNorm(dino_dim * 4),
            nn.Linear(dino_dim * 4, out_dim - diff_out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.diff_stem = TrainableDiffConvStem(out_dim=diff_out_dim, dropout=dropout)

    @torch.no_grad()
    def extract_dino_pooled(self, gray_norm: Tensor, target_mask: Tensor) -> Tensor:
        if self.backbone is None:
            raise RuntimeError("DINOv2 backbone not attached")
        self.backbone.eval()
        # Standardize normalized grayscale to ImageNet-friendly [0,1]->mean/std scale
        img3 = (gray_norm.clamp(-3.0, 3.0) * 0.22 + 0.45).clamp(0.0, 1.0).repeat(1, 3, 1, 1)
        mean = img3.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = img3.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        inp = (img3 - mean) / std
        feats = self.backbone.forward_features(inp)
        if isinstance(feats, dict):
            cls_tok = feats["x_norm_clstoken"]
            patch_tok = feats["x_norm_patchtokens"]
        else:
            n_patches = (inp.shape[-2] // 14) * (inp.shape[-1] // 14)
            cls_tok = feats[:, 0]
            patch_tok = feats[:, -n_patches:]
        return pool_dinov2_zone_tokens(patch_tok, cls_tok, target_mask)

    def encode_from_cached(self, dino_pooled: Tensor, diff_and_mask: Tensor) -> Tensor:
        d_feat = self.dino_proj(dino_pooled)
        m_feat = self.diff_stem(diff_and_mask)
        return torch.cat([d_feat, m_feat], dim=-1)

    def forward(self, roi_4ch: Tensor) -> Tensor:
        dino_pooled = self.extract_dino_pooled(roi_4ch[:, 0:1], roi_4ch[:, 3:4])
        return self.encode_from_cached(dino_pooled, roi_4ch[:, 1:4])


class _LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = float(alpha) / float(r)
        self.lora_a = nn.Linear(base.in_features, r, bias=False)
        self.lora_b = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


class ConvNeXtLoRAEncoder(nn.Module):
    """Candidate B: ConvNeXt-Tiny / ConvNeXtV2-Tiny adapted to 4-ch ROI with Stages 3-4 LoRA."""

    def __init__(
        self,
        out_dim: int = 128,
        lora_r: int = 8,
        pretrained: bool = True,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        net = convnext_tiny(weights=weights)
        # Adapt first 3-ch conv stem -> 4-ch ([gray_t, diff_prev, diff_next, target_mask])
        old_conv = net.features[0][0]
        new_conv = nn.Conv2d(
            4,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight[:, 0:1].copy_(old_conv.weight.mean(dim=1, keepdim=True))
            nn.init.normal_(new_conv.weight[:, 1:4], std=0.02)
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        net.features[0][0] = new_conv

        for p in net.parameters():
            p.requires_grad_(False)
        # Unfreeze adapted stem
        for p in net.features[0].parameters():
            p.requires_grad_(True)
        # Inject LoRA on ConvNeXt Stages 3 & 4 pointwise Linear layers
        for stage_idx in (5, 7):
            stage = net.features[stage_idx]
            for block in stage:
                if hasattr(block, "block") and isinstance(block.block, nn.Sequential):
                    for bi, sub in enumerate(block.block):
                        if isinstance(sub, nn.Linear):
                            block.block[bi] = _LoRALinear(sub, r=lora_r)

        self.features = net.features
        self.proj = nn.Sequential(
            nn.LayerNorm(768 * 2),
            nn.Linear(768 * 2, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, roi_4ch: Tensor) -> Tensor:
        feat = self.features(roi_4ch)  # [K, 768, H', W']
        h_mid = max(1, feat.shape[-2] // 2)
        head_pool = feat[:, :, :h_mid, :].mean(dim=(-2, -1))
        glb_pool = feat.mean(dim=(-2, -1))
        return self.proj(torch.cat([head_pool, glb_pool], dim=-1))


def build_v3_model(name: str, input_dim: int, num_classes: int = 2, **kwargs: Any) -> nn.Module:
    constructors = {
        "local_conformer_v3": LocalConformerV3,
        "mstcn2_v3": MSTCN2StageV3,
        "bigru_conv_v3": BiGRUConvV3,
    }
    key = str(name).strip().lower()
    if key not in constructors:
        raise ValueError(f"Unknown V3 temporal model {name!r}; expected one of {list(constructors)}")
    return constructors[key](input_dim, num_classes, **kwargs)
