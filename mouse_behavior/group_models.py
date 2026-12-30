"""Group behavior benchmark models: STHyperGraphTransformer, MSTCNHyperPool, and SkeleTRLongWindow."""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .group_features import EDGE_FEAT_DIM, HYPER_FEAT_DIM, NODE_FEAT_DIM


def _masked_mean(values: Tensor, mask: Tensor, dim: int, keepdim: bool = False) -> Tensor:
    w = mask.to(values.dtype).unsqueeze(-1)
    num = (values * w).sum(dim=dim, keepdim=keepdim)
    den = w.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)
    return num / den


def _masked_max(values: Tensor, mask: Tensor, dim: int) -> Tensor:
    has_any = mask.any(dim=dim)
    filled = values.masked_fill(~mask.unsqueeze(-1), -1e9)
    out = filled.amax(dim=dim)
    return torch.where(has_any.unsqueeze(-1), out, torch.zeros_like(out))


class _MaskedPartialConv1dBlock(nn.Module):
    """Masked depthwise-separable dilated temporal residual block."""

    def __init__(self, dim: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.dilation = dilation
        self.norm = nn.LayerNorm(dim)
        self.dw_conv = nn.Conv1d(
            dim, dim, kernel_size=3, padding=dilation, dilation=dilation, groups=dim, bias=False
        )
        self.pw_in = nn.Linear(dim, dim * 2)
        self.pw_out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """x: [B, T, D], mask: [B, T] bool."""
        bsz, t_len, dim = x.shape
        h = self.norm(x) * mask.unsqueeze(-1)
        h_c = h.transpose(1, 2)  # [B, D, T]
        m_c = mask.unsqueeze(1).to(x.dtype)  # [B, 1, T]
        ones_k = torch.ones(1, 1, 3, device=x.device, dtype=x.dtype)
        counts = F.conv1d(m_c, ones_k, padding=self.dilation, dilation=self.dilation)
        conv_out = self.dw_conv(h_c) * (3.0 / counts.clamp_min(1.0))
        conv_out = conv_out.transpose(1, 2)
        a, b = self.pw_in(conv_out).chunk(2, dim=-1)
        gated = a * torch.sigmoid(b)
        out = self.pw_out(self.dropout(gated))
        return (x + out) * mask.unsqueeze(-1)


class _DualDilatedMSTCNStage(nn.Module):
    """MS-TCN++ style multi-dilation temporal stage with masked convolutions."""

    def __init__(self, in_dim: int, hid_dim: int, num_classes: int, dilations: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, hid_dim)
        self.layers = nn.ModuleList([
            _MaskedPartialConv1dBlock(hid_dim, d, dropout) for d in dilations
        ])
        self.head = nn.Linear(hid_dim, num_classes)

    def forward(self, x: Tensor, time_mask: Tensor) -> tuple[Tensor, Tensor]:
        h = self.proj(x) * time_mask.unsqueeze(-1)
        for layer in self.layers:
            h = layer(h, time_mask)
        logits = self.head(h) * time_mask.unsqueeze(-1)
        return logits, h


class _EdgeBiasedGraphBlock(nn.Module):
    """Permutation-equivariant Graph Transformer block across mice per timestep."""

    def __init__(self, dim: int, edge_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, num_heads),
        )
        self.edge_gate = nn.Linear(edge_dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes: Tensor, edges: Tensor, valid: Tensor) -> Tensor:
        """nodes: [B, K, T, D], edges: [B, K, K, T, D_e], valid: [B, K, T] bool."""
        bsz, k_cnt, t_len, dim = nodes.shape
        # Reshape so each (b, t) is an independent graph over K mice
        x = nodes.permute(0, 2, 1, 3).reshape(bsz * t_len, k_cnt, dim)
        m = valid.permute(0, 2, 1).reshape(bsz * t_len, k_cnt)
        e = edges.permute(0, 3, 1, 2, 4).reshape(bsz * t_len, k_cnt, k_cnt, -1)

        xn = self.norm1(x) * m.unsqueeze(-1)
        q = self.q_proj(xn).reshape(bsz * t_len, k_cnt, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(xn).reshape(bsz * t_len, k_cnt, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(xn).reshape(bsz * t_len, k_cnt, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (self.head_dim ** -0.5)
        scores = scores + self.edge_bias(e).permute(0, 3, 1, 2).float()

        allowed = m[:, None, None, :]  # [B*T, 1, 1, K]
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1) * allowed
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        attn = self.dropout(attn)

        agg = torch.matmul(attn, v.float()).to(x.dtype)
        agg = agg.transpose(1, 2).reshape(bsz * t_len, k_cnt, dim)

        # Edge-conditioned local message term weighted by mean attention across heads
        mean_attn = attn.mean(dim=1)  # [B*T, K, K]
        edge_msg = (mean_attn.unsqueeze(-1) * torch.tanh(self.edge_gate(e))).sum(dim=2)
        upd = self.out_proj(agg + edge_msg)
        x = (x + self.dropout(upd)) * m.unsqueeze(-1)
        x = (x + self.dropout(self.ffn(self.norm2(x)))) * m.unsqueeze(-1)

        return x.reshape(bsz, t_len, k_cnt, dim).permute(0, 2, 1, 3)


class _ClipAndMemberHeads(nn.Module):
    """Shared clip-level summary pooling + member participation heads."""

    def __init__(self, dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.attn_score = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))
        self.dur_proj = nn.Linear(1, dim // 4)
        clip_in = dim * 5 + dim // 4
        self.clip_mlp = nn.Sequential(
            nn.LayerNorm(clip_in),
            nn.Linear(clip_in, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, num_classes),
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
        h_seq: Tensor,       # [B, T, D]
        node_seq: Tensor,    # [B, K, T, D]
        time_mask: Tensor,   # [B, T]
        node_mask: Tensor,   # [B, K, T]
        mouse_mask: Tensor,  # [B, K]
        duration_s: Tensor,  # [B]
    ) -> tuple[Tensor, Tensor]:
        bsz, t_len, dim = h_seq.shape
        # Attention weighted temporal pool
        raw_a = self.attn_score(h_seq).squeeze(-1).float()
        raw_a = raw_a.masked_fill(~time_mask, torch.finfo(raw_a.dtype).min)
        a_w = torch.softmax(raw_a, dim=-1) * time_mask
        a_w = (a_w / a_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(h_seq.dtype)
        h_attn = (h_seq * a_w.unsqueeze(-1)).sum(dim=1)
        h_mean = _masked_mean(h_seq, time_mask, dim=1)
        h_max = _masked_max(h_seq, time_mask, dim=1)

        # Start (first 25%) and End (last 25%) masked pools
        lengths = time_mask.sum(dim=1).clamp_min(1)  # [B]
        q_lens = (lengths // 4).clamp_min(1)
        t_idx = torch.arange(t_len, device=h_seq.device).unsqueeze(0)
        start_mask = time_mask & (t_idx < q_lens.unsqueeze(1))
        end_mask = time_mask & (t_idx >= (lengths - q_lens).unsqueeze(1))
        h_start = _masked_mean(h_seq, start_mask, dim=1)
        h_end = _masked_mean(h_seq, end_mask, dim=1)
        h_delta = h_end - h_start

        dur_emb = F.gelu(self.dur_proj(torch.log1p(duration_s.clamp_min(0.0)).unsqueeze(-1)))
        clip_feat = torch.cat([h_attn, h_max, h_start, h_end, h_delta, dur_emb], dim=-1)
        clip_logits = self.clip_mlp(clip_feat)

        # Member participation logits
        node_pool = _masked_mean(node_seq, node_mask, dim=2)  # [B, K, D]
        grp_exp = h_mean.unsqueeze(1).expand_as(node_pool)
        mem_feat = torch.cat([node_pool, grp_exp, node_pool * grp_exp], dim=-1)
        member_logits = self.member_mlp(mem_feat).squeeze(-1) * mouse_mask
        return clip_logits, member_logits


class STHyperGraphTransformer(nn.Module):
    """Primary SOTA: Intra-mouse TCN + Edge-Biased Graph Transformer + Hypergraph Set Pool + 2-Stage MS-TCN++."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hyper_dim: int = HYPER_FEAT_DIM,
        dim: int = 96,
        num_heads: int = 4,
        num_graph_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hyper_dim = hyper_dim
        self.dim = dim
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
        self.stage1 = _DualDilatedMSTCNStage(dim, dim, num_classes, (1, 2, 4, 8, 16), dropout)
        self.stage2 = _DualDilatedMSTCNStage(dim + num_classes, dim, num_classes, (1, 2, 4, 8), dropout)
        self.heads = _ClipAndMemberHeads(dim, num_classes, dropout)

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

        # Intra-mouse temporal dynamics [B*K, T, D]
        x_flat = x.reshape(bsz * k_cnt, t_len, self.dim)
        m_flat = node_mask.reshape(bsz * k_cnt, t_len)
        for t_blk in self.node_temporal:
            x_flat = t_blk(x_flat, m_flat)
        x = x_flat.reshape(bsz, k_cnt, t_len, self.dim)

        # Cross-mouse relational Graph Transformer layers
        for g_blk in self.graph_layers:
            x = g_blk(x, edge_feats, node_mask)

        # Attention-weighted hypergraph set pooling over K mice at each timestep
        p_logits = self.pool_attn(x).squeeze(-1).float()  # [B, K, T]
        p_logits = p_logits.masked_fill(~node_mask, torch.finfo(p_logits.dtype).min)
        p_w = torch.softmax(p_logits, dim=1) * node_mask
        p_w = (p_w / p_w.sum(dim=1, keepdim=True).clamp_min(1e-12)).to(x.dtype)
        set_attn = (x * p_w.unsqueeze(-1)).sum(dim=1)
        set_max = _masked_max(x, node_mask, dim=1)
        h_hyper = self.hyper_in(hyper_feats) * time_mask.unsqueeze(-1)
        h_seq = self.fuse(torch.cat([set_attn, set_max, h_hyper], dim=-1)) * time_mask.unsqueeze(-1)

        # 2-Stage MS-TCN++ temporal segmentation head
        stage1_logits, h1 = self.stage1(h_seq, time_mask)
        stage1_probs = torch.softmax(stage1_logits, dim=-1) * time_mask.unsqueeze(-1)
        frame_logits, h2 = self.stage2(torch.cat([h1, stage1_probs], dim=-1), time_mask)

        clip_logits, member_logits = self.heads(h2, x, time_mask, node_mask, mouse_mask, duration_s)
        return {
            "clip_logits": clip_logits,
            "frame_logits": frame_logits,
            "stage1_frame_logits": stage1_logits,
            "member_logits": member_logits,
        }


class MSTCNHyperPool(nn.Module):
    """Lightweight ablation: Shared Node MLP + Edge Summary + Hypergraph Pool + 2-Stage MS-TCN++."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hyper_dim: int = HYPER_FEAT_DIM,
        dim: int = 96,
        num_classes: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hyper_dim = hyper_dim
        self.node_net = nn.Sequential(
            nn.Linear(node_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.GELU(),
        )
        self.edge_net = nn.Sequential(
            nn.Linear(edge_dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim // 2),
        )
        self.hyper_in = nn.Sequential(nn.Linear(hyper_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.pool_attn = nn.Linear(dim, 1)
        self.fuse = nn.Sequential(nn.Linear(dim * 2 + dim // 2, dim), nn.LayerNorm(dim), nn.GELU())
        self.stage1 = _DualDilatedMSTCNStage(dim, dim, num_classes, (1, 2, 4, 8, 16), dropout)
        self.stage2 = _DualDilatedMSTCNStage(dim + num_classes, dim, num_classes, (1, 2, 4, 8), dropout)
        self.heads = _ClipAndMemberHeads(dim, num_classes, dropout)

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
        x = self.node_net(node_feats) * node_mask.unsqueeze(-1)
        p_logits = self.pool_attn(x).squeeze(-1).float()
        p_logits = p_logits.masked_fill(~node_mask, torch.finfo(p_logits.dtype).min)
        p_w = torch.softmax(p_logits, dim=1) * node_mask
        p_w = (p_w / p_w.sum(dim=1, keepdim=True).clamp_min(1e-12)).to(x.dtype)
        set_attn = (x * p_w.unsqueeze(-1)).sum(dim=1)

        pair_mask = node_mask[:, :, None, :] & node_mask[:, None, :, :]
        e_emb = self.edge_net(edge_feats)
        e_pool = _masked_mean(e_emb.reshape(e_emb.shape[0], -1, e_emb.shape[3], e_emb.shape[4]),
                              pair_mask.reshape(pair_mask.shape[0], -1, pair_mask.shape[3]), dim=1)

        h_hyper = self.hyper_in(hyper_feats) * time_mask.unsqueeze(-1)
        h_seq = self.fuse(torch.cat([set_attn, e_pool, h_hyper], dim=-1)) * time_mask.unsqueeze(-1)

        stage1_logits, h1 = self.stage1(h_seq, time_mask)
        stage1_probs = torch.softmax(stage1_logits, dim=-1) * time_mask.unsqueeze(-1)
        frame_logits, h2 = self.stage2(torch.cat([h1, stage1_probs], dim=-1), time_mask)
        clip_logits, member_logits = self.heads(h2, x, time_mask, node_mask, mouse_mask, duration_s)
        return {
            "clip_logits": clip_logits,
            "frame_logits": frame_logits,
            "stage1_frame_logits": stage1_logits,
            "member_logits": member_logits,
        }


class SkeleTRLongWindow(nn.Module):
    """Upgraded SkeleTR-Relative baseline adapted to long 10 Hz windows and BL-invariant inputs."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hyper_dim: int = HYPER_FEAT_DIM,
        dim: int = 80,
        num_heads: int = 4,
        num_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hyper_dim = hyper_dim
        self.dim = dim
        self.node_in = nn.Sequential(nn.Linear(node_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.temporal_blocks = nn.ModuleList([
            _MaskedPartialConv1dBlock(dim, d, dropout) for d in (1, 2, 4, 8)
        ])
        self.graph_layers = nn.ModuleList([
            _EdgeBiasedGraphBlock(dim, edge_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.hyper_in = nn.Sequential(nn.Linear(hyper_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.temporal_bins = 16
        self.frame_head = nn.Linear(dim * 2, num_classes)
        self.heads = _ClipAndMemberHeads(dim * 2, num_classes, dropout)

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
        for t_blk in self.temporal_blocks:
            x_flat = t_blk(x_flat, m_flat)
        x = x_flat.reshape(bsz, k_cnt, t_len, self.dim)

        for g_blk in self.graph_layers:
            x = g_blk(x, edge_feats, node_mask)

        x_mean = _masked_mean(x, node_mask, dim=1)
        h_hyper = self.hyper_in(hyper_feats) * time_mask.unsqueeze(-1)
        h_seq = torch.cat([x_mean, h_hyper], dim=-1) * time_mask.unsqueeze(-1)
        frame_logits = self.frame_head(h_seq) * time_mask.unsqueeze(-1)

        # Align node features dimension to dim*2 for shared member head
        node_exp = torch.cat([x, h_hyper.unsqueeze(1).expand(-1, k_cnt, -1, -1)], dim=-1)
        clip_logits, member_logits = self.heads(h_seq, node_exp, time_mask, node_mask, mouse_mask, duration_s)
        return {
            "clip_logits": clip_logits,
            "frame_logits": frame_logits,
            "member_logits": member_logits,
        }


def build_group_v2_model(name: str, **kwargs: Any) -> nn.Module:
    key = name.strip().lower()
    kwargs.setdefault("node_dim", NODE_FEAT_DIM)
    kwargs.setdefault("edge_dim", EDGE_FEAT_DIM)
    kwargs.setdefault("hyper_dim", HYPER_FEAT_DIM)
    if key in ("st_hypergraph_transformer", "sthypergraphtransformer"):
        return STHyperGraphTransformer(**kwargs)
    if key in ("mstcn_hyperpool", "mstcnhyperpool"):
        return MSTCNHyperPool(**kwargs)
    if key in ("skeletr_long_window", "skeletrlongwindow"):
        return SkeleTRLongWindow(**kwargs)
    raise ValueError(f"Unknown group v2 model: {name!r}")


__all__ = [
    "STHyperGraphTransformer",
    "MSTCNHyperPool",
    "SkeleTRLongWindow",
    "build_group_v2_model",
]
