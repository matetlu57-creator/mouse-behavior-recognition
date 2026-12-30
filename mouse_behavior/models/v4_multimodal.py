"""V4 Route 1 Multimodal Architecture: Dual-View DINOv2+LoRA + Spatial Cross-Attention + 4-Way Joint Temporal Models."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .v3 import _ConformerBlock, _LoRALinear, _SEBlock1d
from ..losses_v3 import masked_asl_bce_loss, masked_soft_dice_loss


class SpatialCrossAttentionPool(nn.Module):
    """Learned multi-query spatial attention pooler over DINOv2 patch tokens (preserves wall/shadow/paw structure)."""

    def __init__(self, dim: int = 384, num_queries: int = 4, num_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(dim * num_queries),
            nn.Linear(dim * num_queries, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, patch_tokens: Tensor, mask_2d: Tensor | None = None) -> Tensor:
        """``patch_tokens``: ``[K, N_p, D]``; returns ``[K, D]``."""
        k_cnt = patch_tokens.shape[0]
        q = self.norm_q(self.queries.expand(k_cnt, -1, -1))
        kv = self.norm_kv(patch_tokens)
        attn_bias = None
        if mask_2d is not None:
            n_p = patch_tokens.shape[1]
            side = int(round(math.sqrt(n_p)))
            if side * side == n_p:
                m_ds = F.adaptive_avg_pool2d(mask_2d.to(patch_tokens.dtype), (side, side)).flatten(1)  # [K, N_p]
                # Soft additive log bias guides attention gently toward target while preserving wall context
                attn_bias = torch.log(m_ds.clamp_min(0.12))  # [K, N_p]
                kv = kv + (m_ds.unsqueeze(-1) * 0.15)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        return self.out_proj(out.reshape(k_cnt, -1))


class MultiScaleDiffConvStem5ch(nn.Module):
    """5-channel temporal-diff + local-bg-diff + mask micro-motion CNN (for both Fine and Wide views)."""

    def __init__(self, in_ch: int = 5, out_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        # Preserve top (head/wall) + center + global spatial cues
        self.proj = nn.Sequential(
            nn.LayerNorm(64 * 3),
            nn.Linear(64 * 3, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        feat = self.stem(x)  # [K, 64, H', W']
        h = feat.shape[-2]
        top_p = feat[:, :, : max(1, h // 3), :].mean(dim=(-2, -1))
        bot_p = feat[:, :, max(1, (h * 2) // 3) :, :].mean(dim=(-2, -1))
        glb_p = feat.mean(dim=(-2, -1))
        return self.proj(torch.cat([top_p, bot_p, glb_p], dim=-1))


class DINOv2DualViewEncoder(nn.Module):
    """Shared DINOv2-Small-Reg4 (+ LoRA on last 2 blocks) + Spatial Cross-Attention + Dual 5-ch Motion Stems."""

    def __init__(
        self,
        dinov2_backbone: nn.Module | None = None,
        dino_dim: int = 384,
        out_dim: int = 192,
        lora_r: int = 8,
        lora_last_n_blocks: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.out_dim = int(out_dim)
        self.backbone = dinov2_backbone
        if self.backbone is not None:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self._inject_lora(lora_r=lora_r, last_n=lora_last_n_blocks)

        self.fine_pool = SpatialCrossAttentionPool(dim=dino_dim, num_queries=4, num_heads=4, dropout=dropout)
        self.wide_pool = SpatialCrossAttentionPool(dim=dino_dim, num_queries=4, num_heads=4, dropout=dropout)
        self.fine_motion = MultiScaleDiffConvStem5ch(in_ch=5, out_dim=64, dropout=dropout)
        self.wide_motion = MultiScaleDiffConvStem5ch(in_ch=5, out_dim=64, dropout=dropout)

        fused_in = dino_dim * 2 + 128
        self.fuse = nn.Sequential(
            nn.LayerNorm(fused_in),
            nn.Linear(fused_in, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def _inject_lora(self, lora_r: int = 8, last_n: int = 2) -> None:
        blocks = getattr(self.backbone, "blocks", None)
        if blocks is None or len(blocks) == 0:
            return
        start = max(0, len(blocks) - int(last_n))
        for blk in list(blocks)[start:]:
            attn = getattr(blk, "attn", None)
            if attn is not None:
                for attr in ("qkv", "proj"):
                    mod = getattr(attn, attr, None)
                    if isinstance(mod, nn.Linear):
                        setattr(attn, attr, _LoRALinear(mod, r=lora_r))

    def _run_backbone_tokens(self, gray_norm: Tensor) -> Tensor:
        if self.backbone is None:
            raise RuntimeError("DINOv2 backbone not attached")
        img3 = (gray_norm.clamp(-1.0, 1.0) * 0.5 + 0.5).clamp(0.0, 1.0).repeat(1, 3, 1, 1)
        mean = img3.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = img3.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        inp = (img3 - mean) / std
        feats = self.backbone.forward_features(inp)
        if isinstance(feats, dict):
            return feats["x_norm_patchtokens"]
        n_patches = (inp.shape[-2] // 14) * (inp.shape[-1] // 14)
        return feats[:, -n_patches:]

    def forward(self, fine_roi: Tensor, wide_roi: Tensor) -> Tensor:
        """``fine_roi``, ``wide_roi``: ``[K, 5, H, W]``; returns ``[K, out_dim]``."""
        if self.backbone is not None:
            k_cnt = fine_roi.shape[0]
            # Single batched backbone pass for both views -> halves launch overhead
            both_gray = torch.cat([fine_roi[:, 0:1], wide_roi[:, 0:1]], dim=0)
            both_tok = self._run_backbone_tokens(both_gray)
            tok_f, tok_w = both_tok[:k_cnt], both_tok[k_cnt:]
        else:
            # Lightweight fallback for CPU unit tests without downloading DINOv2 weights
            k_cnt = fine_roi.shape[0]
            tok_f = fine_roi.new_zeros((k_cnt, 16, self.dino_dim))
            tok_w = wide_roi.new_zeros((k_cnt, 16, self.dino_dim))

        df = self.fine_pool(tok_f, fine_roi[:, 4:5])
        dw = self.wide_pool(tok_w, wide_roi[:, 3:4])
        mf = self.fine_motion(fine_roi)
        mw = self.wide_motion(wide_roi)
        return self.fuse(torch.cat([df, dw, mf, mw], dim=-1))


class PerspectiveGatedFusionV4(nn.Module):
    """Cross-modal fusion conditioned on radial edge proximity & box_only_fallback."""

    def __init__(
        self,
        pose_dim: int = 132,
        vis_dim: int = 192,
        d_model: int = 160,
        dropout: float = 0.2,
        p_vis_drop: float = 0.12,
        p_pose_drop: float = 0.08,
    ) -> None:
        super().__init__()
        self.p_vis_drop = float(p_vis_drop)
        self.p_pose_drop = float(p_pose_drop)
        self.pose_stem = nn.Sequential(
            nn.LayerNorm(pose_dim),
            nn.Linear(pose_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.vis_stem = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Linear(vis_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.vis_smooth = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=4)
        # Gate also receives [radial_dist_norm (idx 117), box_only_fallback (idx 129)]
        self.gate_proj = nn.Linear(d_model * 2 + 2, d_model)

    def forward(self, pose: Tensor, vis: Tensor, mask: Tensor) -> Tensor:
        mf = mask.unsqueeze(-1).to(pose.dtype)
        hp = self.pose_stem(pose) * mf
        hv = self.vis_stem(vis) * mf
        hv = self.vis_smooth(hv.transpose(1, 2)).transpose(1, 2) * mf
        if self.training:
            bsz = hp.shape[0]
            if self.p_vis_drop > 0.0:
                kv = (torch.rand((bsz, 1, 1), device=hp.device) >= self.p_vis_drop).to(hp.dtype)
                hv = hv * kv
            if self.p_pose_drop > 0.0:
                kp = (torch.rand((bsz, 1, 1), device=hp.device) >= self.p_pose_drop).to(hp.dtype)
                hp = hp * kp
        ctx = pose[..., [117, 129]] if pose.shape[-1] > 129 else pose.new_zeros((*pose.shape[:-1], 2))
        gate = torch.sigmoid(self.gate_proj(torch.cat([hp, hv, ctx], dim=-1)))
        # When box_only_fallback == 1, shift reliance smoothly toward vision stream
        return ((1.0 - 0.5 * gate) * hp + gate * hv) * mf


class _V4Head(nn.Module):
    def __init__(self, d_model: int, num_classes: int = 4, emb_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        half = max(48, d_model // 2)
        self.cls_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, half),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(half, num_classes),
        )
        self.supcon_head = nn.Sequential(
            nn.Linear(d_model, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, h: Tensor) -> dict[str, Tensor]:
        logits = self.cls_head(h)
        emb = F.normalize(self.supcon_head(h), dim=-1)
        return {"logits": logits, "embed": emb}


class BiGRUConvV4(nn.Module):
    """V4 Route 1 primary fast temporal architecture (BiGRU + multi-scale gated depthwise conv + SE)."""

    def __init__(
        self,
        input_dim: int = 132,
        vis_dim: int = 192,
        num_classes: int = 4,
        d_model: int = 160,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.fusion = PerspectiveGatedFusionV4(input_dim, vis_dim, d_model=d_model, dropout=dropout)
        self.conv_k3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.conv_k7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.conv_mix = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Dropout(dropout))
        self.se = _SEBlock1d(d_model, reduction=4)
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
        self.head = _V4Head(d_model, num_classes=num_classes, dropout=dropout)

    def forward(self, features: Tensor, vis_features: Tensor, mask: Tensor) -> dict[str, Tensor]:
        mf = mask.unsqueeze(-1).to(features.dtype)
        h = self.fusion(features, vis_features, mask)
        xt = h.transpose(1, 2)
        c_cat = torch.cat([self.conv_k3(xt).transpose(1, 2), self.conv_k7(xt).transpose(1, 2)], dim=-1)
        h = h + self.se((self.conv_mix(c_cat) * mf).transpose(1, 2), mask).transpose(1, 2)
        g_out, _ = self.gru(h)
        h = (h + self.out_proj(g_out)) * mf
        return self.head(h)


class LocalConformerV4(nn.Module):
    """V4 Route 1 diverse secondary temporal architecture (Local-Window RoPE Conformer)."""

    def __init__(
        self,
        input_dim: int = 132,
        vis_dim: int = 192,
        num_classes: int = 4,
        d_model: int = 160,
        num_heads: int = 4,
        num_layers: int = 3,
        window_size: int = 65,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.fusion = PerspectiveGatedFusionV4(input_dim, vis_dim, d_model=d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [
                _ConformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    block_size=window_size,
                    kernel_size=15,
                    dropout=dropout,
                    drop_path=0.05 * (i / max(num_layers - 1, 1)),
                )
                for i in range(num_layers)
            ]
        )
        self.head = _V4Head(d_model, num_classes=num_classes, dropout=dropout)

    def forward(self, features: Tensor, vis_features: Tensor, mask: Tensor) -> dict[str, Tensor]:
        h = self.fusion(features, vis_features, mask)
        for blk in self.blocks:
            h = blk(h, mask)
        return self.head(h)


def supcon_clip_loss(embeddings: Tensor, labels: Tensor, temperature: float = 0.15) -> Tensor:
    """Lightweight supervised contrastive loss pushing Static/Grooming/Rearing clusters apart."""
    bsz = embeddings.shape[0]
    if bsz < 2:
        return embeddings.sum() * 0.0
    z = F.normalize(embeddings, dim=-1)
    sim = torch.matmul(z, z.transpose(0, 1)) / float(temperature)
    eye = torch.eye(bsz, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    pos_mask = (labels[:, None] == labels[None, :]) & (~eye)
    valid_rows = pos_mask.any(dim=1)
    if not bool(valid_rows.any().item()):
        return embeddings.sum() * 0.0
    log_prob = F.log_softmax(sim[valid_rows], dim=1)
    pm = pos_mask[valid_rows].to(log_prob.dtype)
    loss_per = -(pm * log_prob).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0)
    return loss_per.mean()


def masked_kl_4way_kd_loss(
    student_logits: Tensor,
    teacher_probs: Tensor,
    mask: Tensor,
    *,
    temperature: float = 2.0,
) -> Tensor:
    """Temperature-scaled 4-way KL distillation loss."""
    mask = mask.bool()
    if not bool(mask.any().item()):
        return student_logits.sum() * 0.0
    t_val = float(temperature)
    tp = teacher_probs[mask].clamp_min(1e-6)
    tp_log = torch.log(tp) / t_val
    p_soft = F.softmax(tp_log, dim=-1)
    q_log = F.log_softmax(student_logits[mask] / t_val, dim=-1)
    return F.kl_div(q_log, p_soft, reduction="batchmean") * (t_val * t_val)


def v4_joint_loss(
    logits: Tensor,
    embed: Tensor,
    labels_4way: Tensor,
    frame_mask: Tensor,
    sample_weight: Tensor,
    *,
    class_weights: Tensor | None = None,
    static_known: Tensor | None = None,
    teacher_probs: Tensor | None = None,
    kd_weight: float = 0.0,
    kd_temp: float = 2.0,
    supcon_weight: float = 0.10,
    tmse_weight: float = 0.08,
) -> Tensor:
    """Unified V4 joint 4-way + 3-target ASL + Soft-Dice + Truncated-MSE + SupCon + optional KD loss.

    ``logits``: ``[B, T, 4]``
    ``embed``: ``[B, T, D]``
    ``labels_4way``: ``[B]`` int64 in {0, 1, 2, 3}
    ``frame_mask``: ``[B, T]`` bool
    ``sample_weight``: ``[B]`` float32 (hard-case upweighting e.g. 2.5x on cage-edge rearing / static head-turn)
    """
    bsz, t_len, _ = logits.shape
    if static_known is None:
        sk = torch.ones((bsz,), device=logits.device, dtype=torch.bool)
    else:
        sk = static_known.bool()

    # 1. Weighted 4-way Softmax CE over frames where full 4-way label is valid (static_known=True)
    ce_mask = frame_mask & sk[:, None]
    if bool(ce_mask.any().item()):
        y_ft = labels_4way[:, None].expand(bsz, t_len)[ce_mask]
        z_ft = logits[ce_mask]
        w_ft = sample_weight[:, None].expand(bsz, t_len)[ce_mask]
        ce_vec = F.cross_entropy(z_ft, y_ft, weight=class_weights, label_smoothing=0.03, reduction="none")
        loss_ce = (ce_vec * w_ft).sum() / w_ft.sum().clamp_min(1e-6)
    else:
        loss_ce = logits.sum() * 0.0

    # 2. Per-class masked ASL + Soft-Dice on target 3 classes (grooming=0, rear_climb=1, static=2)
    #    For group-state negatives (static_known=False): G=0, R=0 known; Static=masked unknown!
    t3 = F.one_hot(labels_4way.clamp(0, 3), num_classes=4)[..., :3].to(logits.dtype)
    t3 = t3[:, None, :].expand(bsz, t_len, 3)
    m3 = frame_mask[:, :, None].expand(bsz, t_len, 3).clone()
    m3[:, :, 2] = m3[:, :, 2] & sk[:, None]
    sw3 = sample_weight[:, None, None].expand(bsz, t_len, 3)

    loss_asl, _ = masked_asl_bce_loss(
        logits[..., :3], t3, m3, sample_weight=sw3, gamma_neg=1.5, clip=0.03, label_smoothing=0.02
    )
    loss_dice = masked_soft_dice_loss(logits[..., :3], t3, m3, sample_weight=sw3)

    # 3. Temporal smoothness (Truncated MSE over observed adjacent frame log-probs)
    if t_len >= 2:
        pair_m = frame_mask[:, 1:] & frame_mask[:, :-1]
        if bool(pair_m.any().item()):
            lp = F.log_softmax(logits, dim=-1)
            diff = (lp[:, 1:, :] - lp[:, :-1, :]).abs().clamp(max=4.0)
            loss_tmse = (diff * diff)[pair_m.unsqueeze(-1).expand_as(diff)].mean()
        else:
            loss_tmse = logits.sum() * 0.0
    else:
        loss_tmse = logits.sum() * 0.0

    # 4. Clip-level SupCon separating Static / Grooming / Rearing clusters
    denom = frame_mask.to(embed.dtype).sum(dim=1, keepdim=True).clamp_min(1.0)
    clip_emb = (embed * frame_mask.unsqueeze(-1).to(embed.dtype)).sum(dim=1) / denom
    sc_mask = sk
    if int(sc_mask.sum().item()) >= 2:
        loss_sc = supcon_clip_loss(clip_emb[sc_mask], labels_4way[sc_mask], temperature=0.18)
    else:
        loss_sc = logits.sum() * 0.0

    total = 0.55 * loss_ce + 0.30 * loss_asl + 0.20 * loss_dice + float(tmse_weight) * loss_tmse + float(supcon_weight) * loss_sc

    if teacher_probs is not None and float(kd_weight) > 0.0:
        loss_kd = masked_kl_4way_kd_loss(logits, teacher_probs, frame_mask, temperature=kd_temp)
        total = (1.0 - float(kd_weight)) * total + float(kd_weight) * loss_kd
    return total
