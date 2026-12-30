"""V4 Route 2 Standalone Vision-Only Video Models (100% keypoint-free, box-guided ROI tubes)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class TemporalShift2d(nn.Module):
    """Zero-parameter Bidirectional Temporal Shift Module (TSM) operating on [B*T, C, H, W]."""

    def __init__(self, net: nn.Module, num_segments: int = 32, fold_div: int = 8) -> None:
        super().__init__()
        self.net = net
        self.num_segments = int(num_segments)
        self.fold_div = int(fold_div)

    def forward(self, x: Tensor) -> Tensor:
        nt, c, h, w = x.shape
        t = self.num_segments
        if nt % t != 0 or t <= 1:
            return self.net(x)
        b = nt // t
        fold = max(1, c // self.fold_div)
        xv = x.view(b, t, c, h, w)
        out = torch.zeros_like(xv)
        out[:, :-1, :fold] = xv[:, 1:, :fold]  # shift future -> current
        out[:, 1:, fold : 2 * fold] = xv[:, :-1, fold : 2 * fold]  # shift past -> current
        out[:, :, 2 * fold :] = xv[:, :, 2 * fold :]
        return self.net(out.view(nt, c, h, w))


def _adapt_conv_in_ch(old_conv: nn.Conv2d | nn.Conv3d, in_ch: int = 4) -> nn.Conv2d | nn.Conv3d:
    cls = type(old_conv)
    new_conv = cls(
        in_ch,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=old_conv.bias is not None,
    )
    with torch.no_grad():
        gray_w = old_conv.weight.mean(dim=1, keepdim=True)
        new_conv.weight[:, 0:1].copy_(gray_w)
        if in_ch > 1:
            nn.init.normal_(new_conv.weight[:, 1:in_ch], std=0.02)
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    return new_conv


def _box_masked_spatial_pool(feat_bcthw: Tensor, target_mask_b1thw: Tensor) -> Tensor:
    """Pool spatial feature maps ``[B, C, T, H', W']`` using soft target box mask + global context -> ``[B, T, 2*C]``."""
    b, c, t, hp, wp = feat_bcthw.shape
    m_ds = F.adaptive_avg_pool3d(target_mask_b1thw.to(feat_bcthw.dtype), (t, hp, wp))  # [B, 1, T, H', W']
    w = m_ds.clamp_min(1e-4)
    w = w / w.sum(dim=(-2, -1), keepdim=True)
    fg = (feat_bcthw * w).sum(dim=(-2, -1))  # [B, C, T]
    glb = feat_bcthw.mean(dim=(-2, -1))  # [B, C, T]
    return torch.cat([fg, glb], dim=1).permute(0, 2, 1).contiguous()  # [B, T, 2*C]


class ConvNeXtTSMVideoNet(nn.Module):
    """Model 2A: ConvNeXt-Small + Temporal Shift Module + Box-Masked Spatial Pool + 2-layer BiGRU Head.

    Input: ``tube`` ``[B, 4, T, H, W]`` (``[gray, micro_bg_diff, target_box_mask, neighbor_boxes_mask]``).
    Zero keypoints required anywhere.
    """

    def __init__(
        self,
        num_classes: int = 4,
        in_ch: int = 4,
        num_frames: int = 32,
        pretrained: bool = True,
        dropout: float = 0.25,
        emb_dim: int = 64,
    ) -> None:
        super().__init__()
        from torchvision.models import ConvNeXt_Small_Weights, convnext_small

        weights = ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = convnext_small(weights=weights)
        backbone.features[0][0] = _adapt_conv_in_ch(backbone.features[0][0], in_ch=in_ch)

        # Inject TSM on every 2nd block inside stages 2, 3, 4 (indices 3, 5, 7)
        for stage_idx in (3, 5, 7):
            stage = backbone.features[stage_idx]
            for bi in range(0, len(stage), 2):
                stage[bi] = TemporalShift2d(stage[bi], num_segments=num_frames, fold_div=8)

        self.features = backbone.features
        self.num_frames = int(num_frames)
        self.proj = nn.Sequential(
            nn.LayerNorm(768 * 2),
            nn.Linear(768 * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temporal = nn.GRU(256, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.norm = nn.LayerNorm(256)
        self.cls_head = nn.Linear(256, num_classes)
        self.supcon_head = nn.Sequential(nn.Linear(256, emb_dim), nn.GELU(), nn.Linear(emb_dim, emb_dim))

    def forward(self, tube: Tensor) -> dict[str, Tensor]:
        b, c, t, h, w = tube.shape
        # Update dynamic segment length on TSM modules for inference flexibility
        for m in self.modules():
            if isinstance(m, TemporalShift2d):
                m.num_segments = t
        x2d = tube.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, h, w)
        f2d = self.features(x2d)  # [B*T, 768, H', W']
        _, fc, fh, fw = f2d.shape
        f3d = f2d.view(b, t, fc, fh, fw).permute(0, 2, 1, 3, 4).contiguous()
        seq = _box_masked_spatial_pool(f3d, tube[:, 2:3])  # [B, T, 1536]
        h_t = self.proj(seq)
        g_t, _ = self.temporal(h_t)
        h_t = self.norm(h_t + g_t)
        return {
            "logits": self.cls_head(h_t),
            "embed": F.normalize(self.supcon_head(h_t), dim=-1),
        }


class Swin3DVideoNet(nn.Module):
    """Model 2B: Video Swin-3D-Tiny (Kinetics-400) adapted to 4-ch box-guided ROI video tubes."""

    def __init__(
        self,
        num_classes: int = 4,
        in_ch: int = 4,
        pretrained: bool = True,
        dropout: float = 0.25,
        emb_dim: int = 64,
    ) -> None:
        super().__init__()
        from torchvision.models.video import Swin3D_T_Weights, swin3d_t

        weights = Swin3D_T_Weights.KINETICS400_V1 if pretrained else None
        net = swin3d_t(weights=weights)
        net.patch_embed.proj = _adapt_conv_in_ch(net.patch_embed.proj, in_ch=in_ch)
        self.patch_embed = net.patch_embed
        self.pos_drop = net.pos_drop
        self.features = net.features
        self.norm = net.norm

        self.proj = nn.Sequential(
            nn.LayerNorm(768 * 2),
            nn.Linear(768 * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temporal = nn.GRU(256, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.out_norm = nn.LayerNorm(256)
        self.cls_head = nn.Linear(256, num_classes)
        self.supcon_head = nn.Sequential(nn.Linear(256, emb_dim), nn.GELU(), nn.Linear(emb_dim, emb_dim))

    def forward(self, tube: Tensor) -> dict[str, Tensor]:
        b, _, t_orig, _, _ = tube.shape
        x = self.patch_embed(tube)  # [B, T', H', W', C]
        x = self.pos_drop(x)
        x = self.features(x)
        x = self.norm(x)  # [B, T', H', W', 768]
        f3d = x.permute(0, 4, 1, 2, 3).contiguous()  # [B, 768, T', H', W']
        seq = _box_masked_spatial_pool(f3d, tube[:, 2:3])  # [B, T', 1536]
        if seq.shape[1] != t_orig:
            seq = F.interpolate(seq.transpose(1, 2), size=t_orig, mode="linear", align_corners=False).transpose(1, 2)
        h_t = self.proj(seq)
        g_t, _ = self.temporal(h_t)
        h_t = self.out_norm(h_t + g_t)
        return {
            "logits": self.cls_head(h_t),
            "embed": F.normalize(self.supcon_head(h_t), dim=-1),
        }


def build_v4_vision_model(
    arch: str,
    *,
    num_classes: int = 4,
    num_frames: int = 32,
    pretrained: bool = True,
    dropout: float = 0.25,
) -> nn.Module:
    key = arch.strip().lower()
    if key in ("convnext_tsm", "convnext_tsm_v4"):
        return ConvNeXtTSMVideoNet(
            num_classes=num_classes,
            num_frames=num_frames,
            pretrained=pretrained,
            dropout=dropout,
        )
    if key in ("swin3d_t", "swin3d_v4"):
        return Swin3DVideoNet(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported Route 2 vision arch: {arch!r}")
