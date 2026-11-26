"""Native PyTorch spatial-temporal deformable-attention model for REDS."""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Two-convolution residual block."""

    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class SpatialTemporalDeformableAttention(nn.Module):
    """Attend to learned spatial offsets from each frame in a temporal window."""

    def __init__(self, channels: int, num_points: int = 4, max_offset: float = 4.0):
        super().__init__()
        self.num_points = num_points
        self.max_offset = max_offset
        self.offset_attention = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, num_points * 3, 3, padding=1),
        )
        nn.init.zeros_(self.offset_attention[-1].weight)
        nn.init.zeros_(self.offset_attention[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        center_index: int,
    ) -> torch.Tensor:
        batch, frames, channels, height, width = features.shape
        reference = features[:, center_index]
        base_y, base_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=features.device, dtype=features.dtype),
            torch.linspace(-1.0, 1.0, width, device=features.device, dtype=features.dtype),
            indexing="ij",
        )
        base_grid = torch.stack((base_x, base_y), dim=-1).unsqueeze(0)
        sampled_features = []
        attention_logits = []

        for frame_index in range(frames):
            source = features[:, frame_index]
            prediction = self.offset_attention(torch.cat((source, reference), dim=1))
            offsets = prediction[:, : self.num_points * 2].view(
                batch, self.num_points, 2, height, width
            )
            offsets = torch.tanh(offsets) * self.max_offset
            logits = prediction[:, self.num_points * 2 :].view(
                batch, self.num_points, height, width
            )

            offsets = offsets.permute(0, 1, 3, 4, 2)
            scale = offsets.new_tensor(
                (2.0 / max(width - 1, 1), 2.0 / max(height - 1, 1))
            )
            grid = base_grid[:, None] + offsets * scale
            grid = grid.reshape(batch * self.num_points, height, width, 2)
            source_points = source[:, None].expand(
                -1, self.num_points, -1, -1, -1
            ).reshape(batch * self.num_points, channels, height, width)
            sampled = F.grid_sample(
                source_points,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            sampled_features.append(
                sampled.view(batch, self.num_points, channels, height, width)
            )
            attention_logits.append(logits)

        values = torch.cat(sampled_features, dim=1)
        weights = torch.softmax(torch.cat(attention_logits, dim=1), dim=1)
        return torch.sum(values * weights[:, :, None], dim=1)


class STDANPP(nn.Module):
    """Five-frame restoration network with learned spatial-temporal deformable attention.

    Input is RGB video in ``(B, T, C, H, W)`` order. Output is the restored
    center frame in ``(B, C, H, W)`` order.
    """

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 32,
        num_frame: int = 5,
        num_blocks: int = 4,
        num_points: int = 4,
        center_frame_idx: Optional[int] = None,
        max_offset: float = 4.0,
    ):
        super().__init__()
        if num_frame <= 0 or num_frame % 2 == 0:
            raise ValueError(f"num_frame must be a positive odd number, got {num_frame}")
        if num_feat < 4:
            raise ValueError(f"num_feat must be at least 4, got {num_feat}")
        if num_in_ch <= 0 or num_out_ch <= 0:
            raise ValueError("Input and output channel counts must be positive")
        if num_in_ch != num_out_ch:
            raise ValueError(
                "Residual reconstruction requires matching input and output channels"
            )
        if num_blocks < 0:
            raise ValueError(f"num_blocks cannot be negative, got {num_blocks}")
        if num_points <= 0:
            raise ValueError(f"num_points must be positive, got {num_points}")

        self.num_in_ch = num_in_ch
        self.num_out_ch = num_out_ch
        self.num_feat = num_feat
        self.num_frame = num_frame
        self.num_points = num_points
        self.max_offset = max_offset
        self.center_frame_idx = (
            num_frame // 2 if center_frame_idx is None else center_frame_idx
        )
        if not 0 <= self.center_frame_idx < num_frame:
            raise ValueError(
                f"center_frame_idx must be in [0, {num_frame - 1}], "
                f"got {self.center_frame_idx}"
            )

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(num_in_ch, num_feat, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(num_feat, num_feat, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.deformable_attention = SpatialTemporalDeformableAttention(
            num_feat, num_points=num_points, max_offset=max_offset
        )
        self.fusion = nn.Conv2d(num_feat * 2, num_feat, 1)
        self.refinement = nn.Sequential(
            *[ResidualBlock(num_feat) for _ in range(num_blocks)]
        )
        self.reconstruction = nn.Sequential(
            nn.Conv2d(num_feat, num_feat * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(num_feat, num_out_ch, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected input shaped (B, T, C, H, W), got {tuple(x.shape)}")
        batch, frames, channels, height, width = x.shape
        if frames != self.num_frame:
            raise ValueError(f"Expected {self.num_frame} frames, got {frames}")
        if channels != self.num_in_ch:
            raise ValueError(f"Expected {self.num_in_ch} input channels, got {channels}")

        features = self.feature_extractor(
            x.reshape(batch * frames, channels, height, width)
        )
        _, feature_channels, feature_height, feature_width = features.shape
        features = features.view(
            batch, frames, feature_channels, feature_height, feature_width
        )
        attended = self.deformable_attention(features, self.center_frame_idx)
        reference = features[:, self.center_frame_idx]
        fused = self.fusion(torch.cat((attended, reference), dim=1))
        refined = self.refinement(fused) + fused
        residual = self.reconstruction(refined)
        residual = residual[..., :height, :width]
        center = x[:, self.center_frame_idx]
        return center + residual
