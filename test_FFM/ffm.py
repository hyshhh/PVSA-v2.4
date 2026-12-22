"""Feature Fusion Module (FFM) used by the four-stage dual-branch test model."""

from typing import Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn


STAGE_CHANNELS: Tuple[int, int, int, int] = (32, 64, 128, 256)


class _DepthwiseSeparableConv(nn.Module):
    """Spatial depthwise convolution followed by 2C -> C pointwise projection."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class FeatureFusionModule(nn.Module):
    """Cross-branch channel recalibration and multi-scale spatial aggregation.

    Args:
        channels: Channel count of each single branch.
        feature_residual: If True, use ``F_hat = F + w * F`` from the paper
            equation. If False, use the shorter ``F_hat = w * F`` path drawn
            in the block diagram.
    """

    def __init__(self, channels: int, feature_residual: bool = True) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f'channels must be positive, but got {channels}')

        self.channels = int(channels)
        self.feature_residual = bool(feature_residual)
        fused_channels = 2 * self.channels

        # Lightweight channel MLP: 2C -> C -> 2C.
        self.channel_mlp = nn.Sequential(
            nn.Linear(fused_channels, self.channels),
            nn.ReLU(inplace=True),
            nn.Linear(self.channels, fused_channels),
        )

        # Three parallel depthwise-separable branches, each mapping 2C to C.
        self.dwconv3 = _DepthwiseSeparableConv(
            fused_channels, self.channels, kernel_size=3)
        self.dwconv5 = _DepthwiseSeparableConv(
            fused_channels, self.channels, kernel_size=5)
        self.dwconv7 = _DepthwiseSeparableConv(
            fused_channels, self.channels, kernel_size=7)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _validate_inputs(self, f_c: torch.Tensor,
                         f_t: torch.Tensor) -> None:
        if f_c.ndim != 4 or f_t.ndim != 4:
            raise ValueError(
                'FFM expects NCHW tensors, but got '
                f'{tuple(f_c.shape)} and {tuple(f_t.shape)}')
        if f_c.shape != f_t.shape:
            raise ValueError(
                'FFM branch inputs must have the same shape, but got '
                f'{tuple(f_c.shape)} and {tuple(f_t.shape)}')
        if f_c.shape[1] != self.channels:
            raise ValueError(
                f'FFM expects {self.channels} channels per branch, '
                f'but got {f_c.shape[1]}')

    def forward(self, f_c: torch.Tensor,
                f_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse two same-resolution branch features.

        Args:
            f_c: CNN branch feature with shape ``[B, C, H, W]``.
            f_t: Transformer branch feature with shape ``[B, C, H, W]``.

        Returns:
            The refined CNN and Transformer branch features, both shaped
            ``[B, C, H, W]``.
        """
        self._validate_inputs(f_c, f_t)

        # GAP + GMP descriptors for each branch: [B, C, 1, 1].
        g_c = f_c.mean(dim=(2, 3), keepdim=True) + \
            f_c.amax(dim=(2, 3), keepdim=True)
        g_t = f_t.mean(dim=(2, 3), keepdim=True) + \
            f_t.amax(dim=(2, 3), keepdim=True)

        # Shared 2C channel representation, then split back to the branches.
        descriptors = torch.cat((g_c, g_t), dim=1).flatten(1)
        shared = self.channel_mlp(descriptors)
        shared = shared.view(-1, 2 * self.channels, 1, 1)
        shared_c, shared_t = shared.chunk(2, dim=1)

        weight_c = torch.sigmoid(g_c + shared_c)
        weight_t = torch.sigmoid(g_t + shared_t)

        if self.feature_residual:
            f_c_hat = f_c + weight_c * f_c
            f_t_hat = f_t + weight_t * f_t
        else:
            f_c_hat = weight_c * f_c
            f_t_hat = weight_t * f_t

        # Multi-scale aggregation over the recalibrated 2C concatenation.
        fused = torch.cat((f_c_hat, f_t_hat), dim=1)
        f_sa = (
            self.dwconv3(fused)
            + self.dwconv5(fused)
            + self.dwconv7(fused)
        )

        return f_c_hat + f_sa, f_t_hat + f_sa


class FourStageFFM(nn.Module):
    """Apply one FFM per stage with single-branch channels 32/64/128/256."""

    def __init__(
        self,
        stage_channels: Sequence[int] = STAGE_CHANNELS,
        feature_residual: bool = True,
    ) -> None:
        super().__init__()
        if len(stage_channels) != 4:
            raise ValueError(
                'stage_channels must contain exactly four channel counts, '
                f'but got {len(stage_channels)}')
        if any(int(channels) <= 0 for channels in stage_channels):
            raise ValueError(
                f'stage_channels must all be positive, got {stage_channels}')

        self.stage_channels = tuple(int(c) for c in stage_channels)
        self.ffm = nn.ModuleList([
            FeatureFusionModule(channels, feature_residual=feature_residual)
            for channels in self.stage_channels
        ])

    def forward(
        self,
        cnn_features: Iterable[torch.Tensor],
        transformer_features: Iterable[torch.Tensor],
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        cnn_features = list(cnn_features)
        transformer_features = list(transformer_features)
        if len(cnn_features) != 4 or len(transformer_features) != 4:
            raise ValueError(
                'FourStageFFM expects four CNN features and four '
                'Transformer features')

        cnn_outputs: List[torch.Tensor] = []
        transformer_outputs: List[torch.Tensor] = []
        for index, (f_c, f_t) in enumerate(
                zip(cnn_features, transformer_features)):
            out_c, out_t = self.ffm[index](f_c, f_t)
            cnn_outputs.append(out_c)
            transformer_outputs.append(out_t)

        return tuple(cnn_outputs), tuple(transformer_outputs)
