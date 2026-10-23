"""Parameter/MAC-matched generic skip refinement for the HFAM control.

The control intentionally contains no histogram extraction, wavelets, query
intervention, target arm, or attention.  It is a conventional stack of
bottleneck residual convolutions with the same input/output channels as HFAM.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GenericBottleneckResidualBlock(nn.Module):
    """Plain 1x1 -> 3x3 -> 1x1 residual restoration block."""

    def __init__(self, channels: int, bottleneck_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, bottleneck_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(
            bottleneck_channels,
            bottleneck_channels,
            kernel_size=3,
            padding=1,
        )
        self.conv3 = nn.Conv2d(bottleneck_channels, channels, kernel_size=1)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv1(x)
        residual = self.act(residual)
        residual = self.conv2(residual)
        residual = self.act(residual)
        residual = self.conv3(residual)
        return x + residual


class GenericSkipRefiner(nn.Module):
    """Generic refiner with an HCCM-compatible forward contract.

    The four auxiliary return values are ``None`` because this control has no
    color/texture descriptors and must be trained only with the common image
    restoration losses.
    """

    def __init__(
        self,
        channels: int,
        bottleneck_channels: int,
        depth: int = 5,
    ):
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                GenericBottleneckResidualBlock(channels, bottleneck_channels)
                for _ in range(depth)
            ]
        )

    def forward(
        self,
        feature: torch.Tensor,
        target: torch.Tensor | None = None,
    ):
        del target
        return self.blocks(feature), None, None, None, None


# The 128-channel module is shared by the first two skips, matching HFAM.
GENERIC_REFINER_SPECS = {
    128: {"bottleneck_channels": 128, "depth": 5},
    256: {"bottleneck_channels": 248, "depth": 5},
    512: {"bottleneck_channels": 496, "depth": 5},
}


def build_generic_skip_refiner(channels: int) -> GenericSkipRefiner:
    try:
        spec = GENERIC_REFINER_SPECS[channels]
    except KeyError as error:
        raise ValueError(f"Unsupported generic-refiner width: {channels}") from error
    return GenericSkipRefiner(channels=channels, **spec)
