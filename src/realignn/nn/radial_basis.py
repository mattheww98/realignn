"""Scalar basis expansions for bond lengths and angles."""

import math

import torch
from torch import nn


class GaussianBasis(nn.Module):
    """ALIGNN-compatible Gaussian expansion on an explicit interval."""

    def __init__(
        self,
        minimum: float,
        maximum: float,
        bins: int,
        *,
        envelope: bool = False,
    ) -> None:
        super().__init__()
        if bins < 2:
            raise ValueError("GaussianBasis requires at least two bins")
        if maximum <= minimum:
            raise ValueError("maximum must be greater than minimum")
        centers = torch.linspace(minimum, maximum, bins)
        self.centers: torch.Tensor
        self.register_buffer("centers", centers)
        # The original ALIGNN uses reciprocal spacing (not reciprocal variance).
        self.gamma = 1.0 / float(centers[1] - centers[0])
        self.minimum = minimum
        self.maximum = maximum
        self.envelope = envelope

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        expanded = torch.exp(-self.gamma * (values.unsqueeze(-1) - self.centers) ** 2)
        if self.envelope:
            normalized = (
                (values - self.minimum) / (self.maximum - self.minimum)
            ).clamp(0, 1)
            cutoff = 0.5 * (torch.cos(math.pi * normalized) + 1.0)
            cutoff = torch.where(
                values <= self.maximum, cutoff, torch.zeros_like(cutoff)
            )
            expanded = expanded * cutoff.unsqueeze(-1)
        return expanded


class AngularBasis(GaussianBasis):
    """Gaussian expansion accepting cosine or radian angle inputs."""

    def __init__(self, bins: int, input_kind: str = "cosine") -> None:
        if input_kind not in {"cosine", "radians"}:
            raise ValueError("input_kind must be 'cosine' or 'radians'")
        self.input_kind = input_kind
        minimum, maximum = (-1.0, 1.0) if input_kind == "cosine" else (0.0, math.pi)
        super().__init__(minimum, maximum, bins)

    def forward(self, cosines: torch.Tensor) -> torch.Tensor:
        values = (
            cosines if self.input_kind == "cosine" else torch.acos(cosines.clamp(-1, 1))
        )
        return super().forward(values)
