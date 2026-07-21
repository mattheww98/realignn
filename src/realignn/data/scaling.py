"""Leakage-safe, checkpointable standardization."""

import torch
from torch import nn


class StandardScaler(nn.Module):
    """Feature-wise scaler whose statistics are registered buffers."""

    def __init__(self, feature_count: int, epsilon: float = 1.0e-8) -> None:
        super().__init__()
        if feature_count <= 0:
            raise ValueError("feature_count must be positive")
        self.epsilon = epsilon
        self.mean: torch.Tensor
        self.scale: torch.Tensor
        self.fitted: torch.Tensor
        self.register_buffer("mean", torch.zeros(feature_count))
        self.register_buffer("scale", torch.ones(feature_count))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, values: torch.Tensor) -> "StandardScaler":
        """Fit only on values supplied by the caller (normally the train split)."""
        matrix = values.detach().to(dtype=self.mean.dtype, device=self.mean.device)
        if matrix.ndim == 1:
            matrix = matrix.unsqueeze(-1)
        if matrix.ndim != 2 or matrix.shape[1] != self.mean.numel():
            raise ValueError(
                f"expected [N, {self.mean.numel()}] values, got {tuple(matrix.shape)}"
            )
        if matrix.shape[0] == 0 or not torch.isfinite(matrix).all():
            raise ValueError("scaler values must be non-empty and finite")
        self.mean.copy_(matrix.mean(dim=0))
        variance = matrix.var(dim=0, unbiased=False)
        self.scale.copy_(variance.sqrt().clamp_min(self.epsilon))
        self.fitted.fill_(True)
        return self

    def _check_fitted(self) -> None:
        if not bool(self.fitted):
            raise RuntimeError("scaler has not been fitted")

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        self._check_fitted()
        return (values - self.mean) / self.scale

    def inverse_transform(self, values: torch.Tensor) -> torch.Tensor:
        self._check_fitted()
        return values * self.scale + self.mean

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.transform(values)
