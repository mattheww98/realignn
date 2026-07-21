"""Graph output heads."""

import torch
from torch import nn


def output_size(task: str, output_features: int, num_classes: int) -> int:
    return num_classes if task == "classification" else output_features


class OutputHead(nn.Sequential):
    def __init__(self, input_features: int, output_features: int) -> None:
        super().__init__(nn.Linear(input_features, output_features))


class ExtraFeatureHead(nn.Module):
    def __init__(
        self, hidden_features: int, extra_features: int, output_features: int
    ) -> None:
        super().__init__()
        combined = hidden_features + extra_features
        self.extra_embedding = nn.Sequential(
            nn.Linear(extra_features, extra_features),
            nn.LayerNorm(extra_features),
            nn.SiLU(),
        )
        self.network = nn.Sequential(
            nn.Linear(combined, combined),
            nn.SiLU(),
            nn.Linear(combined, combined),
            nn.SiLU(),
            nn.Linear(combined, output_features),
        )

    def forward(
        self, pooled: torch.Tensor, extra_features: torch.Tensor
    ) -> torch.Tensor:
        return self.network(
            torch.cat((pooled, self.extra_embedding(extra_features)), dim=-1)
        )
