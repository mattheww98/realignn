"""One alternating atom-graph and bond-triplet graph update."""

import torch
from torch import nn

from realignn.nn.edge_gated_conv import EdgeGatedGraphConv


class ALIGNNLayer(nn.Module):
    def __init__(self, features: int, *, normalization: str = "batch") -> None:
        super().__init__()
        self.atom_conv = EdgeGatedGraphConv(
            features, features, normalization=normalization
        )
        self.bond_conv = EdgeGatedGraphConv(
            features, features, normalization=normalization
        )

    def forward(
        self,
        atom_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        triplet_edge_index: torch.Tensor,
        angle_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        atom_features, edge_messages = self.atom_conv(
            atom_features, edge_index, edge_features
        )
        edge_features, angle_features = self.bond_conv(
            edge_messages, triplet_edge_index, angle_features
        )
        return atom_features, edge_features, angle_features
