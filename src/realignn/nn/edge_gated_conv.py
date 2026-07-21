"""Native PyTorch port of ALIGNN's edge-gated graph convolution."""

import torch
from torch import nn
from torch.nn import functional as functional


class SafeBatchNorm1d(nn.BatchNorm1d):
    """Use running statistics for singleton tensors during training."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.training and values.shape[0] <= 1:
            return functional.batch_norm(
                values,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                False,
                self.momentum if self.momentum is not None else 0.0,
                self.eps,
            )
        return super().forward(values)


def make_normalization(kind: str, features: int) -> nn.Module:
    if kind == "batch":
        return SafeBatchNorm1d(features)
    if kind == "layer":
        return nn.LayerNorm(features)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unsupported normalization: {kind}")


class EdgeGatedGraphConv(nn.Module):
    """Update nodes and edge identities using sigmoid-normalized gates."""

    def __init__(
        self,
        input_features: int,
        output_features: int,
        *,
        residual: bool = True,
        normalization: str = "batch",
        epsilon: float = 1.0e-6,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.epsilon = epsilon
        self.src_gate = nn.Linear(input_features, output_features)
        self.dst_gate = nn.Linear(input_features, output_features)
        self.edge_gate = nn.Linear(input_features, output_features)
        self.src_update = nn.Linear(input_features, output_features)
        self.dst_update = nn.Linear(input_features, output_features)
        self.node_norm = make_normalization(normalization, output_features)
        self.edge_norm = make_normalization(normalization, output_features)
        if residual and input_features != output_features:
            self.node_residual: nn.Module = nn.Linear(
                input_features, output_features, bias=False
            )
            self.edge_residual: nn.Module = nn.Linear(
                input_features, output_features, bias=False
            )
        else:
            self.node_residual = nn.Identity()
            self.edge_residual = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if edge_index.shape != (2, edge_attr.shape[0]):
            raise ValueError("edge_index must have shape [2, number_of_edges]")
        source, destination = edge_index
        messages = (
            self.src_gate(x[source])
            + self.dst_gate(x[destination])
            + self.edge_gate(edge_attr)
        )
        gates = torch.sigmoid(messages)
        numerator = x.new_zeros((x.shape[0], messages.shape[1]))
        denominator = x.new_zeros((x.shape[0], messages.shape[1]))
        numerator.index_add_(0, destination, gates * self.dst_update(x[source]))
        denominator.index_add_(0, destination, gates)
        aggregated = numerator / (denominator + self.epsilon)
        updated_nodes = functional.silu(self.node_norm(self.src_update(x) + aggregated))
        updated_edges = functional.silu(self.edge_norm(messages))
        if self.residual:
            updated_nodes = self.node_residual(x) + updated_nodes
            updated_edges = self.edge_residual(edge_attr) + updated_edges
        return updated_nodes, updated_edges
