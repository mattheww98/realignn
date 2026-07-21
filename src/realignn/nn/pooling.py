"""Explicit graph-level pooling selection."""

import torch
from torch_geometric.nn import global_add_pool, global_mean_pool


def pool_nodes(values: torch.Tensor, batch: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "mean":
        return global_mean_pool(values, batch)
    if kind == "sum":
        return global_add_pool(values, batch)
    raise ValueError(f"unsupported pooling: {kind}")
