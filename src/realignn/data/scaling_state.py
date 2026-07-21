"""Helpers for fitting scalers strictly from training examples."""

import torch

from realignn.data.graph_data import ALIGNNData
from realignn.data.scaling import StandardScaler


def fit_target_scaler(
    graphs: list[ALIGNNData], epsilon: float = 1.0e-8
) -> StandardScaler:
    if not graphs or any(not hasattr(graph, "y") for graph in graphs):
        raise ValueError("all training graphs must have targets")
    targets = torch.cat([graph.y.float() for graph in graphs], dim=0)
    return StandardScaler(targets.shape[1], epsilon=epsilon).fit(targets)
