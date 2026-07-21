"""Loss selection with explicit task compatibility."""

from torch import nn


def make_loss(name: str) -> nn.Module:
    if name == "mse":
        return nn.MSELoss()
    if name == "l1":
        return nn.L1Loss()
    if name == "cross_entropy":
        return nn.CrossEntropyLoss()
    raise ValueError(f"unsupported loss: {name}")
