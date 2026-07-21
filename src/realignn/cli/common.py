"""Shared CLI loading helpers."""

import json
from pathlib import Path
from typing import Any

import torch

from realignn.models.config import ProjectConfig


def load_json(path: str | Path) -> Any:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def load_config(path: str | Path) -> ProjectConfig:
    return ProjectConfig.model_validate(load_json(path))


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
