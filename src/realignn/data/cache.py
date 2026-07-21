"""Versioned graph cache based on plain tensors and JSON metadata."""

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from pymatgen.core import Structure

from realignn.data.graph_data import ALIGNNData
from realignn.models.config import FeatureConfig, GraphConfig
from realignn.version import __version__

CACHE_SCHEMA_VERSION = 1


def cache_key(
    structure: Structure,
    graph_config: GraphConfig,
    feature_config: FeatureConfig | None = None,
) -> str:
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "structure": structure.as_dict(),
        "graph": graph_config.model_dump(mode="json"),
        "features": feature_config.model_dump(mode="json") if feature_config else None,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class GraphCache:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: str) -> Path:
        return self.directory / f"{key}.pt"

    def load(self, key: str) -> ALIGNNData | None:
        path = self.path_for(key)
        if not path.exists():
            return None
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("schema") != CACHE_SCHEMA_VERSION:
            return None
        return ALIGNNData.from_dict(payload["data"])

    def save(self, key: str, data: ALIGNNData) -> None:
        payload: dict[str, Any] = {
            "schema": CACHE_SCHEMA_VERSION,
            "package_version": __version__,
            "data": data.to_dict(),
        }
        destination = self.path_for(key)
        temporary = destination.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(destination)
