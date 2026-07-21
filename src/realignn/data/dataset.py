"""Record normalization, deterministic graph loading, and split utilities."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from realignn.data.cache import GraphCache, cache_key
from realignn.data.graph_data import ALIGNNData
from realignn.data.transforms import GraphBuilder
from realignn.models.config import FeatureConfig
from realignn.structures.parsing import parse_structure


@dataclass(frozen=True)
class DatasetFields:
    identifier: str = "id"
    structure: str = "structure"
    target: str = "target"
    atom_targets: str = "atom_targets"
    forces: str = "forces"
    stress: str = "stress"
    extra_features: str = "extra_features"
    atom_features: str = "atom_features"


class GraphDataset(Dataset[ALIGNNData]):
    """Dataset that never fits split-dependent statistics in ``__getitem__``."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        builder: GraphBuilder,
        *,
        fields: DatasetFields | None = None,
        cache: GraphCache | None = None,
        feature_config: FeatureConfig | None = None,
    ) -> None:
        self.records = list(records)
        self.builder = builder
        self.fields = fields or DatasetFields()
        self.cache = cache
        self.feature_config = feature_config
        if not self.records:
            raise ValueError("records must not be empty")
        for index, record in enumerate(self.records):
            if self.fields.structure not in record:
                raise KeyError(f"record {index} has no {self.fields.structure!r} field")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> ALIGNNData:
        record = self.records[index]
        identifier = str(record.get(self.fields.identifier, index))
        structure = parse_structure(
            record[self.fields.structure],
            sample_id=identifier,
            config=self.builder.structure_config,
        )
        key = cache_key(structure, self.builder.graph_config, self.feature_config)
        graph = self.cache.load(key) if self.cache else None
        if graph is None:
            graph = self.builder(
                structure,
            )
            if self.cache:
                self.cache.save(key, graph)
        graph.sample_id = identifier
        if self.fields.target in record:
            target = torch.as_tensor(record[self.fields.target])
            dtype = (
                torch.long
                if not target.is_floating_point()
                else torch.get_default_dtype()
            )
            graph.y = target.to(dtype=dtype).reshape(1, -1)
        if self.fields.atom_features in record:
            atom_features = torch.as_tensor(
                record[self.fields.atom_features], dtype=torch.get_default_dtype()
            )
            if atom_features.ndim != 2 or atom_features.shape[0] != graph.num_nodes:
                raise ValueError(
                    f"sample {identifier!r}: atom_features must have shape "
                    "[number_of_sites, features]"
                )
            graph.atom_features = atom_features
        if self.fields.extra_features in record:
            graph.extra_features = torch.as_tensor(
                record[self.fields.extra_features], dtype=torch.get_default_dtype()
            ).reshape(1, -1)
        for source, destination in (
            (self.fields.atom_targets, "atom_targets"),
            (self.fields.forces, "forces"),
            (self.fields.stress, "stress"),
        ):
            if source in record:
                setattr(graph, destination, torch.as_tensor(record[source]))
        return graph


def split_indices(
    size: int,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
    *,
    seed: int = 123,
) -> tuple[list[int], list[int], list[int]]:
    """Return a reproducible disjoint split without inspecting target values."""
    if size <= 0:
        raise ValueError("size must be positive")
    if abs(train_ratio + validation_ratio + test_ratio - 1.0) > 1.0e-8:
        raise ValueError("split ratios must sum to one")
    indices = np.random.default_rng(seed).permutation(size)
    train_end = int(size * train_ratio)
    validation_end = train_end + int(size * validation_ratio)
    return (
        indices[:train_end].tolist(),
        indices[train_end:validation_end].tolist(),
        indices[validation_end:].tolist(),
    )
