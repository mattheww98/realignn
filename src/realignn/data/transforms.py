"""Deterministic conversion from pymatgen structures to PyG data."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from pymatgen.core import Structure

from realignn.data.graph_data import ALIGNNData
from realignn.models.config import GraphConfig, StructureConfig
from realignn.structures.neighbors import build_neighbors
from realignn.structures.parsing import parse_structure
from realignn.structures.triplets import build_triplets


class GraphBuilder:
    """Reusable structure-to-graph transform configured independently of a model."""

    def __init__(
        self,
        graph_config: GraphConfig | None = None,
        structure_config: StructureConfig | None = None,
    ) -> None:
        self.graph_config = graph_config or GraphConfig()
        self.structure_config = structure_config or StructureConfig()

    def __call__(
        self,
        value: Structure | Mapping[str, Any],
        *,
        sample_id: str | None = None,
        target: float | Sequence[float] | np.ndarray | torch.Tensor | None = None,
        atom_features: Sequence[Sequence[float]]
        | np.ndarray
        | torch.Tensor
        | None = None,
        extra_features: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    ) -> ALIGNNData:
        structure = parse_structure(
            value,
            sample_id=sample_id,
            config=self.structure_config,
        )
        neighbors = build_neighbors(structure, self.graph_config)
        triplets = build_triplets(
            neighbors.edge_index,
            neighbors.edge_vec,
            include_backtracking=self.graph_config.include_backtracking,
        )
        z = torch.tensor([int(site.specie.Z) for site in structure], dtype=torch.long)
        data = ALIGNNData(
            z=z,
            pos=torch.as_tensor(structure.cart_coords, dtype=torch.get_default_dtype()),
            frac_coords=torch.as_tensor(
                structure.frac_coords, dtype=torch.get_default_dtype()
            ),
            cell=torch.tensor(
                structure.lattice.matrix, dtype=torch.get_default_dtype()
            ).unsqueeze(0),
            edge_index=neighbors.edge_index,
            edge_vec=neighbors.edge_vec,
            edge_length=neighbors.edge_length,
            cell_offset=neighbors.cell_offset,
            triplet_edge_index=triplets.edge_index,
            angle_cosine=triplets.angle_cosine,
            sample_id=sample_id,
            num_nodes=len(structure),
        )
        if target is not None:
            value_tensor = torch.as_tensor(target)
            dtype = (
                torch.long
                if not value_tensor.is_floating_point()
                else torch.get_default_dtype()
            )
            data.y = value_tensor.to(dtype=dtype).reshape(1, -1)
        if atom_features is not None:
            feature_tensor = torch.as_tensor(
                atom_features, dtype=torch.get_default_dtype()
            )
            if feature_tensor.ndim != 2 or feature_tensor.shape[0] != len(structure):
                raise ValueError(
                    "atom_features must have shape [number_of_sites, features]"
                )
            data.atom_features = feature_tensor
        if extra_features is not None:
            data.extra_features = torch.as_tensor(
                extra_features, dtype=torch.get_default_dtype()
            ).reshape(1, -1)
        return data
