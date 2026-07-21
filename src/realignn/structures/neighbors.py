"""Deterministic periodic neighbor graph construction."""

from dataclasses import dataclass

import numpy as np
import torch
from pymatgen.core import Structure

from realignn.models.config import GraphConfig
from realignn.structures.periodic import displacement_vectors


@dataclass(frozen=True)
class NeighborGraph:
    edge_index: torch.Tensor
    edge_vec: torch.Tensor
    edge_length: torch.Tensor
    cell_offset: torch.Tensor


def _neighbor_arrays(structure: Structure, cutoff: float) -> tuple[np.ndarray, ...]:
    center, point, offsets, distances = structure.get_neighbor_list(cutoff)
    source = np.asarray(center, dtype=np.int64)
    destination = np.asarray(point, dtype=np.int64)
    image = np.asarray(offsets, dtype=np.int64)
    distance = np.asarray(distances, dtype=np.float64)
    return source, destination, image, distance


def _fixed_neighbor_mask(
    source: np.ndarray,
    distance: np.ndarray,
    atom_count: int,
    max_neighbors: int,
    shell_tolerance: float,
) -> np.ndarray:
    keep = np.zeros(len(source), dtype=bool)
    for atom in range(atom_count):
        ids = np.flatnonzero(source == atom)
        if len(ids) < max_neighbors:
            raise RuntimeError("neighbor cutoff expansion terminated too early")
        ordered = ids[np.argsort(distance[ids], kind="stable")]
        boundary = distance[ordered[max_neighbors - 1]]
        keep[ids] = distance[ids] <= boundary + shell_tolerance
    return keep


def build_neighbors(structure: Structure, config: GraphConfig) -> NeighborGraph:
    """Build directed edges sorted by source, destination, image, then distance."""
    cutoff = config.cutoff
    while True:
        source, destination, image, distance = _neighbor_arrays(structure, cutoff)
        nonzero = distance > config.distance_tolerance
        source, destination, image, distance = (
            value[nonzero] for value in (source, destination, image, distance)
        )
        if config.strategy == "radius":
            break
        counts = np.bincount(source, minlength=len(structure))
        if counts.size and np.all(counts >= config.max_neighbors):
            mask = _fixed_neighbor_mask(
                source,
                distance,
                len(structure),
                config.max_neighbors,
                config.shell_tolerance,
            )
            source, destination, image, distance = (
                value[mask] for value in (source, destination, image, distance)
            )
            break
        cutoff += config.cutoff_step
        if cutoff > config.maximum_cutoff + config.distance_tolerance:
            raise ValueError(
                f"could not find {config.max_neighbors} neighbors per atom by "
                f"maximum_cutoff={config.maximum_cutoff}"
            )

    if len(source) == 0:
        raise ValueError("graph has no non-zero-distance edges")
    # The final key is primary; distance only breaks exact topology ties.
    order = np.lexsort(
        (distance, image[:, 2], image[:, 1], image[:, 0], destination, source)
    )
    source, destination, image, distance = (
        value[order] for value in (source, destination, image, distance)
    )
    vectors = displacement_vectors(structure, source, destination, image)
    return NeighborGraph(
        edge_index=torch.from_numpy(np.stack((source, destination))).long(),
        edge_vec=torch.from_numpy(vectors).to(torch.get_default_dtype()),
        edge_length=torch.from_numpy(distance).to(torch.get_default_dtype()),
        cell_offset=torch.from_numpy(image).long(),
    )
