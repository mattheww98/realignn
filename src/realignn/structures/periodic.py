"""Periodic displacement utilities with an explicit row-vector convention."""

import numpy as np
import torch
from pymatgen.core import Structure


def displacement_vectors(
    structure: Structure,
    source: np.ndarray,
    destination: np.ndarray,
    cell_offsets: np.ndarray,
) -> np.ndarray:
    """Return ``position(dst + image) - position(src)`` in Cartesian units."""
    delta_fractional = (
        structure.frac_coords[destination]
        + cell_offsets
        - structure.frac_coords[source]
    )
    return np.asarray(delta_fractional @ structure.lattice.matrix, dtype=np.float64)


def differentiable_displacements(
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    edge_index: torch.Tensor,
    cell_offset: torch.Tensor,
) -> torch.Tensor:
    """Torch equivalent used when positions/cells must remain differentiable."""
    source, destination = edge_index
    delta = frac_coords[destination] + cell_offset.to(frac_coords) - frac_coords[source]
    if cell.ndim == 3:
        if cell.shape[0] != 1:
            raise ValueError("batched cells require per-edge graph indices")
        cell = cell[0]
    return delta @ cell
