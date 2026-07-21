"""Public pymatgen structure parsing boundary."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pymatgen.core import DummySpecies, Structure

from realignn.models.config import StructureConfig


class StructureValidationError(ValueError):
    """Raised when a structure violates an explicit preprocessing policy."""


def parse_structure(
    value: Structure | Mapping[str, Any],
    *,
    sample_id: str | None = None,
    field: str = "structure",
    config: StructureConfig | None = None,
) -> Structure:
    """Parse and validate one structure without silently changing its chemistry."""
    context = f"sample {sample_id!r}, field {field!r}" if sample_id else field
    try:
        structure = (
            value if isinstance(value, Structure) else Structure.from_dict(dict(value))
        )
    except (TypeError, ValueError, KeyError) as exc:
        if not isinstance(value, (Structure, Mapping)):
            raise TypeError(
                f"{context}: expected a pymatgen Structure or "
                "Structure.as_dict() mapping"
            ) from exc
        raise StructureValidationError(
            f"{context}: invalid pymatgen structure: {exc}"
        ) from exc

    settings = config or StructureConfig()
    if not np.isfinite(structure.volume) or structure.volume <= settings.minimum_volume:
        raise StructureValidationError(
            f"{context}: cell volume must be finite and positive"
        )
    if not structure.is_ordered:
        raise StructureValidationError(
            f"{context}: disordered/partially occupied structures are rejected"
        )
    if settings.maximum_sites is not None and len(structure) > settings.maximum_sites:
        raise StructureValidationError(
            f"{context}: {len(structure)} sites exceeds "
            f"maximum_sites={settings.maximum_sites}"
        )
    if settings.reject_dummy_species:
        for site in structure:
            if isinstance(site.specie, DummySpecies):
                raise StructureValidationError(f"{context}: dummy species are rejected")
    if settings.reject_duplicate_sites:
        distances = structure.distance_matrix
        duplicate = np.triu(distances < 1.0e-7, k=1).any()
        if duplicate:
            raise StructureValidationError(f"{context}: duplicate sites are rejected")
    return structure
