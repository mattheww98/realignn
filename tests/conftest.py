"""Shared pymatgen fixtures."""

import pytest
from pymatgen.core import Lattice, Structure


@pytest.fixture
def silicon() -> Structure:
    return Structure(Lattice.cubic(5.43), ["Si"], [[0.0, 0.0, 0.0]])
