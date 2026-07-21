import pytest
from pymatgen.core import Lattice, Structure

from realignn.structures.parsing import StructureValidationError, parse_structure


def test_structure_dictionary_round_trip(silicon):
    parsed = parse_structure(silicon.as_dict(), sample_id="silicon")
    assert parsed == silicon


def test_invalid_input_names_sample():
    with pytest.raises(TypeError, match="bad-sample"):
        parse_structure([], sample_id="bad-sample")


def test_disordered_structure_is_rejected():
    structure = Structure(
        Lattice.cubic(4),
        [{"Si": 0.5, "Ge": 0.5}],
        [[0, 0, 0]],
    )
    with pytest.raises(StructureValidationError, match="disordered"):
        parse_structure(structure)
