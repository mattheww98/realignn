from realignn.inference import normalize_structure_records


def test_normalizes_supported_structure_json_shapes(silicon):
    structure = silicon.as_dict()

    single = normalize_structure_records(structure)
    listed = normalize_structure_records([structure])
    canonical = normalize_structure_records([{"id": "silicon", "structure": structure}])
    mapped = normalize_structure_records({"silicon": structure})

    assert single[0]["id"] == "structure-0"
    assert listed[0]["id"] == "structure-0"
    assert canonical[0]["id"] == "silicon"
    assert mapped[0]["id"] == "silicon"
