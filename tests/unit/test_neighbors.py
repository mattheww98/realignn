import torch

from realignn.models.config import GraphConfig
from realignn.structures.neighbors import build_neighbors


def test_fixed_neighbors_keep_complete_shell_and_vectors(silicon):
    graph = build_neighbors(
        silicon,
        GraphConfig(strategy="fixed", cutoff=3, max_neighbors=6),
    )
    assert graph.edge_index.shape == (2, 6)
    assert torch.allclose(graph.edge_length, torch.full((6,), 5.43))
    assert torch.allclose(graph.edge_vec.norm(dim=-1), graph.edge_length)
    expected = graph.cell_offset.to(graph.edge_vec) @ torch.tensor(
        silicon.lattice.matrix, dtype=graph.edge_vec.dtype
    )
    assert torch.allclose(graph.edge_vec, expected)


def test_radius_graph_is_deterministic(silicon):
    config = GraphConfig(strategy="radius", cutoff=5.5)
    first = build_neighbors(silicon, config)
    second = build_neighbors(silicon, config)
    assert torch.equal(first.edge_index, second.edge_index)
    assert torch.equal(first.cell_offset, second.cell_offset)
    assert torch.equal(first.edge_vec, second.edge_vec)
