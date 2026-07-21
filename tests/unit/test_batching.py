import torch
from torch_geometric.data import Batch

from realignn.data.transforms import GraphBuilder
from realignn.models.config import GraphConfig


def test_triplet_indices_increment_by_edge_count(silicon):
    graph = GraphBuilder(GraphConfig(strategy="fixed", cutoff=3, max_neighbors=6))(
        silicon
    )
    batch = Batch.from_data_list([graph, graph])
    triplets = graph.triplet_edge_index.shape[1]
    edges = graph.edge_index.shape[1]
    assert torch.equal(
        batch.triplet_edge_index[:, triplets:], graph.triplet_edge_index + edges
    )
    assert batch.cell.shape == (2, 3, 3)
    assert torch.equal(batch.bond_batch[:edges], torch.zeros(edges, dtype=torch.long))
    assert torch.equal(batch.bond_batch[edges:], torch.ones(edges, dtype=torch.long))
