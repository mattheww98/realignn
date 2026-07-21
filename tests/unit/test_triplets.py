import torch

from realignn.structures.triplets import build_triplets


def test_triplet_angle_convention():
    edge_index = torch.tensor([[0, 1], [1, 2]])
    edge_vec = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]])
    triplets = build_triplets(edge_index, edge_vec)
    assert torch.equal(triplets.edge_index, torch.tensor([[0], [1]]))
    assert torch.allclose(triplets.angle_cosine, torch.tensor([0.0]))


def test_backtracking_can_be_removed():
    edge_index = torch.tensor([[0, 1], [1, 0]])
    edge_vec = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0]])
    kept = build_triplets(edge_index, edge_vec, include_backtracking=True)
    removed = build_triplets(edge_index, edge_vec, include_backtracking=False)
    assert kept.edge_index.shape[1] == 2
    assert removed.edge_index.shape[1] == 0
