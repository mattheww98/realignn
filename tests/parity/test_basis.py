import torch

from realignn.nn.radial_basis import GaussianBasis


def test_rbf_matches_original_alignn_definition():
    basis = GaussianBasis(0.0, 2.0, 3)
    values = torch.tensor([0.0, 1.0, 2.0])
    centers = torch.tensor([0.0, 1.0, 2.0])
    expected = torch.exp(-((values[:, None] - centers[None, :]) ** 2))
    assert torch.allclose(basis(values), expected)
