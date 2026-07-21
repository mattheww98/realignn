import torch
from pymatgen.core import Lattice, Structure
from torch_geometric.data import Batch

from realignn.data.transforms import GraphBuilder
from realignn.models.alignn import ALIGNN
from realignn.models.config import FeatureConfig, GraphConfig, ModelConfig


def test_atom_permutation_and_periodic_translation_invariance():
    lattice = Lattice.cubic(5.64)
    original = Structure(lattice, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    permuted = Structure(
        lattice,
        ["Cl", "Na"],
        [[0.623, 0.713, 0.837], [0.123, 0.213, 0.337]],
    )
    builder = GraphBuilder(GraphConfig(strategy="fixed", cutoff=4, max_neighbors=8))
    graphs = [builder(original), builder(permuted)]
    model = ALIGNN(
        ModelConfig(
            hidden_features=16,
            embedding_features=8,
            alignn_layers=1,
            gcn_layers=1,
            normalization="layer",
        ),
        FeatureConfig(radial_bins=8, angular_bins=8, radial_max=6),
    ).eval()
    with torch.no_grad():
        prediction = model(Batch.from_data_list(graphs))
    assert torch.allclose(prediction[0], prediction[1], atol=1e-6)
