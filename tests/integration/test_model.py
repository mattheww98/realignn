import torch
from torch_geometric.data import Batch

from realignn.data.transforms import GraphBuilder
from realignn.models.alignn import ALIGNN
from realignn.models.config import FeatureConfig, GraphConfig, ModelConfig


def test_model_forward_and_batch_independence(silicon):
    graph = GraphBuilder(GraphConfig(strategy="fixed", cutoff=3, max_neighbors=6))(
        silicon, target=1.0
    )
    feature_config = FeatureConfig(radial_bins=8, angular_bins=8, radial_max=6)
    model_config = ModelConfig(
        hidden_features=16,
        embedding_features=8,
        alignn_layers=1,
        gcn_layers=1,
        normalization="layer",
    )
    model = ALIGNN(model_config, feature_config).eval()
    with torch.no_grad():
        single = model(graph)
        paired = model(Batch.from_data_list([graph, graph]))
    assert single.shape == (1, 1)
    assert paired.shape == (2, 1)
    assert torch.allclose(paired[0], single[0], atol=1e-6)
    assert torch.allclose(paired[1], single[0], atol=1e-6)


def test_classification_and_multi_output_shapes(silicon):
    graph = GraphBuilder(GraphConfig(strategy="fixed", cutoff=3, max_neighbors=6))(
        silicon
    )
    features = FeatureConfig(radial_bins=4, angular_bins=4, radial_max=6)
    shared = {
        "hidden_features": 8,
        "embedding_features": 4,
        "alignn_layers": 1,
        "gcn_layers": 0,
        "normalization": "layer",
    }
    classifier = ALIGNN(
        ModelConfig(task="classification", num_classes=3, **shared), features
    ).eval()
    multi_output = ALIGNN(ModelConfig(output_features=4, **shared), features).eval()
    with torch.no_grad():
        assert classifier(graph).shape == (1, 3)
        assert multi_output(graph).shape == (1, 4)
