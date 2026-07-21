from realignn.inference import predict_structure_records
from realignn.models.alignn import ALIGNN
from realignn.models.config import (
    FeatureConfig,
    GraphConfig,
    ModelConfig,
    ProjectConfig,
)
from realignn.training.checkpoint import save_checkpoint


def test_checkpoint_inference_from_structure_dictionary(tmp_path, silicon):
    graph_config = GraphConfig(strategy="fixed", cutoff=3, max_neighbors=6)
    feature_config = FeatureConfig(radial_bins=4, angular_bins=4, radial_max=6)
    model_config = ModelConfig(
        hidden_features=8,
        embedding_features=4,
        alignn_layers=1,
        gcn_layers=0,
        normalization="layer",
    )
    config = ProjectConfig(
        graph=graph_config,
        features=feature_config,
        model=model_config,
    )
    model = ALIGNN(model_config, feature_config)
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, model=model, config=config)

    output = predict_structure_records(
        [{"id": "silicon", "structure": silicon.as_dict()}],
        checkpoint,
        device="cpu",
        batch_size=1,
    )

    assert output[0]["id"] == "silicon"
    assert len(output[0]["prediction"]) == 1
