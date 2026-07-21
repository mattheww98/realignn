import torch

from realignn.data.scaling import StandardScaler
from realignn.models.alignn import ALIGNN
from realignn.models.config import FeatureConfig, ModelConfig, ProjectConfig
from realignn.training.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_restores_model_and_scaling(tmp_path):
    model_config = ModelConfig(
        hidden_features=8,
        embedding_features=4,
        alignn_layers=0,
        gcn_layers=0,
        normalization="layer",
    )
    feature_config = FeatureConfig(radial_bins=4, angular_bins=4)
    config = ProjectConfig(model=model_config, features=feature_config)
    model = ALIGNN(model_config, feature_config)
    model.set_target_scaler(StandardScaler(1).fit(torch.tensor([[1.0], [3.0]])))
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        model=model,
        config=config,
        split_ids={"train": ["a"], "validation": [], "test": ["b"]},
        training_summary={"epochs_completed": 4, "stopped_early": True},
    )
    restored = ALIGNN(model_config, feature_config)
    payload = load_checkpoint(path, model=restored)
    assert payload["split_ids"]["train"] == ["a"]
    assert payload["training_summary"]["stopped_early"] is True
    assert bool(restored.target_scaler.fitted)
    assert torch.equal(restored.target_scaler.mean, model.target_scaler.mean)
