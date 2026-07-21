import torch
from torch_geometric.loader import DataLoader

from realignn.data.dataset import GraphDataset
from realignn.data.transforms import GraphBuilder
from realignn.models.alignn import ALIGNN
from realignn.models.config import (
    FeatureConfig,
    GraphConfig,
    ModelConfig,
    ScalingConfig,
    TrainingConfig,
)
from realignn.training.trainer import EpochResult, Trainer


def test_one_epoch_fits_train_target_scaler(silicon):
    records = [
        {"id": "a", "structure": silicon.as_dict(), "target": 1.0},
        {"id": "b", "structure": silicon.as_dict(), "target": 3.0},
    ]
    dataset = GraphDataset(
        records,
        GraphBuilder(GraphConfig(strategy="fixed", cutoff=3, max_neighbors=6)),
    )
    loader = DataLoader(dataset, batch_size=2)
    model = ALIGNN(
        ModelConfig(
            hidden_features=8,
            embedding_features=4,
            alignn_layers=1,
            gcn_layers=0,
            normalization="layer",
        ),
        FeatureConfig(radial_bins=4, angular_bins=4, radial_max=6),
    )
    trainer = Trainer(model, TrainingConfig(epochs=1, batch_size=2))
    history = trainer.fit(loader)
    assert len(history) == 1
    assert bool(model.target_scaler.fitted)
    assert model.target_scaler.mean.item() == 2.0


def test_epoch_progress_respects_configured_interval(silicon, capsys):
    records = [
        {"id": "a", "structure": silicon.as_dict(), "target": 1.0},
        {"id": "b", "structure": silicon.as_dict(), "target": 3.0},
    ]
    dataset = GraphDataset(
        records,
        GraphBuilder(GraphConfig(strategy="fixed", cutoff=3, max_neighbors=6)),
    )
    loader = DataLoader(dataset, batch_size=2)
    model = ALIGNN(
        ModelConfig(
            hidden_features=8,
            embedding_features=4,
            alignn_layers=0,
            gcn_layers=0,
            normalization="layer",
        ),
        FeatureConfig(radial_bins=4, angular_bins=4, radial_max=6),
    )
    trainer = Trainer(
        model,
        TrainingConfig(epochs=3, batch_size=2, log_every_n_epochs=2),
    )
    trainer.fit(loader, progress=True)
    output = capsys.readouterr().out
    assert "Epoch 1/3" not in output
    assert "Epoch 2/3" in output
    assert "Epoch 3/3" in output


def test_early_stopping_uses_validation_loss_and_restores_best(
    silicon, capsys, monkeypatch
):
    model = ALIGNN(
        ModelConfig(
            hidden_features=8,
            embedding_features=4,
            alignn_layers=0,
            gcn_layers=0,
            normalization="layer",
        ),
        FeatureConfig(radial_bins=4, angular_bins=4, radial_max=6),
    )
    trainer = Trainer(
        model,
        TrainingConfig(
            epochs=10,
            early_stopping_patience=2,
            log_every_n_epochs=10,
        ),
        scaling_config=ScalingConfig(scale_targets=False),
    )
    validation_losses = iter([1.0, 0.8, 0.81, 0.82])
    training_epochs = 0
    tracked_parameter = next(model.parameters())

    def fake_run_epoch(loader, *, training):
        nonlocal training_epochs
        if training:
            training_epochs += 1
            with torch.no_grad():
                tracked_parameter.fill_(training_epochs)
        loss = 0.5 if training else next(validation_losses)
        return EpochResult(loss=loss, examples=2)

    monkeypatch.setattr(trainer, "run_epoch", fake_run_epoch)
    monkeypatch.setattr(trainer, "evaluate", lambda loader: {"mae": 1.0})
    history = trainer.fit([object()], [object()], progress=True)
    output = capsys.readouterr().out

    assert len(history) == 4
    assert trainer.epochs_completed == 4
    assert trainer.best_epoch == 2
    assert trainer.best_validation_loss == 0.8
    assert trainer.stopped_early
    assert tracked_parameter.flatten()[0].item() == 2.0
    assert "Early stopping at epoch 4" in output


def test_early_stopping_requires_validation_loader(silicon):
    model = ALIGNN(
        ModelConfig(
            hidden_features=8,
            embedding_features=4,
            alignn_layers=0,
            gcn_layers=0,
            normalization="layer",
        ),
        FeatureConfig(radial_bins=4, angular_bins=4, radial_max=6),
    )
    trainer = Trainer(model, TrainingConfig(early_stopping_patience=2))
    try:
        trainer.fit([object()])
    except ValueError as error:
        assert "validation loader" in str(error)
    else:
        raise AssertionError("early stopping accepted a missing validation loader")
