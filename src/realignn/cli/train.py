"""Train ALIGNN from pymatgen Structure.as_dict() JSON records."""

import argparse
import json
from pathlib import Path

from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from realignn.cli.common import load_config, load_json, resolve_device
from realignn.cli.progress import prepare_graphs, print_banner
from realignn.data.cache import GraphCache
from realignn.data.dataset import GraphDataset, split_indices
from realignn.data.transforms import GraphBuilder
from realignn.models.alignn import ALIGNN
from realignn.training.checkpoint import save_checkpoint
from realignn.training.trainer import Trainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="JSON list of dataset records")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print_banner()
    config = load_config(args.config)
    records = load_json(args.records)
    if not isinstance(records, list):
        raise TypeError("records JSON must contain a list")
    cache = GraphCache(config.runtime.cache_dir) if config.runtime.cache_dir else None
    raw_dataset = GraphDataset(
        records,
        GraphBuilder(config.graph, config.structure),
        cache=cache,
        feature_config=config.features,
    )
    dataset_size = len(raw_dataset)
    dataset = prepare_graphs(raw_dataset)
    train_ids, validation_ids, test_ids = split_indices(
        dataset_size,
        config.training.train_ratio,
        config.training.validation_ratio,
        config.training.test_ratio,
        seed=config.training.seed,
    )
    loader_options = {
        "batch_size": config.training.batch_size,
        "num_workers": config.runtime.num_workers,
        "pin_memory": config.runtime.pin_memory,
    }
    train_loader = DataLoader(
        Subset(dataset, train_ids), shuffle=True, **loader_options
    )
    validation_loader = (
        DataLoader(Subset(dataset, validation_ids), shuffle=False, **loader_options)
        if validation_ids
        else None
    )
    model = ALIGNN(config.model, config.features)
    trainer = Trainer(
        model,
        config.training,
        scaling_config=config.scaling,
        device=resolve_device(config.runtime.device),
    )
    history = trainer.fit(train_loader, validation_loader, progress=True)
    output_dir = args.output or config.runtime.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    identifiers = [str(record.get("id", index)) for index, record in enumerate(records)]
    split_names = {
        "train": [identifiers[index] for index in train_ids],
        "validation": [identifiers[index] for index in validation_ids],
        "test": [identifiers[index] for index in test_ids],
    }
    save_checkpoint(
        output_dir / "checkpoint.pt",
        model=model,
        optimizer=trainer.optimizer,
        config=config,
        epoch=trainer.epochs_completed,
        split_ids=split_names,
        training_summary={
            "epochs_completed": trainer.epochs_completed,
            "stopped_early": trainer.stopped_early,
            "best_epoch": trainer.best_epoch,
            "best_validation_loss": trainer.best_validation_loss,
        },
    )
    with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)


if __name__ == "__main__":
    main()
