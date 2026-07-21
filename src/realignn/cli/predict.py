"""Run inference from a self-describing ALIGNN checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from realignn.cli.common import load_json, resolve_device
from realignn.data.dataset import GraphDataset
from realignn.data.transforms import GraphBuilder
from realignn.models.alignn import ALIGNN
from realignn.models.config import ProjectConfig
from realignn.training.checkpoint import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("predictions.json"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ProjectConfig.model_validate(payload["config"])
    model = ALIGNN(config.model, config.features)
    load_checkpoint(args.checkpoint, model=model)
    device = resolve_device(args.device)
    model.to(device).eval()
    records = load_json(args.records)
    dataset = GraphDataset(records, GraphBuilder(config.graph, config.structure))
    loader = DataLoader(dataset, batch_size=config.training.batch_size, shuffle=False)
    predictions: list[list[float]] = []
    with torch.no_grad():
        for batch in loader:
            result = model.predict_physical(batch.to(device))
            predictions.extend(result.detach().cpu().tolist())
    output = [
        {"id": str(record.get("id", index)), "prediction": prediction}
        for index, (record, prediction) in enumerate(
            zip(records, predictions, strict=True)
        )
    ]
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)


if __name__ == "__main__":
    main()
