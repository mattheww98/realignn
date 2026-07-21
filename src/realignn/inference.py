"""Checkpoint-driven inference for serialized pymatgen structures."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from pymatgen.core import Structure
from torch_geometric.loader import DataLoader

from realignn.data.dataset import GraphDataset
from realignn.data.transforms import GraphBuilder
from realignn.models.alignn import ALIGNN
from realignn.models.config import ProjectConfig
from realignn.training.checkpoint import load_checkpoint


def _is_structure_dict(value: Any) -> bool:
    return isinstance(value, Mapping) and "lattice" in value and "sites" in value


def normalize_structure_records(payload: Any) -> list[dict[str, Any]]:
    """Normalize supported JSON shapes to canonical inference records.

    Supported forms are a single ``Structure.as_dict()`` mapping, a list of
    those mappings, a list of ``{"id": ..., "structure": ...}`` records, or
    a mapping from user identifiers to structure mappings/records.
    """
    if _is_structure_dict(payload):
        raw_items: list[Any] = [payload]
        identifiers: list[str] = ["structure-0"]
    elif isinstance(payload, Mapping) and "structure" in payload:
        raw_items = [payload]
        identifiers = [str(payload.get("id", "structure-0"))]
    elif isinstance(payload, Mapping):
        identifiers = [str(identifier) for identifier in payload]
        raw_items = list(payload.values())
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        raw_items = list(payload)
        identifiers = [f"structure-{index}" for index in range(len(raw_items))]
    else:
        raise TypeError(
            "input must be a pymatgen structure dictionary, a list, or an ID mapping"
        )

    if not raw_items:
        raise ValueError("input contains no structures")

    records: list[dict[str, Any]] = []
    for index, (identifier, item) in enumerate(
        zip(identifiers, raw_items, strict=True)
    ):
        if isinstance(item, Mapping) and "structure" in item:
            structure = item["structure"]
            identifier = str(item.get("id", identifier))
        else:
            structure = item
        if not isinstance(structure, (Structure, Mapping)):
            raise TypeError(f"structure {index} ({identifier!r}) has an invalid value")
        records.append({"id": identifier, "structure": structure})
    return records


def load_trained_model(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "auto",
) -> tuple[ALIGNN, ProjectConfig, torch.device]:
    """Reconstruct a model, configuration, target scaler, and best weights."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = ProjectConfig.model_validate(checkpoint["config"])
    model = ALIGNN(config.model, config.features)
    load_checkpoint(checkpoint_path, model=model)
    resolved_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if str(device) == "auto"
        else torch.device(device)
    )
    return model.to(resolved_device).eval(), config, resolved_device


@torch.no_grad()
def predict_structure_records(
    records: Sequence[Mapping[str, Any]],
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "auto",
    batch_size: int | None = None,
) -> list[dict[str, Any]]:
    """Predict canonical records using preprocessing stored in a checkpoint."""
    normalized = normalize_structure_records(records)
    model, config, resolved_device = load_trained_model(checkpoint_path, device=device)
    dataset = GraphDataset(
        normalized,
        GraphBuilder(config.graph, config.structure),
        feature_config=config.features,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size or config.training.batch_size,
        shuffle=False,
    )
    results: list[dict[str, Any]] = []
    offset = 0
    for batch in loader:
        output = model.predict_physical(batch.to(resolved_device))
        if config.model.task == "classification":
            probabilities = torch.softmax(output, dim=-1).cpu()
            for row in probabilities:
                results.append(
                    {
                        "id": normalized[offset]["id"],
                        "predicted_class": int(row.argmax()),
                        "probabilities": row.tolist(),
                    }
                )
                offset += 1
        else:
            for row in output.cpu():
                results.append(
                    {"id": normalized[offset]["id"], "prediction": row.tolist()}
                )
                offset += 1
    return results
