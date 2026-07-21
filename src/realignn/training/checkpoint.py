"""Self-describing checkpoint persistence."""

import importlib.metadata
import subprocess
from pathlib import Path
from typing import Any

import torch

from realignn.data.cache import CACHE_SCHEMA_VERSION
from realignn.models.config import ProjectConfig
from realignn.version import __version__


def _git_commit(directory: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def package_versions() -> dict[str, str]:
    result = {"realignn": __version__}
    for package in ("torch", "torch-geometric", "pymatgen", "numpy", "pydantic"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "not-installed"
    return result


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    config: ProjectConfig,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    epoch: int = 0,
    split_ids: dict[str, list[str]] | None = None,
    training_summary: dict[str, Any] | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "graph_cache_schema_version": CACHE_SCHEMA_VERSION,
        "epoch": epoch,
        "config": config.model_dump(mode="json"),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer else None,
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "split_ids": split_ids or {},
        "training_summary": training_summary or {},
        "package_versions": package_versions(),
        "git_commit": _git_commit(Path.cwd()),
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported checkpoint schema")
    model.load_state_dict(payload["model_state"])
    if optimizer is not None and payload.get("optimizer_state") is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None and payload.get("scheduler_state") is not None:
        scheduler.load_state_dict(payload["scheduler_state"])
    return payload
