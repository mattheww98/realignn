"""Terminal presentation helpers for command-line workflows."""

import sys

from torch.utils.data import Dataset

from realignn.data.dataset import GraphDataset
from realignn.data.graph_data import ALIGNNData

BANNER = r"""
            _    _     ___ ____ _   _ _   _
 _ __ ___  / \  | |   |_ _/ ___| \ | | \ | |
| '__/ _ \/ _ \ | |    | | |  _|  \| |  \| |
| | |  __/ ___ \| |___ | | |_| | |\  | |\  |
|_|  \___/_/   \_\_____|___\____|_| \_|_| \_|
                       reALIGNN
"""

ATTRIBUTION = (
    "Pytorch geometric and pymatgen implementation of ALIGNN model from "
    "Choudhary et al. [usnistgov/alignn](https://github.com/usnistgov/alignn)"
)


def print_banner() -> None:
    print(BANNER)
    print(ATTRIBUTION)
    print()


def _progress_line(completed: int, total: int, width: int = 36) -> str:
    fraction = completed / total
    filled = min(width, int(width * fraction))
    bar = "#" * filled + "-" * (width - filled)
    return f"Constructing graphs [{bar}] {completed}/{total} ({fraction:6.1%})"


class MaterializedGraphDataset(Dataset[ALIGNNData]):
    """In-memory fallback used when no persistent graph cache is configured."""

    def __init__(self, graphs: list[ALIGNNData]) -> None:
        self.graphs = graphs

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, index: int) -> ALIGNNData:
        return self.graphs[index]


def prepare_graphs(
    dataset: GraphDataset,
) -> Dataset[ALIGNNData]:
    """Build/cache every graph while displaying bounded terminal progress.

    Without a persistent graph cache, the materialized graphs are returned so
    training does not immediately repeat the expensive construction work.
    """
    total = len(dataset)
    materialized: list[ALIGNNData] = []
    interactive = sys.stdout.isatty()
    report_step = max(1, total // 10)
    for index in range(total):
        graph = dataset[index]
        if dataset.cache is None:
            materialized.append(graph)
        completed = index + 1
        if interactive:
            print(f"\r{_progress_line(completed, total)}", end="", flush=True)
        elif completed == 1 or completed == total or completed % report_step == 0:
            print(_progress_line(completed, total), flush=True)
    if interactive:
        print()
    return (
        dataset if dataset.cache is not None else MaterializedGraphDataset(materialized)
    )
