"""PyG data model with edge-relative triplet batching semantics."""

from typing import Any

import torch
from torch_geometric.data import Data


class ALIGNNData(Data):
    """A crystal graph whose triplet indices reference atom-graph edges."""

    def __inc__(self, key: str, value: Any, *args: Any, **kwargs: Any) -> Any:
        if key == "triplet_edge_index":
            return self.num_edges
        return super().__inc__(key, value, *args, **kwargs)

    @property
    def bond_batch(self) -> torch.Tensor:
        """Graph assignment for each directed bond in a batch."""
        if not hasattr(self, "batch") or self.batch is None:
            return self.edge_index.new_zeros(self.num_edges)
        return self.batch[self.edge_index[0]]

    @property
    def triplet_batch(self) -> torch.Tensor:
        """Graph assignment for each triplet in a batch."""
        if self.triplet_edge_index.shape[1] == 0:
            return self.edge_index.new_empty((0,))
        return self.bond_batch[self.triplet_edge_index[0]]
