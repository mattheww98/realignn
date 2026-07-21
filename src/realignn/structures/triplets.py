"""Explicit bond-triplet construction independent of PyG."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Triplets:
    edge_index: torch.Tensor
    angle_cosine: torch.Tensor


def build_triplets(
    edge_index: torch.Tensor,
    edge_vec: torch.Tensor,
    *,
    include_backtracking: bool = True,
    epsilon: float = 1.0e-12,
) -> Triplets:
    """Connect bonds ``a -> b`` and ``b -> c`` and compute angles at ``b``."""
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    if edge_vec.shape != (edge_index.shape[1], 3):
        raise ValueError("edge_vec must have shape [E, 3]")
    source, destination = edge_index
    outgoing_by_atom: dict[int, list[int]] = {}
    for edge_id, atom in enumerate(source.tolist()):
        outgoing_by_atom.setdefault(atom, []).append(edge_id)
    incoming: list[int] = []
    outgoing: list[int] = []
    source_list = source.tolist()
    destination_list = destination.tolist()
    for first, middle in enumerate(destination_list):
        for second in outgoing_by_atom.get(middle, []):
            if (
                not include_backtracking
                and destination_list[second] == source_list[first]
            ):
                continue
            incoming.append(first)
            outgoing.append(second)
    if not incoming:
        return Triplets(
            edge_index=torch.empty((2, 0), dtype=torch.long, device=edge_index.device),
            angle_cosine=edge_vec.new_empty((0,)),
        )
    triplet_edge_index = torch.tensor(
        [incoming, outgoing], dtype=torch.long, device=edge_index.device
    )
    left = -edge_vec[triplet_edge_index[0]]
    right = edge_vec[triplet_edge_index[1]]
    denominator = left.norm(dim=-1) * right.norm(dim=-1)
    if torch.any(denominator <= epsilon):
        raise ValueError("cannot compute an angle from a zero-length edge")
    cosine = (left * right).sum(dim=-1) / denominator.clamp_min(epsilon)
    return Triplets(triplet_edge_index, cosine.clamp(-1.0, 1.0))
