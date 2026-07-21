# reALIGNN

This repository is the implementation described by [`plan.md`](plan.md). It keeps
ALIGNN's alternating atom/bond/angle message passing while replacing DGL and
`jarvis-tools` with PyTorch Geometric, native PyTorch indexed reductions, and a
pymatgen input boundary.

The project lives in `/home/matthew/src/realignn`; the importable package uses
the standard `src/realignn` layout beneath that project root.

## Input records

The canonical dataset format is a JSON list containing pymatgen
`Structure.as_dict()` values:

```python
record = {
    "id": "material-123",
    "structure": structure.as_dict(),
    "target": -1.234,
}
```

Optional `atom_features`, `extra_features`, `atom_targets`, `forces`, and `stress`
fields are retained by the dataset. Disordered structures, dummy species,
duplicate sites, and invalid cells are rejected rather than silently modified.

## Installation

The pinned compatibility target in `pyproject.toml` is Python 3.12+, PyTorch 2.12,
and PyG 2.8. No `torch_scatter`, `torch_sparse`, `pyg_lib`, DGL, or JARVIS package
is required.

```console
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
```

Install the PyTorch wheel appropriate for the desired CUDA 13 runtime using the
official PyTorch index before installing this package.

## Train and predict

`config.json` is a resolved minimal configuration. Scaling statistics are fitted
only while iterating the training split and are saved as model buffers in the
checkpoint.

The training command prints graph-construction progress and periodic loss
statistics. Configure the reporting interval with
`training.log_every_n_epochs` (default: `5`).

Validation-loss early stopping is controlled by
`training.early_stopping_patience`. Set it to a positive number to stop after
that many consecutive epochs without improvement; leave it `null` to disable
early stopping. When enabled, the best validation weights are restored before
the checkpoint is written.

```console
realignn-preprocess records.json --config config.json --cache graph_cache
realignn-train records.json --config config.json --output runs/example
realignn-predict records.json runs/example/checkpoint.pt --output predictions.json
```

Model internals expose `forward_tensors`, while the public forward method accepts
PyG `Data` or `Batch`. Predictions from `predict_physical` are inverse transformed
to physical target units.

## Current release boundary

The implemented milestone covers deterministic periodic radius/fixed-neighbor
graphs, explicit triplets, scalar and multi-output regression, classification,
feature/target scaling, caching, checkpoints, and training. Force and stress
labels are represented by the dataset, but conservative differentiable
force/stress heads and conversion of historical DGL checkpoints remain later
milestones as specified in the plan.

This is a refactor of the ALIGNN architecture introduced by Choudhary and DeCost.
The original project and paper should be cited in scientific work.
