# reALIGNN

This repository is a refactoring of the ALIGNN model from [Choudhary and DeCost](https://github.com/usnistgov/alignn).
Please cite [their paper](https://www.nature.com/articles/s41524-021-00650-1) if you use this library.
It keeps ALIGNN's alternating atom/bond/angle message passing while replacing DGL 
and `jarvis-tools` with PyTorch Geometric, native PyTorch indexed reductions, and 
a pymatgen structure input.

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
and PyG 2.8.

Installation example for Cuda 13:
```console
conda create --name realignn python=3.12 -y
conda activate realignn

# Install the tested CUDA 13 PyTorch build.
python -m pip install torch==2.12.0 \
  --index-url https://download.pytorch.org/whl/cu130

# Clone and install reALIGNN with development dependencies.
mkdir -p ~/src
git clone https://github.com/mattheww98/realignn.git ~/src/realignn
cd ~/src/realignn
python -m pip install -e '.[dev]'

# Verify the installation.
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
realignn-train --help
pytest
```

## Train and predict

`config.json` is an example config file. Scaling statistics are fitted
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

The executed Fabini evaluation notebook at
`fabini_example/evaluate_fabini.ipynb` includes split metrics, loss and parity
plots, checkpoint reconstruction, and CIF inference. Install its optional
kernel and plotting dependencies with `python -m pip install -e '.[notebook]'`.

### Training example
See [fabini_example](./fabini_example) for an example of training on a scalar 
regression target: training the model to predict Spectroscopic
Limited Maximum Efficiency (SLME) values from [Fabini et al.](https://pubs.acs.org/doi/full/10.1021/acs.chemmater.8b04542)
## Current release boundary

The implemented milestone covers deterministic periodic radius/fixed-neighbor
graphs, explicit triplets, scalar and multi-output regression, classification,
feature/target scaling, caching, checkpoints, and training. Force and stress
labels are represented by the dataset, but conservative differentiable
force/stress heads and conversion of historical DGL checkpoints are not yet 
included.
