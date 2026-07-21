# ALIGNN Refactor Plan

## 1. Project Goal

Build a clean, maintainable refactor of ALIGNN that:

- Uses a modern Python and PyTorch stack.
- Supports CUDA 13 through standard PyTorch distributions.
- Replaces DGL with PyTorch Geometric and native PyTorch tensor operations.
- Accepts `pymatgen.core.Structure` dictionaries as the canonical structure input.
- Removes the runtime dependency on `jarvis-tools`.
- Provides built-in, leakage-safe feature and target scaling.
- Preserves the core ALIGNN architecture and its atom-bond-angle message-passing semantics.
- Establishes numerical parity with the original implementation before introducing architectural changes.

The refactor should separate structure parsing, graph construction, model computation, preprocessing, and training infrastructure so that each can be tested independently.

---

## 2. Primary Technical Decisions

### 2.1 Graph framework

Use PyTorch Geometric for:

- `Data` and `Batch` graph containers.
- Graph batching and data loading.
- Batch assignment vectors.
- Global pooling.
- Optional graph utilities where their semantics match ALIGNN.

Use native PyTorch tensor operations for:

- Edge-gated message passing.
- Scatter/sum aggregation using `index_add_` or `scatter_reduce_`.
- Periodic neighbour-list processing.
- Bond-triplet construction.
- Angle calculation.
- The ALIGNN line-graph update.

Do not make optional compiled PyG packages such as `torch_scatter`, `torch_sparse`, or `pyg_lib` mandatory. They may later be offered as optional performance extras.

### 2.2 Structure representation

Use pymatgen as the public structure API.

The canonical serialized input is a dictionary produced by:

```python
structure.as_dict()
```

Structures are reconstructed at the data boundary with:

```python
from pymatgen.core import Structure

structure = Structure.from_dict(structure_dict)
```

Internally, graph construction should consume either:

- A `pymatgen.core.Structure`, or
- A mapping compatible with `Structure.from_dict`.

The dataset layer should normalize both forms immediately, so the graph builder and model do not need to handle multiple structure formats.

### 2.3 Compatibility target

Initial supported environment:

- Python 3.12 or newer.
- A PyTorch release with official CUDA 13 wheels.
- PyTorch Geometric installed without mandatory third-party CUDA extensions.
- NumPy 2.x.
- Pydantic 2.x.

Pin an exact, tested compatibility matrix in CI rather than allowing unconstrained combinations.

A conservative first target is:

```toml
requires-python = ">=3.12,<3.15"

dependencies = [
    "torch>=2.12,<2.13",
    "torch-geometric>=2.8,<2.9",
    "pymatgen",
    "numpy>=2.0",
    "scipy",
    "pydantic>=2",
]
```

The final version constraints should be verified against the available CUDA 13 PyTorch and PyG releases when packaging begins.

---

## 3. Scope

### In scope

- Scalar graph-level regression.
- Graph-level classification.
- Multi-output graph-level regression.
- Atom-wise outputs where required by existing ALIGNN use cases.
- Force, stress, and energy prediction after the graph-level implementation is stable.
- Periodic crystal structures represented by pymatgen.
- Radius-based and fixed-neighbour graph construction.
- Directed, periodic-image-resolved edges.
- Explicit bond-triplet connectivity.
- Training-only fitting of feature and target scalers.
- Modern packaging, typing, tests, documentation, and CI.

### Initially out of scope

- Exact compatibility with every historical ALIGNN configuration.
- Loading DGL graph cache files directly.
- Loading original checkpoints without a conversion step.
- Supporting both JARVIS and pymatgen structure representations throughout the codebase.
- Reproducing undocumented training-script side effects.
- Requiring optional PyG compiled extensions.
- Architectural changes beyond those needed to remove DGL and cleanly modularize the implementation.

---

## 4. Proposed Package Structure

```text
/home/matthew/src/realignn/
    pyproject.toml
    src/
      realignn/
        __init__.py

        structures/
            parsing.py
            neighbors.py
            periodic.py
            triplets.py

        data/
            graph_data.py
            dataset.py
            transforms.py
            scaling.py
            cache.py

        nn/
            radial_basis.py
            edge_gated_conv.py
            alignn_layer.py
            pooling.py

        models/
            alignn.py
            heads.py
            config.py

        training/
            trainer.py
            losses.py
            metrics.py
            checkpoint.py
            distributed.py

        cli/
            train.py
            predict.py
            preprocess.py

    tests/
        unit/
        integration/
        parity/
        performance/
```

The model implementation should not depend directly on pymatgen. Pymatgen belongs in the structure-to-graph preprocessing layer.

---

## 5. Canonical Input Schema

### 5.1 Dataset record

Use a plain mapping for each sample:

```python
{
    "id": "material-123",
    "structure": structure.as_dict(),
    "target": -1.234,
}
```

Optional fields may include:

```python
{
    "atom_targets": [...],
    "forces": [...],
    "stress": [...],
    "extra_features": [...],
    "metadata": {...},
}
```

Use configurable field names in the dataset configuration, but normalize records to an internal typed representation.

### 5.2 Pymatgen dictionary requirements

The structure dictionary should preserve:

- Lattice matrix.
- Atomic species.
- Fractional coordinates.
- Site properties.
- Oxidation states where present.
- Partial occupancies where present.

The preprocessing layer should explicitly define policies for:

- Disordered structures.
- Dummy species.
- Oxidation-state-decorated species.
- Structures with partial occupancy.
- Invalid or zero-volume cells.
- Duplicate sites.
- Very large unit cells.

For the first release, disordered structures should either be rejected with a clear error or resolved by a user-selected preprocessing policy. They should not be silently modified.

### 5.3 Public parsing API

```python
from collections.abc import Mapping
from pymatgen.core import Structure

def parse_structure(value: Structure | Mapping) -> Structure:
    if isinstance(value, Structure):
        return value
    if isinstance(value, Mapping):
        return Structure.from_dict(dict(value))
    raise TypeError(...)
```

Validation errors should include the sample identifier and the failing field.

---

## 6. Graph Data Model

Use a custom PyG `Data` subclass or a documented field convention.

Suggested fields:

```python
data.z                    # [N] atomic numbers
data.atom_features        # [N, F_atom]
data.pos                  # [N, 3] Cartesian coordinates
data.frac_coords          # [N, 3]
data.cell                 # [1, 3, 3]
data.edge_index           # [2, E]
data.edge_vec             # [E, 3] source-to-destination displacement
data.edge_length          # [E]
data.cell_offset          # [E, 3] periodic image offsets
data.triplet_edge_index   # [2, T], indexes into bonds
data.angle_cosine         # [T]
data.y                    # graph target
data.sample_id            # non-tensor metadata where appropriate
```

For batched data:

- PyG should generate the atom-level `batch` vector.
- A separate bond-level batch vector can be derived from the source atom of each edge.
- A triplet-level batch vector can be derived from either participating bond.
- Cell tensors should batch without concatenating their matrix dimensions incorrectly.

If a custom `Data` subclass is used, implement and test `__inc__` for fields whose indices refer to edges rather than atoms, especially `triplet_edge_index`.

---

## 7. Periodic Graph Construction

### 7.1 Neighbour strategies

Implement two explicit strategies:

1. **Radius graph**
   - Include all neighbours within a cutoff.
   - Respect periodic boundary conditions.
   - Store periodic image offsets.
   - Exclude zero-distance self interactions unless intentionally configured.

2. **Fixed-neighbour graph**
   - Select at least `max_neighbors` per atom.
   - Include complete distance shells at the boundary to avoid arbitrary symmetry breaking.
   - Increase the search radius deterministically if too few neighbours are found.

Use pymatgen neighbour-list functionality as the reference implementation initially. A pure tensor or optimized implementation can be introduced later behind the same interface.

### 7.2 Directed edge convention

Represent every physical bond as directed edges when required by ALIGNN:

```text
i -> j
j -> i
```

The edge displacement must always follow the declared source-to-destination convention.

Document and test:

```python
edge_vec[e] = position(dst + periodic_image) - position(src)
```

Do not infer reciprocal edges by simply negating vectors unless periodic image offsets are handled consistently.

### 7.3 Deterministic ordering

Graph construction must be deterministic for a fixed structure and configuration.

Sort edges using a stable key such as:

```text
source atom, destination atom, cell offset, distance
```

Deterministic ordering simplifies caching, parity tests, checkpoint debugging, and reproducibility.

---

## 8. Explicit Triplet and Line-Graph Representation

Do not depend on a generic line-graph transform for core model semantics.

Construct triplets explicitly from directed bonds:

```text
a -> b -> c
```

A triplet connects bond `a -> b` to bond `b -> c`.

Store this as:

```python
triplet_edge_index = torch.stack([incoming_bond_ids, outgoing_bond_ids])
```

The angle at atom `b` is computed from:

```python
r_ba = -edge_vec[a_to_b]
r_bc = edge_vec[b_to_c]
cosine = dot(r_ba, r_bc) / (norm(r_ba) * norm(r_bc))
```

Clamp the result to `[-1, 1]`.

Decide explicitly whether immediate backtracking triplets such as `a -> b -> a` are retained. Match the original ALIGNN semantics during the parity phase.

Triplet construction should be implemented independently of PyG so it can be tested from raw tensors.

---

## 9. Model Refactor

### 9.1 Edge-gated convolution

Reimplement the DGL message-passing operation directly using tensor indexing and indexed reductions.

The layer should receive:

```python
x: Tensor
edge_index: LongTensor
edge_attr: Tensor
```

It should return updated node and edge features:

```python
x_out, edge_attr_out
```

Use:

- Source and destination node projections.
- Edge projection.
- Sigmoid gates.
- Weighted sum aggregation.
- Gate normalization with a small epsilon.
- Residual connections.
- Configurable normalization.

Avoid mutating graph container fields inside the layer.

### 9.2 ALIGNN layer

An ALIGNN layer consists of:

1. Edge-gated convolution on the atom graph.
2. Edge-gated convolution on the bond-triplet graph.

Tensor interface:

```python
x, edge_features = atom_conv(
    x,
    edge_index,
    edge_features,
)

edge_features, angle_features = bond_conv(
    edge_features,
    triplet_edge_index,
    angle_features,
)
```

### 9.3 Model boundary

The public model may accept a PyG `Data` or `Batch`, but it should unpack fields immediately and pass tensors to internal modules.

```python
def forward(self, data: Data) -> Tensor:
    return self.forward_tensors(
        atom_features=data.atom_features,
        edge_index=data.edge_index,
        edge_vec=data.edge_vec,
        triplet_edge_index=data.triplet_edge_index,
        angle_cosine=data.angle_cosine,
        batch=data.batch,
    )
```

This keeps the neural-network implementation portable and easier to compile, test, and benchmark.

### 9.4 Pooling

Use graph-level pooling based on the PyG batch vector:

- Mean pooling for original ALIGNN parity.
- Sum pooling as an optional configuration for extensive properties.
- Optional atom-count normalization for property-specific heads.

The pooling strategy must be explicit in the model configuration.

---

## 10. Atomic and Geometric Features

### 10.1 Atomic representation

Remove the JARVIS atom-feature lookup dependency.

Support at least:

1. Learned embedding from atomic number.
2. A small pymatgen-derived or internally maintained elemental descriptor table.
3. User-provided per-site features.

The recommended default is a learned atomic-number embedding. It avoids hard-coding a large legacy descriptor matrix and does not require scaling categorical atomic numbers.

For compatibility experiments, a documented legacy-style feature table may be supplied separately.

### 10.2 Bond features

Use bond length as the primary scalar input to a radial basis expansion.

Configuration should include:

- Cutoff.
- Number of radial basis functions.
- Basis type.
- Minimum and maximum radius.
- Envelope function.
- Whether distances are recomputed from positions during forward passes.

### 10.3 Angle features

Use bond-angle cosine as input to an angular basis expansion.

Configuration should include:

- Number of angular basis functions.
- Basis type.
- Whether the cosine or angle in radians is expanded.

Match original ALIGNN behaviour first, then evaluate alternatives separately.

---

## 11. Feature and Target Scaling

### 11.1 General rules

All learned scaling statistics must be fitted using the training split only.

Statistics must be:

- Stored as tensors.
- Registered as model or preprocessing buffers where appropriate.
- Saved inside checkpoints.
- Restored automatically for evaluation and inference.
- Versioned with the preprocessing configuration.

### 11.2 Atomic features

- Do not scale integer atomic numbers.
- Do not scale embedding indices.
- Scale continuous handcrafted descriptors feature-wise.
- Clamp near-zero standard deviations.
- Record which columns were excluded or treated as categorical.

### 11.3 Geometric features

Do not standardize bond lengths before radial basis expansion by default.

Do not standardize angle cosines before angular basis expansion by default.

Scaling can be enabled experimentally, but it should not be the default because the basis expansions already define the feature domain.

### 11.4 Targets

Enable target standardization by default for regression.

Store:

```python
target_mean
target_scale
```

Train on scaled targets and inverse-transform predictions before:

- Reporting metrics.
- Exporting predictions.
- Comparing against physical targets.

Support independent scaling per output for multi-target regression.

### 11.5 Extra graph-level features

Scale continuous extra features using training-set statistics and concatenate them after graph pooling or through a separate embedding branch.

Do not duplicate graph-level features across atoms merely to make them compatible with a graph container.

---

## 12. Dataset and Caching

### 12.1 Dataset responsibilities

The dataset layer should:

- Parse pymatgen structure dictionaries.
- Validate records.
- Construct or load graph tensors.
- Attach targets and metadata.
- Apply deterministic preprocessing.
- Avoid fitting global statistics inside `__getitem__`.

### 12.2 Preprocessing workflow

Recommended workflow:

```text
raw records
    -> validate pymatgen dictionaries
    -> split train/validation/test
    -> build deterministic graphs
    -> fit scalers on training split
    -> save graph cache and preprocessing metadata
    -> train
```

### 12.3 Cache format

Do not use DGL serialization.

Candidate formats:

- `torch.save` with versioned plain tensor dictionaries.
- PyG `InMemoryDataset` processed files.
- LMDB containing tensor dictionaries.
- Safetensors for immutable tensor-only graph records, with separate metadata.

Cache keys should include:

- Structure content hash.
- Graph-construction configuration.
- Feature configuration.
- Code/schema version.

A changed cutoff, neighbour strategy, atom-feature scheme, or triplet policy must invalidate the cache.

---

## 13. Configuration

Use typed Pydantic 2 models or dataclasses for configuration.

Separate configuration domains:

```text
StructureConfig
GraphConfig
FeatureConfig
ModelConfig
ScalingConfig
TrainingConfig
RuntimeConfig
```

Avoid one large configuration object with unrelated fields.

Every checkpoint should contain:

- Fully resolved configuration.
- Model state.
- Optimizer and scheduler state when applicable.
- Scaling statistics.
- Dataset split identifiers.
- Package versions.
- Git commit.
- Graph-cache schema version.

---

## 14. Migration Strategy

### Phase 0: Reference capture

- Freeze a known-good original ALIGNN environment.
- Select small representative structures and datasets.
- Export graph connectivity, displacement vectors, line-graph connectivity, angle cosines, intermediate activations, and final predictions.
- Record original training and inference behaviour.
- Identify undocumented edge cases.

### Phase 1: Project skeleton

- Create modern `pyproject.toml` packaging.
- Add linting, formatting, typing, and test infrastructure.
- Establish CPU CI.
- Add a CUDA 13 CI or scheduled GPU validation path.
- Define configuration models and public APIs.

### Phase 2: Pymatgen input layer

- Implement `Structure` and dictionary parsing.
- Define validation and disorder policies.
- Add representative structure fixtures.
- Add round-trip tests using `Structure.as_dict()` and `Structure.from_dict()`.

### Phase 3: Graph construction

- Implement periodic radius graphs.
- Implement fixed-neighbour graphs.
- Implement deterministic directed-edge ordering.
- Implement periodic offsets and displacement vectors.
- Add invariance tests under lattice translations and equivalent site ordering.

### Phase 4: Triplet construction

- Implement explicit bond-triplet indexing.
- Compute angle cosines.
- Compare against the original DGL line graphs on reference structures.
- Test batched index increments.

### Phase 5: Core model

- Port radial and angular basis layers.
- Implement native PyTorch edge-gated convolution.
- Implement ALIGNN layers.
- Implement graph pooling and output heads.
- Establish forward-pass parity.

### Phase 6: Scaling and training

- Implement train-only scaler fitting.
- Add target inverse transformation.
- Implement a clean training loop.
- Add mixed precision, gradient accumulation, checkpointing, and DDP as separate runtime features.
- Ensure preprocessing state is included in checkpoints.

### Phase 7: Dataset migration and benchmarking

- Convert selected JARVIS datasets to records containing pymatgen dictionaries, or load equivalent data from a pymatgen-compatible source.
- Compare training curves and test metrics.
- Benchmark preprocessing, data loading, GPU throughput, and memory.
- Profile native PyTorch aggregation before considering optional PyG extensions.

### Phase 8: Force and stress support

- Ensure geometric quantities can remain differentiable where required.
- Recompute displacement-dependent features during forward passes when predicting forces.
- Validate energy conservation and autograd behaviour.
- Add stress conventions and unit tests.
- Keep this work separate from initial graph-level parity.

### Phase 9: Release

- Publish migration documentation.
- Document the pymatgen input schema.
- Provide example training and inference commands.
- Provide a checkpoint conversion tool if feasible.
- Release an initial stable compatibility matrix.
- Retain proper attribution to the original ALIGNN project and paper.

---

## 15. Testing Strategy

### 15.1 Unit tests

Test:

- Pymatgen dictionary parsing.
- Species and oxidation-state handling.
- Periodic neighbour finding.
- Edge displacement conventions.
- Reciprocal edge construction.
- Deterministic edge ordering.
- Triplet construction.
- Angle cosine calculation.
- Batch index increments.
- Indexed aggregation.
- Scaling and inverse scaling.
- Configuration serialization.

### 15.2 Parity tests

For frozen reference samples, compare:

- Number of atoms.
- Number of directed edges.
- Edge connectivity.
- Bond lengths.
- Periodic image offsets.
- Number of triplets.
- Triplet connectivity.
- Angle cosines.
- RBF outputs.
- Layer outputs.
- Final predictions.

Use explicit tolerances and document any expected differences caused by neighbour ordering or numerical kernels.

### 15.3 Invariance tests

Verify:

- Atom permutation invariance.
- Periodic translation invariance.
- Global translation invariance.
- Rotation invariance for scalar outputs.
- Batch composition independence.
- Equivalent pymatgen serialization round trips.

### 15.4 Training tests

Include:

- Overfitting a tiny dataset.
- Restarting from a checkpoint.
- Correct inverse-scaled metrics.
- CPU/GPU agreement within tolerance.
- Mixed-precision smoke tests.
- Distributed sampler correctness.

### 15.5 Performance tests

Measure:

- Structure-to-graph preprocessing time.
- Cache read throughput.
- Samples per second.
- GPU utilization.
- Peak memory.
- Scaling with atoms, edges, and triplets.

Do not optimize until profiling identifies an actual bottleneck.

---

## 16. CI Matrix

Suggested jobs:

```text
Python 3.12 + CPU
Python 3.13 + CPU
Latest supported Python + CPU
Pinned PyTorch/PyG + CUDA 13
Formatting and linting
Static typing
Documentation build
Parity regression suite
```

Use exact dependency pins for the CUDA job.

Add a separate allowed-to-fail job for newer PyTorch and PyG versions before promoting them to supported status.

---

## 17. Risks and Mitigations

### Line-graph semantic mismatch

**Risk:** Generic PyG line-graph behaviour may coalesce reciprocal edges or alter edge identity.

**Mitigation:** Use explicit bond-triplet indices and parity-test them against the original DGL implementation.

### Pymatgen neighbour-list differences

**Risk:** Pymatgen and JARVIS may return different neighbours at cutoff or shell boundaries.

**Mitigation:** Define the desired mathematical graph independently, use tolerances consistently, sort deterministically, and document intentional differences.

### Disordered structures

**Risk:** Partial occupancies and mixed species do not map directly to one atomic number.

**Mitigation:** Reject them initially or require an explicit resolution policy. Never silently select a species.

### Batched edge-index references

**Risk:** PyG automatically increments atom indices but does not know that triplet indices refer to edges.

**Mitigation:** Implement a custom `Data.__inc__` method and targeted batching tests.

### CUDA extension compatibility

**Risk:** Optional PyG packages may lag new PyTorch/CUDA releases.

**Mitigation:** Keep the required implementation on core PyTorch operations and make compiled extensions optional.

### Numerical parity

**Risk:** Reduction order, normalization, and neighbour ordering may change numerical results.

**Mitigation:** Capture reference tensors, compare layer-by-layer, and distinguish semantic mismatches from floating-point differences.

### Checkpoint compatibility

**Risk:** Parameter names and graph semantics may prevent direct loading of old checkpoints.

**Mitigation:** Preserve layer shapes where practical and provide an explicit state-dictionary conversion script rather than implicit compatibility.

---

## 18. Definition of Done for the Initial Release

The initial release is complete when:

- A dataset of pymatgen `Structure.as_dict()` records can be trained without JARVIS or DGL.
- Graph construction supports periodic radius and fixed-neighbour strategies.
- Directed bonds, periodic offsets, triplets, and angle cosines are deterministic.
- The model runs using PyTorch, PyG containers, and no mandatory third-party CUDA extension.
- The tested GPU environment uses CUDA 13.
- Feature and target scalers are fitted only on the training split and stored in checkpoints.
- Scalar regression and classification are supported.
- Forward-pass outputs match the reference implementation within documented tolerances.
- Training metrics on at least one benchmark dataset are comparable to the original implementation.
- CPU and CUDA tests pass.
- Installation, training, inference, input schema, and migration behaviour are documented.

---

## 19. Recommended First Milestone

The first milestone should be a minimal end-to-end parity path:

1. Read a list of records containing pymatgen structure dictionaries.
2. Build deterministic atom edges and bond triplets.
3. Batch them with PyG.
4. Run one ALIGNN model for scalar regression.
5. Fit and persist target scaling.
6. Train on a small dataset.
7. Compare graphs, intermediate tensors, and predictions against frozen original ALIGNN outputs.

Only after this path is stable should the project add force fields, stress prediction, alternative atomic descriptors, optimized neighbour kernels, or optional PyG accelerators.
