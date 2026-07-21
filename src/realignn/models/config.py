"""Typed configuration split by responsibility."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ConfigModel(BaseModel):
    """Base class with strict keys and JSON-friendly serialization."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class StructureConfig(ConfigModel):
    disorder_policy: Literal["reject"] = "reject"
    reject_dummy_species: bool = True
    reject_duplicate_sites: bool = True
    minimum_volume: float = Field(default=1.0e-8, gt=0)
    maximum_sites: int | None = Field(default=None, gt=0)


class GraphConfig(ConfigModel):
    strategy: Literal["radius", "fixed"] = "fixed"
    cutoff: float = Field(default=8.0, gt=0)
    max_neighbors: int = Field(default=12, gt=0)
    cutoff_step: float = Field(default=3.0, gt=0)
    maximum_cutoff: float = Field(default=64.0, gt=0)
    distance_tolerance: float = Field(default=1.0e-8, gt=0)
    shell_tolerance: float = Field(default=1.0e-6, ge=0)
    include_backtracking: bool = True

    @model_validator(mode="after")
    def validate_cutoffs(self) -> "GraphConfig":
        if self.maximum_cutoff < self.cutoff:
            raise ValueError("maximum_cutoff must be at least cutoff")
        return self


class FeatureConfig(ConfigModel):
    atom_features: Literal["embedding", "provided"] = "embedding"
    max_atomic_number: int = Field(default=118, ge=1)
    radial_basis: Literal["gaussian"] = "gaussian"
    radial_bins: int = Field(default=80, gt=0)
    radial_min: float = 0.0
    radial_max: float = Field(default=8.0, gt=0)
    radial_envelope: bool = False
    angular_basis: Literal["gaussian"] = "gaussian"
    angular_bins: int = Field(default=40, gt=0)
    angle_input: Literal["cosine", "radians"] = "cosine"
    provided_atom_features: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_provided_features(self) -> "FeatureConfig":
        if self.atom_features == "provided" and self.provided_atom_features is None:
            raise ValueError(
                "provided_atom_features is required when atom_features='provided'"
            )
        if self.radial_max <= self.radial_min:
            raise ValueError("radial_max must be greater than radial_min")
        return self


class ModelConfig(ConfigModel):
    hidden_features: int = Field(default=256, gt=0)
    embedding_features: int = Field(default=64, gt=0)
    alignn_layers: int = Field(default=4, ge=0)
    gcn_layers: int = Field(default=4, ge=0)
    output_features: int = Field(default=1, gt=0)
    task: Literal["regression", "classification"] = "regression"
    num_classes: int = Field(default=2, gt=1)
    pooling: Literal["mean", "sum"] = "mean"
    normalization: Literal["batch", "layer", "none"] = "batch"
    extra_features: int = Field(default=0, ge=0)
    link: Literal["identity", "exp"] = "identity"


class ScalingConfig(ConfigModel):
    scale_targets: bool = True
    scale_atom_features: bool = True
    scale_extra_features: bool = True
    epsilon: float = Field(default=1.0e-8, gt=0)


class TrainingConfig(ConfigModel):
    epochs: int = Field(default=300, gt=0)
    log_every_n_epochs: int = Field(default=5, gt=0)
    early_stopping_patience: int | None = Field(default=None, gt=0)
    batch_size: int = Field(default=64, gt=0)
    learning_rate: float = Field(default=1.0e-3, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)
    optimizer: Literal["adamw", "sgd"] = "adamw"
    loss: Literal["mse", "l1", "cross_entropy"] = "mse"
    gradient_accumulation: int = Field(default=1, gt=0)
    mixed_precision: bool = False
    seed: int = 123
    train_ratio: float = Field(default=0.8, gt=0, lt=1)
    validation_ratio: float = Field(default=0.1, ge=0, lt=1)
    test_ratio: float = Field(default=0.1, ge=0, lt=1)

    @model_validator(mode="after")
    def validate_ratios(self) -> "TrainingConfig":
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(total - 1.0) > 1.0e-8:
            raise ValueError("train/validation/test ratios must sum to one")
        return self


class RuntimeConfig(ConfigModel):
    device: str = "auto"
    num_workers: int = Field(default=0, ge=0)
    pin_memory: bool = False
    output_dir: Path = Path("runs")
    cache_dir: Path | None = None
    distributed: bool = False


class ProjectConfig(ConfigModel):
    structure: StructureConfig = Field(default_factory=StructureConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    scaling: ScalingConfig = Field(default_factory=ScalingConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    @model_validator(mode="after")
    def validate_task_loss(self) -> "ProjectConfig":
        classification = self.model.task == "classification"
        if classification != (self.training.loss == "cross_entropy"):
            expected = "cross_entropy" if classification else "mse or l1"
            raise ValueError(f"training loss for {self.model.task} must be {expected}")
        if self.model.link == "exp" and self.scaling.scale_targets:
            raise ValueError("link='exp' requires scale_targets=false")
        return self
