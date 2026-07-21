"""PyTorch Geometric-facing ALIGNN model with tensor-only internals."""

from typing import Any, cast

import torch
from torch import nn

from realignn.data.scaling import StandardScaler
from realignn.models.config import FeatureConfig, ModelConfig
from realignn.models.heads import ExtraFeatureHead, OutputHead, output_size
from realignn.nn.alignn_layer import ALIGNNLayer
from realignn.nn.edge_gated_conv import EdgeGatedGraphConv, make_normalization
from realignn.nn.pooling import pool_nodes
from realignn.nn.radial_basis import AngularBasis, GaussianBasis


class MLPEmbedding(nn.Module):
    def __init__(
        self, input_features: int, output_features: int, normalization: str
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(input_features, output_features)
        self.norm = make_normalization(normalization, output_features)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.silu(self.norm(self.linear(values)))


class ALIGNN(nn.Module):
    """Preserve ALIGNN atom-bond-angle updates without DGL or JARVIS."""

    def __init__(
        self,
        model_config: ModelConfig | None = None,
        feature_config: FeatureConfig | None = None,
    ) -> None:
        super().__init__()
        self.model_config = model_config or ModelConfig()
        self.feature_config = feature_config or FeatureConfig()
        hidden = self.model_config.hidden_features
        embedding = self.model_config.embedding_features
        normalization = self.model_config.normalization

        self.atom_scaler: StandardScaler | None
        if self.feature_config.atom_features == "embedding":
            self.atom_embedding: nn.Module = nn.Embedding(
                self.feature_config.max_atomic_number + 1, hidden, padding_idx=0
            )
            self.atom_scaler = None
        else:
            assert self.feature_config.provided_atom_features is not None
            self.atom_scaler = StandardScaler(
                self.feature_config.provided_atom_features
            )
            self.atom_embedding = MLPEmbedding(
                self.feature_config.provided_atom_features, hidden, normalization
            )

        self.radial_basis = GaussianBasis(
            self.feature_config.radial_min,
            self.feature_config.radial_max,
            self.feature_config.radial_bins,
            envelope=self.feature_config.radial_envelope,
        )
        self.edge_embedding = nn.Sequential(
            MLPEmbedding(self.feature_config.radial_bins, embedding, normalization),
            MLPEmbedding(embedding, hidden, normalization),
        )
        self.angular_basis = AngularBasis(
            self.feature_config.angular_bins, self.feature_config.angle_input
        )
        self.angle_embedding = nn.Sequential(
            MLPEmbedding(self.feature_config.angular_bins, embedding, normalization),
            MLPEmbedding(embedding, hidden, normalization),
        )
        self.alignn_layers = nn.ModuleList(
            ALIGNNLayer(hidden, normalization=normalization)
            for _ in range(self.model_config.alignn_layers)
        )
        self.gcn_layers = nn.ModuleList(
            EdgeGatedGraphConv(hidden, hidden, normalization=normalization)
            for _ in range(self.model_config.gcn_layers)
        )
        outputs = output_size(
            self.model_config.task,
            self.model_config.output_features,
            self.model_config.num_classes,
        )
        self.extra_scaler: StandardScaler | None
        if self.model_config.extra_features:
            self.extra_scaler = StandardScaler(self.model_config.extra_features)
            self.head: nn.Module = ExtraFeatureHead(
                hidden, self.model_config.extra_features, outputs
            )
        else:
            self.extra_scaler = None
            self.head = OutputHead(hidden, outputs)
        self.target_scaler = StandardScaler(self.model_config.output_features)

    def forward(self, data: Any) -> torch.Tensor:
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = data.z.new_zeros(data.z.shape[0])
        atom_features = getattr(data, "atom_features", None)
        extra_features = getattr(data, "extra_features", None)
        return self.forward_tensors(
            z=data.z,
            atom_features=atom_features,
            edge_index=data.edge_index,
            edge_length=data.edge_length,
            triplet_edge_index=data.triplet_edge_index,
            angle_cosine=data.angle_cosine,
            batch=batch,
            extra_features=extra_features,
        )

    def forward_tensors(
        self,
        *,
        z: torch.Tensor,
        edge_index: torch.Tensor,
        edge_length: torch.Tensor,
        triplet_edge_index: torch.Tensor,
        angle_cosine: torch.Tensor,
        batch: torch.Tensor,
        atom_features: torch.Tensor | None = None,
        extra_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.feature_config.atom_features == "embedding":
            if torch.any((z < 1) | (z > self.feature_config.max_atomic_number)):
                raise ValueError("atomic number outside configured embedding range")
            x = self.atom_embedding(z)
        else:
            if atom_features is None:
                raise ValueError("configured model requires data.atom_features")
            if self.atom_scaler is not None and bool(self.atom_scaler.fitted):
                atom_features = self.atom_scaler.transform(atom_features)
            x = self.atom_embedding(atom_features)
        edge_features = self.edge_embedding(self.radial_basis(edge_length))
        angle_features = self.angle_embedding(self.angular_basis(angle_cosine))
        for layer in self.alignn_layers:
            x, edge_features, angle_features = layer(
                x,
                edge_index,
                edge_features,
                triplet_edge_index,
                angle_features,
            )
        for layer in self.gcn_layers:
            x, edge_features = layer(x, edge_index, edge_features)
        pooled = pool_nodes(x, batch, self.model_config.pooling)
        if self.model_config.extra_features:
            if extra_features is None:
                raise ValueError("configured model requires data.extra_features")
            if self.extra_scaler is not None and bool(self.extra_scaler.fitted):
                extra_features = self.extra_scaler.transform(extra_features)
            output = self.head(pooled, extra_features)
        else:
            output = self.head(pooled)
        if self.model_config.task == "regression" and self.model_config.link == "exp":
            output = torch.exp(output)
        return cast(torch.Tensor, output)

    def set_target_scaler(self, scaler: StandardScaler) -> None:
        if scaler.mean.shape != self.target_scaler.mean.shape:
            raise ValueError("target scaler dimensionality does not match model output")
        self.target_scaler.load_state_dict(scaler.state_dict())

    def set_atom_scaler(self, scaler: StandardScaler) -> None:
        if self.atom_scaler is None or scaler.mean.shape != self.atom_scaler.mean.shape:
            raise ValueError("atom scaler does not match configured provided features")
        self.atom_scaler.load_state_dict(scaler.state_dict())

    def set_extra_scaler(self, scaler: StandardScaler) -> None:
        if (
            self.extra_scaler is None
            or scaler.mean.shape != self.extra_scaler.mean.shape
        ):
            raise ValueError("extra scaler does not match configured graph features")
        self.extra_scaler.load_state_dict(scaler.state_dict())

    def predict_physical(self, data: Any) -> torch.Tensor:
        """Return inverse-scaled regression predictions when scaling was fitted."""
        output = self(data)
        if self.model_config.task == "regression" and bool(self.target_scaler.fitted):
            return self.target_scaler.inverse_transform(output)
        return cast(torch.Tensor, output)
