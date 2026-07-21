"""A compact trainer with train-only target scaling and AMP support."""

import copy
from dataclasses import dataclass
from typing import Any

import torch

from realignn.data.scaling import StandardScaler
from realignn.models.alignn import ALIGNN
from realignn.models.config import ScalingConfig, TrainingConfig
from realignn.training.losses import make_loss
from realignn.training.metrics import accuracy, mean_absolute_error


@dataclass(frozen=True)
class EpochResult:
    loss: float
    examples: int


class Trainer:
    def __init__(
        self,
        model: ALIGNN,
        config: TrainingConfig | None = None,
        *,
        scaling_config: ScalingConfig | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model
        self.config = config or TrainingConfig()
        self.scaling_config = scaling_config or ScalingConfig()
        self.device = torch.device(device)
        self.model.to(self.device)
        self.criterion = make_loss(self.config.loss)
        if self.config.optimizer == "adamw":
            self.optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        else:
            self.optimizer = torch.optim.SGD(
                model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        amp_enabled = self.config.mixed_precision and self.device.type == "cuda"
        self.grad_scaler = torch.GradScaler("cuda", enabled=amp_enabled)
        self.epochs_completed = 0
        self.best_epoch: int | None = None
        self.best_validation_loss: float | None = None
        self.stopped_early = False

    def fit_scalers(self, train_loader: Any) -> None:
        """Fit every learned preprocessing statistic from the training split only."""
        targets: list[torch.Tensor] = []
        atom_features: list[torch.Tensor] = []
        extra_features: list[torch.Tensor] = []
        batches = 0
        for batch in train_loader:
            batches += 1
            if self.model.model_config.task == "regression":
                targets.append(batch.y.float())
            if self.model.atom_scaler is not None:
                atom_features.append(batch.atom_features.float())
            if self.model.extra_scaler is not None:
                extra_features.append(batch.extra_features.float())
        if batches == 0:
            raise ValueError("training loader is empty")
        epsilon = self.scaling_config.epsilon
        if targets and self.scaling_config.scale_targets:
            values = torch.cat(targets, dim=0)
            self.model.set_target_scaler(
                StandardScaler(values.shape[-1], epsilon=epsilon).fit(values)
            )
        if atom_features and self.scaling_config.scale_atom_features:
            values = torch.cat(atom_features, dim=0)
            self.model.set_atom_scaler(
                StandardScaler(values.shape[-1], epsilon=epsilon).fit(values)
            )
        if extra_features and self.scaling_config.scale_extra_features:
            values = torch.cat(extra_features, dim=0)
            self.model.set_extra_scaler(
                StandardScaler(values.shape[-1], epsilon=epsilon).fit(values)
            )

    def _targets(self, batch: Any) -> torch.Tensor:
        if self.model.model_config.task == "classification":
            return batch.y.to(self.device).long().reshape(-1)
        target = batch.y.to(self.device).float()
        if bool(self.model.target_scaler.fitted):
            target = self.model.target_scaler.transform(target)
        return target

    def run_epoch(self, loader: Any, *, training: bool) -> EpochResult:
        self.model.train(training)
        total_loss = 0.0
        examples = 0
        if training:
            self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            batch = batch.to(self.device)
            target = self._targets(batch)
            amp_enabled = self.grad_scaler.is_enabled()
            with torch.set_grad_enabled(training):
                with torch.autocast(
                    device_type=self.device.type,
                    enabled=amp_enabled,
                ):
                    prediction = self.model(batch)
                    loss = self.criterion(prediction, target)
                    scaled_loss = loss / self.config.gradient_accumulation
            if training:
                self.grad_scaler.scale(scaled_loss).backward()
                should_step = (step + 1) % self.config.gradient_accumulation == 0
                if should_step:
                    self.grad_scaler.step(self.optimizer)
                    self.grad_scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
            count = int(target.shape[0])
            total_loss += float(loss.detach()) * count
            examples += count
        if (
            training
            and examples
            and (step + 1) % self.config.gradient_accumulation != 0
        ):
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
        if examples == 0:
            raise ValueError("data loader is empty")
        return EpochResult(total_loss / examples, examples)

    @torch.no_grad()
    def evaluate(self, loader: Any) -> dict[str, float]:
        """Compute user-facing metrics in physical units (or class space)."""
        self.model.eval()
        predictions: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        for batch in loader:
            batch = batch.to(self.device)
            prediction = self.model(batch)
            target = batch.y.to(self.device)
            if self.model.model_config.task == "regression":
                if bool(self.model.target_scaler.fitted):
                    prediction = self.model.target_scaler.inverse_transform(prediction)
                targets.append(target.float())
            else:
                targets.append(target.long().reshape(-1))
            predictions.append(prediction)
        if not predictions:
            raise ValueError("data loader is empty")
        prediction_tensor = torch.cat(predictions)
        target_tensor = torch.cat(targets)
        if self.model.model_config.task == "classification":
            return {"accuracy": accuracy(prediction_tensor, target_tensor)}
        return {"mae": mean_absolute_error(prediction_tensor, target_tensor)}

    def fit(
        self,
        train_loader: Any,
        validation_loader: Any | None = None,
        *,
        progress: bool = False,
    ) -> list[dict[str, float]]:
        if (
            self.config.early_stopping_patience is not None
            and validation_loader is None
        ):
            raise ValueError("early stopping requires a validation loader")
        self.epochs_completed = 0
        self.best_epoch = None
        self.best_validation_loss = None
        self.stopped_early = False
        needs_target = (
            self.model.model_config.task == "regression"
            and self.scaling_config.scale_targets
            and not bool(self.model.target_scaler.fitted)
        )
        needs_atom = (
            self.model.atom_scaler is not None
            and self.scaling_config.scale_atom_features
            and not bool(self.model.atom_scaler.fitted)
        )
        needs_extra = (
            self.model.extra_scaler is not None
            and self.scaling_config.scale_extra_features
            and not bool(self.model.extra_scaler.fitted)
        )
        if needs_target or needs_atom or needs_extra:
            if progress:
                print("Fitting training-set scalers...", flush=True)
            self.fit_scalers(train_loader)
        history: list[dict[str, float]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_optimizer_state: dict[str, Any] | None = None
        best_grad_scaler_state: dict[str, Any] | None = None
        epochs_without_improvement = 0
        for epoch in range(self.config.epochs):
            train_result = self.run_epoch(train_loader, training=True)
            result = {"epoch": float(epoch), "train_loss": train_result.loss}
            if validation_loader is not None:
                with torch.no_grad():
                    result["validation_loss"] = self.run_epoch(
                        validation_loader, training=False
                    ).loss
                    for name, value in self.evaluate(validation_loader).items():
                        result[f"validation_{name}"] = value
            history.append(result)
            completed = epoch + 1
            self.epochs_completed = completed
            should_stop = False
            if self.config.early_stopping_patience is not None:
                validation_loss = result["validation_loss"]
                if (
                    self.best_validation_loss is None
                    or validation_loss < self.best_validation_loss
                ):
                    self.best_validation_loss = validation_loss
                    self.best_epoch = completed
                    epochs_without_improvement = 0
                    best_state = {
                        name: value.detach().cpu().clone()
                        for name, value in self.model.state_dict().items()
                    }
                    best_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
                    best_grad_scaler_state = copy.deepcopy(
                        self.grad_scaler.state_dict()
                    )
                else:
                    epochs_without_improvement += 1
                    should_stop = (
                        epochs_without_improvement
                        >= self.config.early_stopping_patience
                    )
            should_report = (
                completed % self.config.log_every_n_epochs == 0
                or completed == self.config.epochs
                or should_stop
            )
            if progress and should_report:
                statistics = " | ".join(
                    f"{name}={value:.6g}"
                    for name, value in result.items()
                    if name != "epoch"
                )
                print(
                    f"Epoch {completed}/{self.config.epochs} | {statistics}",
                    flush=True,
                )
            if should_stop:
                self.stopped_early = True
                if progress:
                    print(
                        f"Early stopping at epoch {completed}; best "
                        f"validation_loss={self.best_validation_loss:.6g} "
                        f"at epoch {self.best_epoch}.",
                        flush=True,
                    )
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
            assert best_optimizer_state is not None
            assert best_grad_scaler_state is not None
            self.optimizer.load_state_dict(best_optimizer_state)
            self.grad_scaler.load_state_dict(best_grad_scaler_state)
        return history
