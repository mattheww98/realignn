import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from realignn.models.config import ProjectConfig


def test_example_config_is_valid():
    path = Path(__file__).parents[2] / "config.json"
    config = ProjectConfig.model_validate(json.loads(path.read_text()))
    assert config.graph.strategy == "fixed"
    assert config.model.task == "regression"
    assert config.training.log_every_n_epochs == 5
    assert config.training.early_stopping_patience is None


def test_classification_requires_cross_entropy():
    with pytest.raises(ValidationError, match="cross_entropy"):
        ProjectConfig(model={"task": "classification"})


def test_log_interval_must_be_positive():
    with pytest.raises(ValidationError, match="log_every_n_epochs"):
        ProjectConfig(training={"log_every_n_epochs": 0})


def test_early_stopping_patience_must_be_positive_or_null():
    with pytest.raises(ValidationError, match="early_stopping_patience"):
        ProjectConfig(training={"early_stopping_patience": 0})
