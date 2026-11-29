"""Batch kernel contracts and scalar fallback helpers."""

# Kernel modules share a short allocation and validation preamble.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-arguments,too-many-positional-arguments

from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence, Type

import numpy as np

from ...base.Metric import Metric


class BatchKernel(ABC):
    """Vectorized execution strategy for a metric or metric family.

    Implementations receive validated inputs. ``y_true`` is a one-dimensional
    binary array, ``y_preds`` is a two-dimensional array whose rows are
    predictions for the same time series, and ``configs`` contains complete
    parameter mappings with defaults already applied.
    """

    @abstractmethod
    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute a score matrix.

        Parameters:
            y_true (np.ndarray):
                Ground-truth binary labels with shape ``(n_timesteps,)``.
            y_preds (np.ndarray):
                Binary predictions with shape ``(n_predictions, n_timesteps)``.
            configs (Sequence[Mapping[str, Any]]):
                Validated metric configurations.

        Returns:
            np.ndarray:
                Score matrix with shape ``(n_predictions, n_configs)``.
        """


def scalar_column(
    metric_cls: Type[Metric],
    y_true: np.ndarray,
    y_preds: np.ndarray,
    config: Mapping[str, Any],
) -> np.ndarray:
    """Evaluate every prediction with the scalar implementation of a metric.

    Parameters:
        metric_cls (Type[Metric]):
            Metric class to instantiate.
        y_true (np.ndarray):
            Ground-truth binary labels.
        y_preds (np.ndarray):
            Prediction matrix with shape ``(n_predictions, n_timesteps)``.
        config (Mapping[str, Any]):
            Metric configuration.

    Returns:
        np.ndarray:
            Score vector with one value per prediction.
    """

    metric = metric_cls(**dict(config))
    scores = [metric.compute(y_true, y_pred) for y_pred in y_preds]
    return np.asarray(scores, dtype=float)


def fill_scalar_column(
    values: np.ndarray,
    column: int,
    metric_cls: Type[Metric],
    y_true: np.ndarray,
    y_preds: np.ndarray,
    config: Mapping[str, Any],
) -> None:
    """Fill one column of a score matrix with scalar metric evaluations."""

    values[:, column] = scalar_column(metric_cls, y_true, y_preds, config)
