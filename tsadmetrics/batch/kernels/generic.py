"""Generic batch kernel used when no optimized implementation is available."""

# Kernel strategies expose a single public operation.
# pylint: disable=duplicate-code,too-few-public-methods

from typing import Any, Mapping, Sequence, Type

import numpy as np

from ...base.Metric import Metric
from .base import BatchKernel


class GenericKernel(BatchKernel):
    """Evaluate a metric configuration-by-configuration with ``compute``.

    This kernel preserves the scalar contract exactly and is the fallback for
    metrics without a vectorized implementation.
    """

    def __init__(self, metric_cls: Type[Metric]) -> None:
        """Store the metric class used to build scalar instances.

        Parameters:
            metric_cls (Type[Metric]):
                Metric class to instantiate for each configuration.
        """

        self.metric_cls = metric_cls

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute scores with scalar ``compute`` calls.

        Parameters:
            y_true (np.ndarray):
                Ground-truth binary labels.
            y_preds (np.ndarray):
                Prediction matrix.
            configs (Sequence[Mapping[str, Any]]):
                Validated metric configurations.

        Returns:
            np.ndarray:
                Score matrix with shape ``(n_predictions, n_configs)``.
        """

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        for column, config in enumerate(configs):
            metric = self.metric_cls(**dict(config))
            for row in range(y_preds.shape[0]):
                values[row, column] = metric.compute(y_true, y_preds[row])
        return values
