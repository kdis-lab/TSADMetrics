# The evaluator exposes one deep operation; validation and dispatch are internal.
# pylint: disable=too-few-public-methods
"""Public batch evaluation interface."""

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from ..metrics.Registry import Registry
from .kernels.registry import resolve_kernel
from .validation import validate_batch_inputs, validate_configs


@dataclass(frozen=True, eq=False)
class BatchResult:
    """Scores produced by a batch evaluation.

    Attributes:
        metric_name (str):
            Registry name of the evaluated metric.
        configs (Tuple[Dict[str, Any], ...]):
            Validated configurations in column order.
        values (np.ndarray):
            Score matrix with shape ``(n_predictions, n_configs)``.
    """

    metric_name: str
    configs: Tuple[Dict[str, Any], ...]
    values: np.ndarray


class BatchEvaluator:
    """Evaluate one metric over many predictions and configurations.

    The evaluator validates inputs and configurations once, dispatches to an
    optimized kernel when one is available, and otherwise falls back to scalar
    ``Metric.compute`` calls. It is single-process: process orchestration is the
    responsibility of the caller.
    """

    def __init__(
        self,
        metric_name: str,
        y_true: Any,
        y_preds: Any,
        configs: Sequence[Mapping[str, Any]],
    ) -> None:
        """Prepare a batch evaluation.

        Parameters:
            metric_name (str):
                Name registered in ``tsadmetrics.metrics.Registry``.
            y_true (Any):
                Ground-truth binary labels with shape ``(n_timesteps,)``.
            y_preds (Any):
                Predictions with shape ``(n_predictions, n_timesteps)`` or
                ``(n_timesteps,)`` for a single prediction.
            configs (Sequence[Mapping[str, Any]]):
                Explicit list of parameter mappings. Each mapping is one
                configuration; no grid is generated implicitly.

        Raises:
            ValueError:
                If the metric is unknown, the inputs are invalid, or no
                configuration is provided.
            TypeError:
                If the inputs or configurations have invalid types.
        """

        self.metric_name = metric_name
        self.metric_cls = Registry.get_metric_class(metric_name)
        self.y_true, self.y_preds = validate_batch_inputs(
            y_true,
            y_preds,
            self.metric_cls.binary_prediction,
        )
        self.configs = validate_configs(self.metric_cls, configs)
        self._kernel = resolve_kernel(metric_name, self.metric_cls)

    def compute(self) -> BatchResult:
        """Compute every prediction and configuration.

        Returns:
            BatchResult:
                Score matrix and the corresponding configurations.

        Raises:
            RuntimeError:
                If a kernel returns an unexpected shape.
        """

        values = self._kernel.compute(self.y_true, self.y_preds, self.configs)
        expected_shape = (self.y_preds.shape[0], len(self.configs))
        if values.shape != expected_shape:
            raise RuntimeError(
                f"Batch kernel for metric '{self.metric_name}' returned shape "
                f"{values.shape}; expected {expected_shape}."
            )
        return BatchResult(
            metric_name=self.metric_name,
            configs=self.configs,
            values=values,
        )
