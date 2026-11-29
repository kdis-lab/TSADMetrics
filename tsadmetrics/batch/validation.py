"""Validation helpers for vectorized metric evaluation."""

from collections.abc import Mapping as MappingABC
from typing import Any, Dict, Mapping, Sequence, Tuple, Type

import numpy as np

from ..base.Metric import Metric


def validate_batch_inputs(
    y_true: Any,
    y_preds: Any,
    binary_prediction: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and normalize inputs for a batch evaluation.

    The checks mirror ``Metric._validate_inputs`` but operate on the complete
    prediction matrix at once.

    Parameters:
        y_true (Any):
            Ground-truth binary labels.
        y_preds (Any):
            One prediction with shape ``(n_timesteps,)`` or a prediction matrix
            with shape ``(n_predictions, n_timesteps)``.
        binary_prediction (bool):
            Whether predictions must contain only zero and one.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            Normalized ``y_true`` and ``y_preds`` arrays.

    Raises:
        TypeError:
            If the inputs cannot be converted to numeric arrays.
        ValueError:
            If the shapes or values are invalid.
    """

    try:
        y_true_array = np.asarray(y_true)
    except (TypeError, ValueError) as error:
        raise TypeError("y_true must be an array-like object of binary values.") from error

    try:
        y_preds_array = np.asarray(y_preds)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "y_preds must be a rectangular array with shape "
            "(n_predictions, n_timesteps) or (n_timesteps,)."
        ) from error

    if y_true_array.ndim != 1:
        raise ValueError("y_true must be a 1D array.")

    if y_preds_array.ndim == 1:
        y_preds_array = y_preds_array.reshape(1, -1)
    elif y_preds_array.ndim != 2:
        raise ValueError(
            "y_preds must be a 1D array or a 2D array with shape "
            "(n_predictions, n_timesteps)."
        )

    if y_preds_array.shape[1] != y_true_array.shape[0]:
        raise ValueError(
            "Shape mismatch: y_true has length "
            f"{y_true_array.shape[0]} and y_preds has length "
            f"{y_preds_array.shape[1]}."
        )

    if not np.logical_or(y_true_array == 0, y_true_array == 1).all():
        raise ValueError("y_true must contain only 0 or 1.")

    if binary_prediction and not np.logical_or(
        y_preds_array == 0, y_preds_array == 1
    ).all():
        raise ValueError(
            "y_preds must contain only 0 or 1 (binary_prediction=True)."
        )

    return y_true_array, y_preds_array


def validate_configs(
    metric_cls: Type[Metric],
    configs: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], ...]:
    """Validate explicit metric configurations and fill their defaults.

    Parameters:
        metric_cls (Type[Metric]):
            Metric class used to validate each configuration.
        configs (Sequence[Mapping[str, Any]]):
            Explicit list of parameter mappings. No Cartesian product is
            applied.

    Returns:
        Tuple[Dict[str, Any], ...]:
            Validated configurations in the original order.

    Raises:
        TypeError:
            If ``configs`` is not a sequence of mappings.
        ValueError:
            If no configuration is provided.
    """

    if isinstance(configs, MappingABC):
        raise TypeError(
            "configs must be a sequence of parameter mappings, not a single "
            "mapping. Use [config] to evaluate one configuration."
        )

    try:
        config_list = list(configs)
    except TypeError as error:
        raise TypeError("configs must be an iterable of parameter mappings.") from error

    if not config_list:
        raise ValueError("configs must contain at least one configuration.")

    validated = []
    for config in config_list:
        if not isinstance(config, MappingABC):
            raise TypeError(
                "Each configuration must be a mapping from parameter names to "
                f"values, got {type(config).__name__}."
            )
        metric = metric_cls(**dict(config))
        validated.append(dict(metric.params))

    return tuple(validated)
