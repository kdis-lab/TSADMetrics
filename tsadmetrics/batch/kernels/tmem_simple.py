"""Vectorized batch kernels for TMEM detection-distance metrics."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals,too-many-branches

import warnings
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from ..primitives import segment_bounds
from .base import BatchKernel


class AbsoluteDetectionDistanceBatch(BatchKernel):
    """Batch kernel for ``add``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute absolute detection distances for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        starts, ends = segment_bounds(truth)
        if starts.size == 0:
            values[:, :] = 0.0
            return values

        centers = ((starts + ends) // 2).astype(np.int64)
        norms = np.maximum(1, ends - starts + 1).astype(float)

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            predicted_positions = np.flatnonzero(predicted)
            if predicted_positions.size == 0:
                values[row, :] = 0.0
                continue

            prefix = np.concatenate(
                (np.zeros(1, dtype=np.int64), np.cumsum(predicted_positions))
            )
            distance = 0.0
            matched = 0
            for start, end, center, norm in zip(starts, ends, centers, norms):
                left = int(np.searchsorted(predicted_positions, start, side="left"))
                right = int(np.searchsorted(predicted_positions, end, side="right"))
                if left >= right:
                    continue
                matched += right - left

                midpoint = int(
                    np.searchsorted(predicted_positions, center, side="right")
                )
                midpoint = max(left, min(midpoint, right))
                left_count = midpoint - left
                left_sum = int(prefix[midpoint] - prefix[left])
                right_count = right - midpoint
                right_sum = int(prefix[right] - prefix[midpoint])
                left_contribution = int(center) * left_count - left_sum
                right_contribution = right_sum - int(center) * right_count
                distance += (
                    left_contribution + right_contribution
                ) / float(norm)

            if matched == 0:
                warnings.warn(
                    "No predicted anomaly points overlap any ground-truth anomaly "
                    "segment. Returning 0.0 for AbsoluteDetectionDistance.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                values[row, :] = 0.0
            else:
                values[row, :] = distance / matched

        return values


class TemporalDistanceBatch(BatchKernel):
    """Batch kernel for ``td``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute temporal distances for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        truth_positions = np.flatnonzero(truth)
        series_length = int(truth.size)

        group_columns: Dict[str, List[int]] = {}
        for column, config in enumerate(configs):
            group_columns.setdefault(str(config["distance"]), []).append(column)

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            predicted_positions = np.flatnonzero(predicted)
            true_to_pred = _sum_min_dist(
                truth_positions,
                predicted_positions,
                series_length,
            )
            pred_to_true = _sum_min_dist(
                predicted_positions,
                truth_positions,
                series_length,
            )
            for distance, columns in group_columns.items():
                if distance == "absolute":
                    values[row, columns] = true_to_pred + pred_to_true
                else:
                    values[row, columns] = (
                        true_to_pred * true_to_pred
                        + pred_to_true * pred_to_true
                    )

        return values


def _sum_min_dist(
    first: np.ndarray,
    second: np.ndarray,
    series_length: int,
) -> int:
    """Sum the distance from every first point to its nearest second point."""

    if first.size == 0:
        return 0
    if second.size == 0:
        return int(series_length) * int(first.size)

    insertion = np.searchsorted(second, first, side="right")
    left = np.clip(insertion - 1, 0, second.size - 1)
    right = np.clip(insertion, 0, second.size - 1)
    use_right = np.abs(second[right] - first) <= np.abs(second[left] - first)
    chosen = np.where(use_right, right, left)
    return int(np.sum(np.abs(second[chosen] - first), dtype=np.int64))
