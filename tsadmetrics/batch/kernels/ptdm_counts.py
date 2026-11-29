"""Vectorized batch kernels for counting and point-adjusted PTDM metrics."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals

from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from ..primitives import fbeta_from_pr, segment_bounds
from .base import BatchKernel


class AverageDetectionCountBatch(BatchKernel):
    """Batch kernel for ``adc``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute average detection counts for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        starts, ends = segment_bounds(truth)
        lengths = (ends - starts + 1).astype(float)

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            predicted_total = int(np.count_nonzero(predicted))
            if starts.size == 0:
                values[row, :] = 1.0 if predicted_total == 0 else 0.0
                continue

            prefix = np.concatenate(
                (np.zeros(1, dtype=np.int64), np.cumsum(predicted, dtype=np.int64))
            )
            detected = prefix[ends + 1] - prefix[starts]
            values[row, :] = float(np.mean(detected / lengths))

        return values


class DetectionAccuracyInRangeBatch(BatchKernel):
    """Batch kernel for ``dair``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute detection accuracy in range for every prediction."""

        return _range_detection_scores(y_true, y_preds, configs, use_missed=True)


class TotalDetectedInRangeBatch(BatchKernel):
    """Batch kernel for ``tdir``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute total detected in range for every prediction."""

        return _range_detection_scores(y_true, y_preds, configs, use_missed=False)


def _range_detection_scores(
    y_true: np.ndarray,
    y_preds: np.ndarray,
    configs: Sequence[Mapping[str, Any]],
    use_missed: bool,
) -> np.ndarray:
    """Compute DAIR or TDIR from the same counting quantities."""

    values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
    if values.size == 0:
        return values

    truth = np.asarray(y_true, dtype=np.bool_)
    n_samples = int(truth.size)
    tolerances: Dict[int, List[int]] = {}
    for column, config in enumerate(configs):
        tolerances.setdefault(int(config["k"]), []).append(column)

    for row, prediction in enumerate(y_preds):
        predicted = np.asarray(prediction, dtype=np.bool_)
        if not np.any(predicted):
            values[row, :] = 0.0
            continue

        predicted_positive = int(np.count_nonzero(predicted))
        true_positive = int(
            np.count_nonzero(np.logical_and(truth, predicted))
        )
        false_positive = predicted_positive - true_positive
        missed = np.flatnonzero(np.logical_and(truth, np.logical_not(predicted)))
        prefix = np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(predicted, dtype=np.int64))
        )

        for tolerance, columns in tolerances.items():
            if missed.size:
                left, right = _slice_window_bounds(missed, tolerance, n_samples)
                detected = (prefix[right] - prefix[left]) > 0
                detected_count = int(np.count_nonzero(detected))
                missed_count = int(missed.size - detected_count)
            else:
                detected_count = 0
                missed_count = 0

            em = true_positive + detected_count
            if use_missed:
                denominator = em + false_positive
                score = em / denominator if denominator > 0 else 0.0
            else:
                denominator = em + missed_count
                if denominator == 0:
                    raise ZeroDivisionError("division by zero")
                score = em / denominator
            values[row, columns] = score

    return values


def _slice_window_bounds(
    indices: np.ndarray,
    tolerance: int,
    size: int,
) -> tuple:
    """Reproduce ``slice(index - k, index + k + 1).indices(size)``.

    Python wraps negative slice bounds instead of clamping them to zero. The
    scalar counting implementation relies on that behaviour, so the batch path
    must reproduce it exactly.
    """

    start = indices - tolerance
    start = np.where(start < 0, np.maximum(size + start, 0), np.minimum(start, size))
    stop = indices + tolerance + 1
    stop = np.where(stop < 0, np.maximum(size + stop, 0), np.minimum(stop, size))
    return start, stop


class PointadjustedAtKFScoreBatch(BatchKernel):
    """Batch kernel for ``pakf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute point-adjusted at K% F-scores."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        true_total = int(np.count_nonzero(truth))
        if true_total == 0:
            values[:, :] = 0.0
            return values

        starts, ends = segment_bounds(truth)
        lengths = (ends - starts + 1).astype(float)
        group_columns: Dict[float, List[int]] = {}
        group_betas: Dict[float, List[float]] = {}
        for column, config in enumerate(configs):
            key = float(config["k"])
            group_columns.setdefault(key, []).append(column)
            group_betas.setdefault(key, []).append(float(config["beta"]))
        beta_arrays = {
            key: np.asarray(values, dtype=float)
            for key, values in group_betas.items()
        }

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            if not np.any(predicted):
                values[row, :] = 0.0
                continue

            prefix = np.concatenate(
                (np.zeros(1, dtype=np.int64), np.cumsum(predicted, dtype=np.int64))
            )
            correct = prefix[ends + 1] - prefix[starts]

            for k, columns in group_columns.items():
                qualified = (correct > 0) & ~((correct / lengths) < k)
                adjusted = predicted.copy()
                for start, end, is_qualified in zip(starts, ends, qualified):
                    if is_qualified:
                        adjusted[start:end + 1] = True

                true_positive = int(
                    np.count_nonzero(np.logical_and(adjusted, truth))
                )
                predicted_total = int(np.count_nonzero(adjusted))
                false_positive = predicted_total - true_positive
                false_negative = true_total - true_positive
                precision = (
                    true_positive / (true_positive + false_positive)
                    if true_positive + false_positive > 0
                    else 0.0
                )
                recall = (
                    true_positive / (true_positive + false_negative)
                    if true_positive + false_negative > 0
                    else 0.0
                )
                values[row, columns] = fbeta_from_pr(
                    precision,
                    recall,
                    beta_arrays[k],
                )

        return values
