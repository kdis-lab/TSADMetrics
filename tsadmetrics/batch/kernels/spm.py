"""Vectorized batch kernels for the SPM metric family."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals

from typing import Any, Mapping, Sequence

import numpy as np

from .base import BatchKernel


class PointwiseFScoreBatch(BatchKernel):
    """Batch kernel for ``pwf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute point-wise F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        true_total = int(np.count_nonzero(truth))
        betas = np.asarray([config["beta"] for config in configs], dtype=float)
        beta_squared = betas * betas

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            true_positive = int(np.count_nonzero(np.logical_and(truth, predicted)))
            if true_positive == 0:
                values[row, :] = 0.0
                continue

            predicted_total = int(np.count_nonzero(predicted))
            false_negative = true_total - true_positive
            false_positive = predicted_total - true_positive
            numerator = (1.0 + beta_squared) * true_positive
            denominator = (
                numerator + beta_squared * false_negative + false_positive
            )
            scores = np.zeros(len(configs), dtype=float)
            np.divide(numerator, denominator, out=scores, where=denominator > 0.0)
            values[row, :] = scores

        return values


class DiceCoefficientBatch(BatchKernel):
    """Batch kernel for ``dicec``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute Dice coefficients for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true)
        if truth.size == 0:
            values[:, :] = 0.0
            return values

        true_total = np.count_nonzero(truth)
        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction)
            true_positive = np.count_nonzero(np.logical_and(truth, predicted))
            predicted_total = np.count_nonzero(predicted)
            denominator = true_total + predicted_total
            if denominator == 0.0:
                values[row, :] = 1.0
            else:
                values[row, :] = (2.0 * true_positive) / denominator

        return values


class PrecisionAtKBatch(BatchKernel):
    """Batch kernel for ``pak``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute precision at K for every continuous prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        k = int(np.count_nonzero(truth))
        if k <= 0:
            raise AssertionError(
                "The number of true anomalies (k) must be greater than zero."
            )

        n_samples = int(truth.size)
        threshold_index = n_samples - k
        thresholds = np.partition(y_preds, threshold_index, axis=1)[:, threshold_index]
        selected = y_preds >= thresholds[:, None]
        selected_counts = np.count_nonzero(selected, axis=1)
        if np.any(selected_counts < k):
            count = int(selected_counts[np.flatnonzero(selected_counts < k)[0]])
            raise AssertionError(
                f"Number of predicted positives ({count}) should be >= k ({k})."
            )

        # Reuse the selection mask now that the denominators are known.
        np.logical_and(selected, truth, out=selected)
        hits = np.count_nonzero(selected, axis=1)
        scores = hits / selected_counts.astype(float)
        values[:, :] = scores[:, None]
        return values
