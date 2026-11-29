"""Vectorized batch kernels for delay-penalized DPM metrics."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals,too-many-branches

import warnings
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from ...utils.functions_conversion import (
    pointwise_to_full_series,
    pointwise_to_segmentwise,
)
from ...utils.functions_nabscore import Sweeper
from ..primitives import fbeta_from_pr, segment_bounds
from .base import BatchKernel


class MeanTimeToDetectBatch(BatchKernel):
    """Batch kernel for ``mttd``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute mean time to detect for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        starts = _segment_starts(truth)
        if starts.size == 0:
            values[:, :] = 0.0
            return values

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            predicted_positions = np.flatnonzero(predicted)
            if predicted_positions.size == 0:
                _warn_no_detection()
                values[row, :] = 0.0
                continue

            insertion = np.searchsorted(predicted_positions, starts, side="left")
            valid = insertion < predicted_positions.size
            matched = int(np.count_nonzero(valid))
            if matched == 0:
                _warn_no_detection()
                values[row, :] = 0.0
                continue

            delays = predicted_positions[insertion[valid]] - starts[valid]
            values[row, :] = float(np.sum(delays, dtype=np.int64)) / starts.size

        return values


def _warn_no_detection() -> None:
    """Emit the same warning as the scalar MTTD implementation."""

    warnings.warn(
        "No predicted anomaly points were found at or after any ground-truth "
        "anomaly start. Returning 0.0 for MeanTimeToDetect.",
        RuntimeWarning,
        stacklevel=3,
    )


def _segment_starts(series: np.ndarray) -> np.ndarray:
    """Return the start indices of the runs of ones."""

    values = np.asarray(series, dtype=np.bool_)
    transitions = np.diff(values.astype(np.int8), prepend=0)
    return np.flatnonzero(transitions == 1)


class EarlyDetectionScoreBatch(BatchKernel):
    """Batch kernel for ``eds``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute early detection scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        n_samples = int(truth.size)
        starts = _segment_starts(truth)
        if n_samples == 0 or starts.size == 0:
            values[:, :] = 0.0
            return values

        window_length = int(max(1, round(0.1 * n_samples / starts.size)))
        half_window = window_length // 2
        window_starts = np.maximum(0, starts - half_window)
        window_ends = window_starts + window_length - 1
        overflow = window_ends >= n_samples
        window_ends[overflow] = n_samples - 1
        window_starts[overflow] = np.maximum(
            0,
            window_ends[overflow] - (window_length - 1),
        )

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            predicted_positions = np.flatnonzero(predicted)
            if predicted_positions.size == 0:
                values[row, :] = 0.0
                continue

            score_sum = 0.0
            for window_start, window_end in zip(window_starts, window_ends):
                insertion = int(
                    np.searchsorted(
                        predicted_positions,
                        int(window_start),
                        side="left",
                    )
                )
                if (
                    insertion >= predicted_positions.size
                    or int(predicted_positions[insertion]) > int(window_end)
                ):
                    continue

                position = int(predicted_positions[insertion])
                denominator = int(window_end) - int(window_start)
                if denominator <= 0:
                    early_score = 1.0 if position == window_start else 0.0
                else:
                    early_score = (
                        1.0
                        - (position - int(window_start)) / denominator
                    )
                score_sum += float(np.clip(early_score, 0.0, 1.0))

            values[row, :] = score_sum / starts.size

        return values


class DelayThresholdedPointadjustedFScoreBatch(BatchKernel):
    """Batch kernel for ``dtpaf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute delay-thresholded point-adjusted F-scores."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        starts, ends = segment_bounds(truth)
        lengths = (ends - starts + 1).astype(float)
        true_total = int(np.count_nonzero(truth))
        group_columns: Dict[int, List[int]] = {}
        group_betas: Dict[int, List[float]] = {}
        for column, config in enumerate(configs):
            key = int(config["k"])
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
            predicted_total = int(np.count_nonzero(predicted))
            predicted_on_true = int(
                np.count_nonzero(np.logical_and(predicted, truth))
            )
            false_positive = predicted_total - predicted_on_true

            for k, columns in group_columns.items():
                if k == 1:
                    detected = predicted[starts] == 1 if starts.size else np.zeros(0, dtype=bool)
                elif k > 1:
                    window_end = np.minimum(starts + k - 1, ends)
                    detected = (
                        prefix[window_end + 1] - prefix[starts]
                    ) > 0
                else:
                    detected = np.zeros(starts.size, dtype=bool)

                true_positive = int(np.sum(lengths[detected], dtype=np.int64))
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


class NabScoreBatch(BatchKernel):
    """Batch kernel for ``nab_score``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute NAB scores for every prediction.

        The perfect score and the null score depend only on ``y_true`` and are
        computed once per batch. The scalar implementation recomputes both for
        every prediction.
        """

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        truth_positions = np.flatnonzero(truth)
        if truth_positions.size == 0:
            for row, prediction in enumerate(y_preds):
                values[row, :] = 0.0 if not np.any(prediction) else np.nan
            return values

        length = int(truth.size)
        timestamps = np.arange(length)
        window_limits = pointwise_to_segmentwise(truth_positions)
        sweeper = Sweeper(
            probationPercent=0,
            costMatrix={"tpWeight": 1, "fpWeight": 0.11, "fnWeight": 1},
        )

        try:
            perfect_scores = _scores_for_positions(
                sweeper,
                timestamps,
                truth_positions,
                window_limits,
                length,
            )
            null_score = perfect_scores[0]
            perfect_score = perfect_scores[1]
        except Exception:  # pylint: disable=broad-except
            values[:, :] = 0.0
            return values

        if perfect_score == null_score:
            values[:, :] = 0.0
            return values

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            predicted_positions = np.flatnonzero(predicted)
            if predicted_positions.size == 0:
                values[row, :] = 0.0
                continue

            try:
                scores = _scores_for_positions(
                    sweeper,
                    timestamps,
                    predicted_positions,
                    window_limits,
                    length,
                )
                raw_score = scores[1]
                values[row, :] = (
                    (raw_score - null_score) / (perfect_score - null_score) * 100.0
                )
            except Exception:  # pylint: disable=broad-except
                values[row, :] = 0.0

        return values


def _scores_for_positions(
    sweeper: Sweeper,
    timestamps: np.ndarray,
    positions: np.ndarray,
    window_limits: np.ndarray,
    length: int,
) -> tuple:
    """Return the null and raw threshold scores for one anomaly list."""

    anomaly_scores = pointwise_to_full_series(positions, length)
    anomaly_list = sweeper.calcSweepScore(
        timestamps,
        anomaly_scores,
        window_limits,
        "dummyname",
    )
    scores = sweeper.calcScoreByThreshold(anomaly_list)
    return scores[0].score, scores[1].score
