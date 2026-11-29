"""Vectorized batch kernels for segment and point-adjusted TPDM metrics."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals

from typing import Any, Mapping, Sequence

import numpy as np

from ..primitives import fbeta_from_pr, segment_bounds
from .base import BatchKernel


def _beta_groups(
    configs: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Return beta values in configuration order."""

    return np.asarray([float(config["beta"]) for config in configs], dtype=float)


class CompositeFScoreBatch(BatchKernel):
    """Batch kernel for ``cf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute composite F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        starts, ends = segment_bounds(truth)
        segment_count = int(starts.size)
        betas = _beta_groups(configs)

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            prefix = np.concatenate(
                (np.zeros(1, dtype=np.int64), np.cumsum(predicted, dtype=np.int64))
            )
            detected = prefix[ends + 1] - prefix[starts]
            true_positive_segments = int(np.count_nonzero(detected > 0))
            false_negative_segments = segment_count - true_positive_segments

            true_positive = int(
                np.count_nonzero(np.logical_and(truth, predicted))
            )
            false_positive = int(
                np.count_nonzero(np.logical_and(np.logical_not(truth), predicted))
            )
            precision = (
                true_positive / (true_positive + false_positive)
                if true_positive + false_positive > 0
                else 0.0
            )
            recall = (
                true_positive_segments
                / (true_positive_segments + false_negative_segments)
                if true_positive_segments + false_negative_segments > 0
                else 0.0
            )
            values[row, :] = fbeta_from_pr(precision, recall, betas)

        return values


class SegmentwiseFScoreBatch(BatchKernel):
    """Batch kernel for ``swf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute segment-wise F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        true_starts, true_ends = segment_bounds(truth)
        true_count = int(true_starts.size)
        betas = _beta_groups(configs)

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            pred_starts, pred_ends = segment_bounds(predicted)
            pred_count = int(pred_starts.size)

            if pred_count == 0 or true_count == 0:
                values[row, :] = 0.0
                continue

            true_hits = _count_overlaps(
                true_starts,
                true_ends,
                pred_starts,
                pred_ends,
            )
            pred_hits = _count_overlaps(
                pred_starts,
                pred_ends,
                true_starts,
                true_ends,
            )
            true_positive = int(true_hits)
            false_negative = true_count - true_positive
            false_positive = pred_count - int(pred_hits)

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
            values[row, :] = fbeta_from_pr(precision, recall, betas)

        return values


def _count_overlaps(
    first_starts: np.ndarray,
    first_ends: np.ndarray,
    second_starts: np.ndarray,
    second_ends: np.ndarray,
) -> int:
    """Count first segments that overlap at least one second segment."""

    insertion = np.searchsorted(second_ends, first_starts, side="left")
    valid = insertion < second_starts.size
    if not np.any(valid):
        return 0
    overlap = second_starts[insertion[valid]] <= first_ends[valid]
    return int(np.count_nonzero(overlap))


class PointadjustedFScoreBatch(BatchKernel):
    """Batch kernel for ``paf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute point-adjusted F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        starts, ends = segment_bounds(truth)
        lengths = (ends - starts + 1).astype(float)
        total_true = int(np.count_nonzero(truth))
        betas = _beta_groups(configs)

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            prefix = np.concatenate(
                (np.zeros(1, dtype=np.int64), np.cumsum(predicted, dtype=np.int64))
            )
            detected = prefix[ends + 1] - prefix[starts]
            true_positive = int(np.sum(lengths[detected > 0], dtype=np.int64))
            false_positive = int(
                np.count_nonzero(np.logical_and(np.logical_not(truth), predicted))
            )
            false_negative = total_true - true_positive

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
            values[row, :] = fbeta_from_pr(precision, recall, betas)

        return values
