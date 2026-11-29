"""Vectorized batch kernels for point-adjusted AUC metrics."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals

from typing import Any, Mapping, Sequence, Tuple

import numpy as np

from ...utils.functions_auc import auc
from ..primitives import segment_bounds
from .base import BatchKernel


def _prepare_true_state(
    y_true: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Precompute the truth-side structures used by point-adjusted AUC."""

    truth = np.asarray(y_true, dtype=np.bool_)
    starts, ends = segment_bounds(truth)
    segment_lengths = (ends - starts + 1).astype(np.int64, copy=False)
    point_to_segment = np.full(truth.shape[0], -1, dtype=np.int64)
    for segment_id, (start, end) in enumerate(zip(starts, ends)):
        point_to_segment[start:end + 1] = segment_id
    total_true = int(np.sum(segment_lengths, dtype=np.int64))
    total_negative = int(truth.size - total_true)
    return point_to_segment, segment_lengths, total_true, total_negative


def _threshold_curves(
    scores: np.ndarray,
    point_to_segment: np.ndarray,
    segment_lengths: np.ndarray,
    desc_idx: np.ndarray = None,
    sorted_scores: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute point-adjusted true/false positives per distinct threshold."""

    if scores.size == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    if desc_idx is None:
        desc_idx = np.argsort(scores, kind="quicksort")[::-1]
    if sorted_scores is None:
        sorted_scores = scores[desc_idx]
    distinct_value_indices = np.flatnonzero(np.diff(sorted_scores))
    threshold_ends = np.concatenate(
        (
            distinct_value_indices,
            np.array([scores.size - 1], dtype=distinct_value_indices.dtype),
        )
    )

    segment_detected = np.zeros(segment_lengths.size, dtype=np.bool_)
    true_positives = np.empty(threshold_ends.size, dtype=np.float64)
    false_positives = np.empty(threshold_ends.size, dtype=np.float64)
    true_positive = 0
    false_positive = 0
    start = 0

    for index, end in enumerate(threshold_ends):
        group_segments = point_to_segment[desc_idx[start:end + 1]]
        false_positive += int(np.sum(group_segments < 0, dtype=np.int64))

        valid_segments = group_segments[group_segments >= 0]
        if valid_segments.size > 0:
            unique_segments = np.unique(valid_segments)
            new_segments = unique_segments[~segment_detected[unique_segments]]
            if new_segments.size > 0:
                segment_detected[new_segments] = True
                true_positive += int(
                    np.sum(segment_lengths[new_segments], dtype=np.int64)
                )

        true_positives[index] = float(true_positive)
        false_positives[index] = float(false_positive)
        start = end + 1

    return true_positives, false_positives


class PointadjustedAucRocBatch(BatchKernel):
    """Batch kernel for ``pa_auc_roc``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute point-adjusted AUC-ROC for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        point_to_segment, segment_lengths, total_true, total_negative = (
            _prepare_true_state(y_true)
        )
        orders = np.argsort(y_preds, axis=1, kind="quicksort")[:, ::-1]
        sorted_scores = np.take_along_axis(y_preds, orders, axis=1)
        for row, scores in enumerate(y_preds):
            tps, fps = _threshold_curves(
                np.asarray(scores),
                point_to_segment,
                segment_lengths,
                orders[row],
                sorted_scores[row],
            )
            if tps.size > 0:
                false_negatives = float(total_true) - tps
                tprs = np.divide(
                    tps,
                    tps + false_negatives,
                    out=np.zeros_like(tps),
                    where=(tps + false_negatives) > 0,
                )
                if total_negative > 0:
                    fprs = fps / float(total_negative)
                else:
                    fprs = np.zeros_like(fps)
            else:
                tprs = np.array([], dtype=np.float64)
                fprs = np.array([], dtype=np.float64)

            tprs = np.concatenate((np.array([0.0]), tprs, np.array([1.0])))
            fprs = np.concatenate((np.array([0.0]), fprs, np.array([1.0])))
            order = np.argsort(fprs)
            values[row, :] = auc(fprs[order], tprs[order])

        return values


class PointadjustedAucPrBatch(BatchKernel):
    """Batch kernel for ``pa_auc_pr``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute point-adjusted AUC-PR for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        point_to_segment, segment_lengths, total_true, _ = _prepare_true_state(
            y_true
        )
        orders = np.argsort(y_preds, axis=1, kind="quicksort")[:, ::-1]
        sorted_scores = np.take_along_axis(y_preds, orders, axis=1)
        for row, scores in enumerate(y_preds):
            tps, fps = _threshold_curves(
                np.asarray(scores),
                point_to_segment,
                segment_lengths,
                orders[row],
                sorted_scores[row],
            )
            if tps.size > 0:
                false_negatives = float(total_true) - tps
                precisions = np.divide(
                    tps,
                    tps + fps,
                    out=np.zeros_like(tps),
                    where=(tps + fps) > 0,
                )
                recalls = np.divide(
                    tps,
                    tps + false_negatives,
                    out=np.zeros_like(tps),
                    where=(tps + false_negatives) > 0,
                )
            else:
                precisions = np.array([], dtype=np.float64)
                recalls = np.array([], dtype=np.float64)

            recalls = np.concatenate((np.array([0.0]), recalls, np.array([1.0])))
            precisions = np.concatenate(
                (np.array([1.0]), precisions, np.array([0.0]))
            )
            order = np.argsort(recalls)
            values[row, :] = auc(recalls[order], precisions[order])

        return values
