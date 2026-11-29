"""Vectorized batch kernel for the DPM metric family."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals,too-many-arguments,too-many-positional-arguments,too-many-branches,too-many-statements

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ...metrics.tem.dpm.LatencySparsityawareFScore import (
    LatencySparsityawareFScore,
)
from ...utils.functions_latency_sparsity_aware import calc_twseq
from ..primitives import fbeta_from_pr, segment_bounds
from .base import BatchKernel, fill_scalar_column


def _precision_recall_for_window(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    window: int,
) -> Tuple[float, float]:
    """Compute latency/sparsity-aware precision and recall for one window."""

    if window == 1:
        actual = np.asarray(y_true, dtype=np.bool_)
        predicted = np.asarray(y_pred, dtype=np.bool_)
        adjusted = predicted.copy()
        starts, ends = segment_bounds(actual)
        for start, end in zip(starts, ends):
            segment = predicted[start:end + 1]
            if np.any(segment):
                first = int(start + np.flatnonzero(segment)[0])
                adjusted[first:end + 1] = True
            else:
                adjusted[start:end + 1] = False

        true_positive = float(np.count_nonzero(np.logical_and(adjusted, actual)))
        false_positive = float(
            np.count_nonzero(np.logical_and(adjusted, np.logical_not(actual)))
        )
        false_negative = float(
            np.count_nonzero(np.logical_and(np.logical_not(adjusted), actual))
        )
        precision = true_positive / (true_positive + false_positive + 0.00001)
        recall = true_positive / (true_positive + false_negative + 0.00001)
        return precision, recall

    _, precision, recall, _, _, _, _, _ = calc_twseq(
        y_pred,
        y_true,
        normal=0,
        threshold=0.5,
        tw=window,
    )
    return float(precision), float(recall)


class LatencySparsityawareFScoreBatch(BatchKernel):
    """Batch kernel for ``lsaf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute latency/sparsity-aware F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        if not np.any(truth):
            for column, config in enumerate(configs):
                fill_scalar_column(
                    values,
                    column,
                    LatencySparsityawareFScore,
                    truth,
                    y_preds,
                    config,
                )
            return values

        group_columns: Dict[int, List[int]] = {}
        group_betas: Dict[int, List[float]] = {}
        for column, config in enumerate(configs):
            window = int(config["ni"])
            group_columns.setdefault(window, []).append(column)
            group_betas.setdefault(window, []).append(float(config["beta"]))
        windows = sorted(group_columns)
        beta_arrays = {
            window: np.asarray(values, dtype=float)
            for window, values in group_betas.items()
        }

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            if not np.any(predicted):
                values[row, :] = 0.0
                continue

            precision_recall: Dict[int, Tuple[float, float]] = {
                window: _precision_recall_for_window(truth, predicted, window)
                for window in windows
            }

            for window, columns in group_columns.items():
                precision, recall = precision_recall[window]
                values[row, columns] = fbeta_from_pr(
                    precision,
                    recall,
                    beta_arrays[window],
                )

        return values
