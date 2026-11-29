"""Vectorized batch kernels for VUS metrics."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals

from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from ...metrics.tem.tstm.VusPr import VusPr
from ...metrics.tem.tstm.VusRoc import VusRoc
from ...utils.functions_vus import new_sequence, range_convers_new, sequencing
from .base import BatchKernel, fill_scalar_column

_THRESHOLDS = 250


def _vus_scores(
    y_true: np.ndarray,
    scores: np.ndarray,
    window: int,
) -> Tuple[float, float]:
    """Compute the VUS-ROC and VUS-PR values for one prediction."""

    labels_original = np.asarray(y_true).copy().astype(float)
    score = np.asarray(scores)
    sequence = range_convers_new(labels_original)
    extended_sequence = new_sequence(labels_original, sequence, window)

    score_sorted = -np.sort(-score)
    threshold_indices = np.linspace(0, len(score) - 1, _THRESHOLDS).astype(int)
    thresholds = score_sorted[threshold_indices]
    predictions = score[None, :] >= thresholds[:, None]
    predicted_count = np.sum(predictions, axis=1)

    windows = np.arange(0, window + 1, 1)
    if windows.size == 0:
        raise ZeroDivisionError("division by zero")
    auc_values = np.zeros(windows.size, dtype=float)
    ap_values = np.zeros(windows.size, dtype=float)
    positive_total = np.sum(labels_original)

    for window_index, current_window in enumerate(windows):
        labels_extended = sequencing(labels_original, sequence, current_window)
        extended_regions = new_sequence(labels_extended, sequence, current_window)

        labels_matrix = np.tile(labels_extended, (_THRESHOLDS, 1))
        existence = np.zeros(_THRESHOLDS, dtype=np.int64)

        for start, end in extended_regions:
            labels_matrix[:, start:end + 1] = (
                labels_extended[start:end + 1]
                * predictions[:, start:end + 1]
            )
            existence += np.any(predictions[:, start:end + 1], axis=1)

        for start, end in sequence:
            labels_matrix[:, start:end + 1] = 1.0

        true_positive = np.zeros(_THRESHOLDS, dtype=float)
        label_total = np.zeros(_THRESHOLDS, dtype=float)
        for start, end in extended_sequence:
            true_positive += np.sum(
                labels_matrix[:, start:end + 1] * predictions[:, start:end + 1],
                axis=1,
            )
            label_total += np.sum(labels_matrix[:, start:end + 1], axis=1)

        false_positive = predicted_count - true_positive
        existence_ratio = existence / len(extended_regions)
        positive_new = (positive_total + label_total) / 2.0
        recall = np.minimum(true_positive / positive_new, 1.0)
        tpr = recall * existence_ratio
        negative_new = len(labels_extended) - positive_new
        fpr = false_positive / negative_new
        precision = true_positive / predicted_count

        true_false = np.zeros((_THRESHOLDS + 2, 2), dtype=float)
        true_false[1:_THRESHOLDS + 1, 0] = tpr
        true_false[1:_THRESHOLDS + 1, 1] = fpr
        true_false[_THRESHOLDS + 1] = [1.0, 1.0]
        precision_list = np.ones(_THRESHOLDS + 1, dtype=float)
        precision_list[1:] = precision

        width = true_false[1:, 1] - true_false[:-1, 1]
        height = (true_false[1:, 0] + true_false[:-1, 0]) / 2.0
        auc_values[window_index] = np.dot(width, height)

        width_pr = true_false[1:-1, 0] - true_false[:-2, 0]
        ap_values[window_index] = np.dot(width_pr, precision_list[1:])

    return float(np.sum(auc_values) / len(windows)), float(
        np.sum(ap_values) / len(windows)
    )


class VusRocBatch(BatchKernel):
    """Batch kernel for ``vus_roc``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute VUS-ROC for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true)
        if not np.any(truth) or y_preds.shape[1] == 0:
            for column, config in enumerate(configs):
                fill_scalar_column(
                    values,
                    column,
                    VusRoc,
                    truth,
                    y_preds,
                    config,
                )
            return values

        group_columns: Dict[int, list] = {}
        for column, config in enumerate(configs):
            group_columns.setdefault(int(config["window"]), []).append(column)

        for row, scores in enumerate(y_preds):
            cache = {
                window: _vus_scores(truth, np.asarray(scores), window)[0]
                for window in group_columns
            }
            for window, columns in group_columns.items():
                values[row, columns] = cache[window]

        return values


class VusPrBatch(BatchKernel):
    """Batch kernel for ``vus_pr``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute VUS-PR for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true)
        if not np.any(truth) or y_preds.shape[1] == 0:
            for column, config in enumerate(configs):
                fill_scalar_column(
                    values,
                    column,
                    VusPr,
                    truth,
                    y_preds,
                    config,
                )
            return values

        group_columns: Dict[int, list] = {}
        for column, config in enumerate(configs):
            group_columns.setdefault(int(config["window"]), []).append(column)

        for row, scores in enumerate(y_preds):
            cache = {
                window: _vus_scores(truth, np.asarray(scores), window)[1]
                for window in group_columns
            }
            for window, columns in group_columns.items():
                values[row, columns] = cache[window]

        return values
