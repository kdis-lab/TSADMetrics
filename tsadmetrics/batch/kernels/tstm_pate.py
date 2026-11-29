"""Vectorized batch kernel for continuous PATE."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ...metrics.tem.tstm.Pate import Pate
from ...utils.functions_auc import binary_clf_curve
from ...utils.functions_pate import (
    categorize_predicted_ranges_with_ids,
    clean_and_compute_auc_pr,
    convert_vector_to_events_pate,
)
from .base import BatchKernel, fill_scalar_column
from .pate_utils import _apply_weights_fast

_MAX_BUFFERS = 250


def _continuous_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    """Reproduce the threshold selection of continuous PATE."""

    _, true_positives, thresholds = binary_clf_curve(y_true, scores)
    if len(true_positives) > 2:
        optimal = np.where(
            np.concatenate(
                (
                    [True],
                    np.logical_or(
                        np.diff(true_positives[:-1]),
                        np.diff(true_positives[1:]),
                    ),
                    [True],
                )
            )
        )[0]
        thresholds = thresholds[optimal]

    percentiles = np.linspace(100, 0, _MAX_BUFFERS)
    return np.percentile(thresholds, percentiles)


def _continuous_auc(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray,
    early: int,
    delay: int,
) -> float:
    """Compute one continuous-PATE AUC-PR value for one buffer pair."""

    label_ranges = convert_vector_to_events_pate(y_true)
    results = []
    for threshold in thresholds:
        binary = (scores >= threshold).astype(int)
        predicted_ranges = convert_vector_to_events_pate(binary)
        categorized = categorize_predicted_ranges_with_ids(
            predicted_ranges,
            label_ranges,
            early,
            delay,
            len(y_true),
        )
        results.append(_apply_weights_fast(categorized, label_ranges))

    if not results:
        return 0.0
    precision, recall = zip(*results)
    precision = np.asarray(precision, dtype=float)
    recall = np.asarray(recall, dtype=float)
    precision = np.hstack(([1.0], precision))
    recall = np.hstack(([0.0], recall))
    return float(clean_and_compute_auc_pr(recall, precision))


class PateBatch(BatchKernel):
    """Batch kernel for continuous ``pate``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute continuous PATE scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true)
        if not np.any(truth) or y_preds.shape[1] == 0:
            for column, config in enumerate(configs):
                fill_scalar_column(
                    values,
                    column,
                    Pate,
                    truth,
                    y_preds,
                    config,
                )
            return values

        group_columns: Dict[Tuple[int, int], List[int]] = {}
        for column, config in enumerate(configs):
            key = (int(config["early"]), int(config["delay"]))
            group_columns.setdefault(key, []).append(column)

        early_values = sorted({0, *(key[0] for key in group_columns)})
        delay_values = sorted({0, *(key[1] for key in group_columns)})

        for row, scores in enumerate(y_preds):
            scores = np.asarray(scores)
            thresholds = _continuous_thresholds(truth, scores)
            cache = {
                (early, delay): _continuous_auc(
                    truth,
                    scores,
                    thresholds,
                    early,
                    delay,
                )
                for early in early_values
                for delay in delay_values
            }

            for (early, delay), columns in group_columns.items():
                score = float(
                    np.mean(
                        [
                            cache[(0, 0)],
                            cache[(0, delay)],
                            cache[(early, 0)],
                            cache[(early, delay)],
                        ]
                    )
                )
                values[row, columns] = score

        return values
