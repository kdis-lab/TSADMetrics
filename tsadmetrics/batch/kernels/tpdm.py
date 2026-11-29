"""Vectorized batch kernels for the TPDM metric family."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals,too-many-arguments,too-many-positional-arguments,too-many-branches,too-many-statements

import math
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from ...metrics.tem.tpdm.RangebasedFScore import RangebasedFScore
from ..primitives import fbeta_from_pr, segment_bounds
from .base import BatchKernel, fill_scalar_column

_BIASES = ("flat", "front", "middle", "back")
_CARDINALITY_MODES = ("one", "reciprocal")


def _sum_int_range(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Vectorized counterpart of ``RangebasedFScore._sum_int_range``."""

    count = np.maximum(0, end - start + 1)
    return 0.5 * (start + end) * count


def _omega_matrix(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute positional-bias overlap rewards for every range pair."""

    first_starts = first_start[:, None]
    first_ends = first_end[:, None]
    second_starts = second_start[None, :]
    second_ends = second_end[None, :]

    overlap_start = np.maximum(first_starts, second_starts)
    overlap_end = np.minimum(first_ends, second_ends)
    overlap = np.maximum(0, overlap_end - overlap_start + 1)
    mask = overlap > 0

    left = overlap_start - first_starts + 1
    right = overlap_end - first_starts + 1
    length = (first_ends - first_starts + 1).astype(float)

    flat = np.where(mask, (right - left + 1) / length, 0.0)
    denominator = length * (length + 1) / 2.0
    front = np.where(
        mask,
        ((right - left + 1) * (length + 1) - _sum_int_range(left, right))
        / denominator,
        0.0,
    )
    back = np.where(mask, _sum_int_range(left, right) / denominator, 0.0)

    midpoint = (length // 2).astype(int)
    left_front = left
    right_front = np.minimum(right, midpoint)
    numerator_front = _sum_int_range(left_front, right_front)
    left_back = np.maximum(left, midpoint + 1)
    right_back = right
    count_back = np.maximum(0, right_back - left_back + 1)
    numerator_back = count_back * (length + 1) - _sum_int_range(left_back, right_back)
    denominator_middle = ((length + 1) // 2) * ((length + 2) // 2)
    middle = np.where(
        mask,
        (numerator_front + numerator_back) / denominator_middle,
        0.0,
    )

    return {
        "flat": flat,
        "front": front,
        "middle": middle,
        "back": back,
    }


def _gamma(count: np.ndarray, mode: str) -> np.ndarray:
    """Cardinality factor used by the range-based F-score."""

    if mode == "one":
        return np.ones_like(count, dtype=float)
    return np.where(count > 1, 1.0 / np.maximum(count, 1), 1.0)


def _rbf_features(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Precompute range-overlap features for one prediction."""

    true_start, true_end = segment_bounds(y_true)
    pred_start, pred_end = segment_bounds(y_pred)

    precision_omega = _omega_matrix(pred_start, pred_end, true_start, true_end)
    recall_omega = _omega_matrix(true_start, true_end, pred_start, pred_end)

    precision_overlap = precision_omega["flat"] > 0
    recall_overlap = recall_omega["flat"] > 0
    precision_count = precision_overlap.sum(axis=1)
    recall_count = recall_overlap.sum(axis=1)

    return {
        "precision_count": precision_count,
        "recall_count": recall_count,
        "precision_exist": precision_count > 0,
        "recall_exist": recall_count > 0,
        "precision_omega": {
            bias: precision_omega[bias].sum(axis=1) for bias in _BIASES
        },
        "recall_omega": {
            bias: recall_omega[bias].sum(axis=1) for bias in _BIASES
        },
    }


class RangebasedFScoreBatch(BatchKernel):
    """Batch kernel for ``rbf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute range-based F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        if not np.any(truth):
            for column, config in enumerate(configs):
                fill_scalar_column(
                    values,
                    column,
                    RangebasedFScore,
                    truth,
                    y_preds,
                    config,
                )
            return values

        supported = []
        for column, config in enumerate(configs):
            if (
                config["p_bias"] in _BIASES
                and config["r_bias"] in _BIASES
                and config["cardinality_mode"] in _CARDINALITY_MODES
            ):
                supported.append(column)
            else:
                fill_scalar_column(
                    values,
                    column,
                    RangebasedFScore,
                    truth,
                    y_preds,
                    configs[column],
                )

        if not supported:
            return values

        p_alpha = np.asarray([configs[column]["p_alpha"] for column in supported], dtype=float)
        r_alpha = np.asarray([configs[column]["r_alpha"] for column in supported], dtype=float)
        beta = np.asarray([configs[column]["beta"] for column in supported], dtype=float)
        p_bias = np.asarray([_BIASES.index(configs[column]["p_bias"]) for column in supported])
        r_bias = np.asarray([_BIASES.index(configs[column]["r_bias"]) for column in supported])
        cardinality = np.asarray(
            [_CARDINALITY_MODES.index(configs[column]["cardinality_mode"])
             for column in supported]
        )

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            if not np.any(predicted):
                values[row, supported] = 0.0
                continue

            features = _rbf_features(truth, predicted)
            precision_count = features["precision_count"]
            recall_count = features["recall_count"]
            precision_gamma = np.column_stack(
                [
                    _gamma(precision_count, "one"),
                    _gamma(precision_count, "reciprocal"),
                ]
            )
            recall_gamma = np.column_stack(
                [
                    _gamma(recall_count, "one"),
                    _gamma(recall_count, "reciprocal"),
                ]
            )
            precision_omega = np.column_stack(
                [features["precision_omega"][bias] for bias in _BIASES]
            )
            recall_omega = np.column_stack(
                [features["recall_omega"][bias] for bias in _BIASES]
            )

            precision_terms = (
                p_alpha[None, :] * features["precision_exist"][:, None]
                + (1.0 - p_alpha[None, :])
                * precision_gamma[:, cardinality]
                * precision_omega[:, p_bias]
            )
            recall_terms = (
                r_alpha[None, :] * features["recall_exist"][:, None]
                + (1.0 - r_alpha[None, :])
                * recall_gamma[:, cardinality]
                * recall_omega[:, r_bias]
            )
            precision = precision_terms.mean(axis=0)
            recall = recall_terms.mean(axis=0)

            beta_squared = beta * beta
            denominator = beta_squared * precision + recall
            numerator = (1.0 + beta_squared) * precision * recall
            scores = np.zeros(len(supported), dtype=float)
            valid = precision + recall > 0
            np.divide(
                numerator,
                denominator,
                out=scores,
                where=valid & (denominator != 0),
            )

            invalid = valid & (denominator == 0)
            for index in np.flatnonzero(invalid):
                column = supported[int(index)]
                scores[index] = RangebasedFScore(
                    **dict(configs[column])
                ).compute(truth, predicted)

            values[row, supported] = scores

        return values


class BalancedPointadjustedFScoreBatch(BatchKernel):
    """Batch kernel for ``bpaf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute balanced point-adjusted F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        true_total = int(np.count_nonzero(truth))
        if true_total == 0:
            values[:, :] = 0.0
            return values

        starts, ends = segment_bounds(truth)
        windows = {int(config["w"]): math.ceil(int(config["w"]) / 2) for config in configs}
        group_columns: Dict[int, List[int]] = {}
        group_betas: Dict[int, List[float]] = {}
        for column, config in enumerate(configs):
            window = int(config["w"])
            group_columns.setdefault(window, []).append(column)
            group_betas.setdefault(window, []).append(float(config["beta"]))
        beta_arrays = {
            window: np.asarray(values, dtype=float)
            for window, values in group_betas.items()
        }

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            if not np.any(predicted):
                values[row, :] = 0.0
                continue

            adjusted = predicted.copy()
            for start, end in zip(starts, ends):
                adjusted[start:end + 1] = bool(np.any(predicted[start:end + 1]))

            false_positives = np.flatnonzero(
                np.logical_and(adjusted, np.logical_not(truth))
            )
            precision_recall = {}
            for window, half_window in windows.items():
                expanded_mask = adjusted.copy()
                if half_window >= 0 and false_positives.size > 0:
                    left = np.maximum(0, false_positives - half_window)
                    right = np.minimum(len(truth) - 1, false_positives + half_window)
                    difference = np.zeros(len(truth) + 1, dtype=np.int32)
                    np.add.at(difference, left, 1)
                    np.add.at(difference, right + 1, -1)
                    expanded_mask |= np.cumsum(difference[:-1]) > 0

                true_positives = int(
                    np.count_nonzero(np.logical_and(expanded_mask, truth))
                )
                total_predictions = int(np.count_nonzero(expanded_mask))
                false_positive_total = total_predictions - true_positives
                false_negative_total = true_total - true_positives
                precision = (
                    true_positives / (true_positives + false_positive_total)
                    if true_positives + false_positive_total > 0
                    else 0.0
                )
                recall = (
                    true_positives / (true_positives + false_negative_total)
                    if true_positives + false_negative_total > 0
                    else 0.0
                )
                precision_recall[window] = (precision, recall)

            for window, columns in group_columns.items():
                precision, recall = precision_recall[window]
                values[row, columns] = fbeta_from_pr(
                    precision,
                    recall,
                    beta_arrays[window],
                )

        return values
