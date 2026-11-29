"""Vectorized batch kernels for the TSTM metric family."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals,too-many-arguments,too-many-positional-arguments,too-many-branches,too-many-statements

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ...metrics.tem.tstm.AffiliationbasedFScore import AffiliationbasedFScore
from ...metrics.tem.tstm.NormalizedAffiliationbasedFScore import (
    NormalizedAffiliationbasedFScore,
)
from ...metrics.tem.tstm.TimeTolerantFScore import TimeTolerantFScore
from ...utils.functions_affiliation import pr_from_events
from ...utils.functions_pate import (
    categorize_predicted_ranges_with_ids,
    compute_f1_score,
    convert_vector_to_events_pate,
)
from ..primitives import events_from_binary, fbeta_from_pr
from .pate_utils import _apply_weights_fast
from .base import BatchKernel, fill_scalar_column


class AffiliationbasedFScoreBatch(BatchKernel):
    """Batch kernel for ``aff_f``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute affiliation-based F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        if not np.any(truth):
            for column, config in enumerate(configs):
                fill_scalar_column(
                    values,
                    column,
                    AffiliationbasedFScore,
                    truth,
                    y_preds,
                    config,
                )
            return values

        true_events = events_from_binary(truth)
        betas = np.asarray([config["beta"] for config in configs], dtype=float)

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            if not np.any(predicted):
                values[row, :] = 0.0
                continue

            result = pr_from_events(
                events_from_binary(predicted),
                true_events,
                (0, len(truth)),
            )
            precision = float(result["precision"])
            recall = float(result["recall"])
            values[row, :] = fbeta_from_pr(precision, recall, betas)

        return values


class NormalizedAffiliationbasedFScoreBatch(BatchKernel):
    """Batch kernel for ``naff_f``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute normalized affiliation-based F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        if not np.any(truth):
            for column, config in enumerate(configs):
                fill_scalar_column(
                    values,
                    column,
                    NormalizedAffiliationbasedFScore,
                    truth,
                    y_preds,
                    config,
                )
            return values

        true_events = events_from_binary(truth)
        alphas = np.asarray([config["alpha"] for config in configs], dtype=float)
        betas = np.asarray([config["beta"] for config in configs], dtype=float)

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            if not np.any(predicted):
                values[row, :] = 0.0
                continue

            result = pr_from_events(
                events_from_binary(predicted),
                true_events,
                (0, len(truth)),
            )
            precision = float(result["precision"])
            recall = float(result["recall"])
            if recall == 0.0:
                values[row, :] = 0.0
                continue

            normalized_precision = (precision - alphas) / (1.0 - alphas)
            denominator = betas * betas * normalized_precision + recall
            magnitude = (
                (1.0 + betas * betas)
                * np.abs(normalized_precision)
                * recall
            )
            scores = np.zeros(len(configs), dtype=float)
            np.divide(
                magnitude,
                denominator,
                out=scores,
                where=denominator != 0,
            )
            scores = np.where(normalized_precision < 0, -scores, scores)
            values[row, :] = scores

        return values


def _pate_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    configs: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Compute PATE scores for one prediction and every configuration."""

    label_ranges = convert_vector_to_events_pate(y_true)
    predicted_ranges = convert_vector_to_events_pate(y_pred)
    if not predicted_ranges:
        return np.zeros(len(configs), dtype=float)

    early_values = sorted({0, *[int(config["early"]) for config in configs]})
    delay_values = sorted({0, *[int(config["delay"]) for config in configs]})
    cache: Dict[Tuple[int, int], float] = {}

    for early in early_values:
        for delay in delay_values:
            categorized = categorize_predicted_ranges_with_ids(
                predicted_ranges,
                label_ranges,
                early,
                delay,
                len(y_true),
            )
            precision, recall = _apply_weights_fast(categorized, label_ranges)
            cache[(early, delay)] = compute_f1_score(precision, recall)

    scores = np.empty(len(configs), dtype=float)
    for index, config in enumerate(configs):
        early = int(config["early"])
        delay = int(config["delay"])
        scores[index] = float(
            np.mean(
                [
                    cache[(0, 0)],
                    cache[(0, delay)],
                    cache[(early, 0)],
                    cache[(early, delay)],
                ]
            )
        )
    return scores


class PateFScoreBatch(BatchKernel):
    """Batch kernel for ``pate_f1``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute PATE F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            if not np.any(predicted):
                values[row, :] = 0.0
            else:
                values[row, :] = _pate_scores(truth, predicted, configs)
        return values


class TimeTolerantFScoreBatch(BatchKernel):
    """Batch kernel for ``ttf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute time-tolerant F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        true_total = int(np.count_nonzero(truth))
        if true_total == 0:
            values[:, :] = 0.0
            return values

        group_columns: Dict[int, List[int]] = {}
        group_betas: Dict[int, List[float]] = {}
        for column, config in enumerate(configs):
            if float(config["beta"]) == 0.0:
                fill_scalar_column(
                    values,
                    column,
                    TimeTolerantFScore,
                    truth,
                    y_preds,
                    config,
                )
            else:
                tolerance = int(config["t"])
                group_columns.setdefault(tolerance, []).append(column)
                group_betas.setdefault(tolerance, []).append(float(config["beta"]))

        if not group_columns:
            return values
        supported = [column for columns in group_columns.values() for column in columns]
        tolerances = sorted(group_columns)
        beta_arrays = {
            tolerance: np.asarray(values, dtype=float)
            for tolerance, values in group_betas.items()
        }
        # Reuse the scalar dilation helper to keep both paths on the same definition.
        true_dilated = {
            tolerance: TimeTolerantFScore._dilate_binary_mask(  # pylint: disable=protected-access
                truth, tolerance
            )
            for tolerance in tolerances
        }

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            if not np.any(predicted):
                values[row, supported] = 0.0
                continue

            prediction_total = int(np.count_nonzero(predicted))
            precision_recall = {}
            for tolerance in tolerances:
                dilated_prediction = TimeTolerantFScore._dilate_binary_mask(  # pylint: disable=protected-access
                    predicted,
                    tolerance,
                )
                true_positive_recall = int(
                    np.count_nonzero(np.logical_and(truth, dilated_prediction))
                )
                true_positive_precision = int(
                    np.count_nonzero(
                        np.logical_and(predicted, true_dilated[tolerance])
                    )
                )
                recall = true_positive_recall / true_total
                precision = (
                    true_positive_precision / prediction_total
                    if prediction_total > 0
                    else 0.0
                )
                precision_recall[tolerance] = (precision, recall)

            for tolerance, columns in group_columns.items():
                precision, recall = precision_recall[tolerance]
                values[row, columns] = fbeta_from_pr(
                    precision,
                    recall,
                    beta_arrays[tolerance],
                )

        return values
