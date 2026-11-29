"""Vectorized batch kernels for the PTDM metric family."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals,too-many-arguments,too-many-positional-arguments,too-many-branches,too-many-statements

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ...metrics.tem.ptdm.TimeseriesAwareFScore import TimeseriesAwareFScore
from ...metrics.tem.ptdm.WeightedDetectionDifference import WeightedDetectionDifference
from ..primitives import fbeta_from_pr, segment_bounds
from .base import BatchKernel, fill_scalar_column


class WeightedDetectionDifferenceBatch(BatchKernel):
    """Batch kernel for ``wdd``."""

    def __init__(self) -> None:
        """Create the scalar helper used for truth-dependent features."""

        self._scalar = WeightedDetectionDifference()

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute weighted detection differences for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        # Reuse the scalar reference helpers so both paths share the same formulas.
        true_weights = self._scalar._true_positive_weights(truth)  # pylint: disable=protected-access
        distances = self._scalar._nearest_true_distances(truth)  # pylint: disable=protected-access

        tolerances = {
            int(config["k"]): max(int(config["k"]), 1)
            for config in configs
        }
        if np.any(truth):
            penalties = {
                key: np.minimum(1.0, distances / float(tolerance))
                for key, tolerance in tolerances.items()
            }
        else:
            penalties = {
                key: np.ones(len(truth), dtype=float)
                for key in tolerances
            }

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            if not np.any(predicted):
                values[row, :] = 0.0
                continue

            true_positive_mask = np.logical_and(predicted, truth)
            false_positive_mask = np.logical_and(predicted, np.logical_not(truth))
            weighted_sum = float(np.sum(true_weights[true_positive_mask]))
            false_alarms = int(np.count_nonzero(false_positive_mask))

            if false_alarms == 0:
                values[row, :] = weighted_sum
                continue

            for column, config in enumerate(configs):
                penalty = penalties[int(config["k"])][false_positive_mask]
                values[row, column] = (
                    weighted_sum - float(np.mean(penalty)) * false_alarms
                )

        return values


def _ambiguous_bounds(
    true_start: np.ndarray,
    true_end: np.ndarray,
    past_range: bool,
    delta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the ambiguous window that follows each true segment."""

    starts = true_end + 1
    if past_range:
        ends = starts + (delta * (true_end - true_start)).astype(int)
    else:
        ends = starts + int(delta)

    if len(true_start) > 1:
        too_long = ends[:-1] > true_start[1:]
        ends[:-1] = np.where(too_long, true_start[1:] - 1, ends[:-1])

    valid = starts <= ends
    return (
        np.where(valid, starts, -2),
        np.where(valid, ends, -1),
    )


def _decaying_prefix(size: int, start: int, end: int) -> np.ndarray:
    """Build the prefix sum of the decaying function over one window."""

    prefix = np.zeros(size + 1, dtype=float)
    if start < 0 or end < start or start >= size:
        return prefix

    original_end = end
    last = min(end, size - 1)
    total = 0.0
    for timestamp in range(start, last + 1):
        if original_end == start:
            normalized = -6.0
        else:
            normalized = -6.0 + (
                float(timestamp - start) * 12.0 / float(original_end - start)
            )
        total += 1.0 / (1.0 + math.exp(normalized))
        prefix[timestamp + 1] = total
    prefix[last + 1:] = total
    return prefix


def _score_matrix(
    pred_start: np.ndarray,
    pred_end: np.ndarray,
    true_start: np.ndarray,
    true_end: np.ndarray,
    ambiguous_start: np.ndarray,
    ambiguous_end: np.ndarray,
    prefixes: Sequence[np.ndarray],
) -> np.ndarray:
    """Compute overlap scores between every prediction and true segment."""

    scores = np.zeros((len(pred_start), len(true_start)), dtype=float)
    for anomaly_id, (start, end) in enumerate(zip(true_start, true_end)):
        overlap_start = np.maximum(pred_start, start)
        overlap_end = np.minimum(pred_end, end)
        scores[:, anomaly_id] += np.maximum(0, overlap_end - overlap_start + 1)

        window_start = int(ambiguous_start[anomaly_id])
        window_end = int(ambiguous_end[anomaly_id])
        if window_start < 0 or window_end <= window_start:
            continue

        left = np.maximum(pred_start, window_start)
        right = np.minimum(pred_end, window_end)
        valid = left <= right
        prefix = prefixes[anomaly_id]
        scores[:, anomaly_id] += np.where(
            valid,
            prefix[right + 1] - prefix[left],
            0.0,
        )

    return scores


def _exact_score_matrix(
    pred_start: np.ndarray,
    pred_end: np.ndarray,
    true_start: np.ndarray,
    true_end: np.ndarray,
    ambiguous_start: np.ndarray,
    ambiguous_end: np.ndarray,
) -> np.ndarray:
    """Compute the score matrix without prefix-sum rounding differences."""

    scores = np.zeros((len(pred_start), len(true_start)), dtype=float)
    for pred_id, (start, end) in enumerate(zip(pred_start, pred_end)):
        prediction_start = int(start)
        prediction_end = int(end)
        for anomaly_id, (true_start_value, true_end_value) in enumerate(
            zip(true_start, true_end)
        ):
            value = float(
                max(
                    0,
                    min(prediction_end, int(true_end_value))
                    - max(prediction_start, int(true_start_value))
                    + 1,
                )
            )
            window_start = int(ambiguous_start[anomaly_id])
            window_end = int(ambiguous_end[anomaly_id])
            if window_start < window_end:
                decay = 0.0
                for timestamp in range(
                    max(prediction_start, window_start),
                    min(prediction_end, window_end) + 1,
                ):
                    normalized = -6.0 + (
                        float(timestamp - window_start)
                        * 12.0
                        / float(window_end - window_start)
                    )
                    decay += 1.0 / (1.0 + math.exp(normalized))
                value += decay
            scores[pred_id, anomaly_id] = value
    return scores


def _taf_truth_features(
    y_true: np.ndarray,
    keys: Sequence[Tuple[bool, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[Tuple[bool, float], Dict[str, Any]]]:
    """Precompute truth-dependent TAF features once per batch."""

    true_start, true_end = segment_bounds(y_true)
    max_anomaly = (true_end - true_start + 1).astype(float)
    features: Dict[Tuple[bool, float], Dict[str, Any]] = {}

    for past_range, delta in keys:
        ambiguous_start, ambiguous_end = _ambiguous_bounds(
            true_start,
            true_end,
            past_range,
            delta,
        )
        prefixes = [
            _decaying_prefix(len(y_true), int(start), int(end))
            for start, end in zip(ambiguous_start, ambiguous_end)
        ]
        features[(past_range, delta)] = {
            "ambiguous_start": ambiguous_start,
            "ambiguous_end": ambiguous_end,
            "prefixes": prefixes,
        }

    return true_start, true_end, max_anomaly, features


def _taf_prediction_features(
    pred_start: np.ndarray,
    pred_end: np.ndarray,
    true_start: np.ndarray,
    true_end: np.ndarray,
    truth_features: Dict[Tuple[bool, float], Dict[str, Any]],
    keys: Sequence[Tuple[bool, float]],
) -> Dict[Tuple[bool, float], Dict[str, Any]]:
    """Precompute prediction-dependent TAF features for one prediction."""

    max_prediction = (pred_end - pred_start + 1).astype(float)
    features: Dict[Tuple[bool, float], Dict[str, Any]] = {}

    for key in keys:
        truth_feature = truth_features[key]
        scores = _score_matrix(
            pred_start,
            pred_end,
            true_start,
            true_end,
            truth_feature["ambiguous_start"],
            truth_feature["ambiguous_end"],
            truth_feature["prefixes"],
        )
        features[key] = {
            "scores": scores,
            "max_prediction": max_prediction,
            "ambiguous_start": truth_feature["ambiguous_start"],
            "ambiguous_end": truth_feature["ambiguous_end"],
            "exact": None,
        }

    return features


class TimeseriesAwareFScoreBatch(BatchKernel):
    """Batch kernel for ``taf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute time-series-aware F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        if not np.any(truth):
            values[:, :] = 0.0
            return values

        supported: List[int] = []
        unsupported: List[int] = []
        keys = set()
        for column, config in enumerate(configs):
            delta = float(config["delta"])
            if not bool(config["past_range"]) and not isinstance(
                config["delta"], (int, np.integer)
            ):
                unsupported.append(column)
                continue
            supported.append(column)
            keys.add((bool(config["past_range"]), delta))

        for column in unsupported:
            fill_scalar_column(
                values,
                column,
                TimeseriesAwareFScore,
                truth,
                y_preds,
                configs[column],
            )

        if not supported:
            return values

        true_start, true_end, max_anomaly, truth_features = _taf_truth_features(
            truth,
            sorted(keys),
        )
        key_list = sorted(keys)

        theta_by_key: Dict[Tuple[bool, float], List[float]] = {}
        groups_by_key: Dict[
            Tuple[bool, float],
            List[Tuple[float, float, List[int], np.ndarray]],
        ] = {}
        grouped: Dict[
            Tuple[Tuple[bool, float], float, float],
            Tuple[List[int], List[float]],
        ] = {}
        for column in supported:
            config = configs[column]
            key = (bool(config["past_range"]), float(config["delta"]))
            theta = float(config["theta"])
            alpha = float(config["alpha"])
            grouped.setdefault((key, theta, alpha), ([], []))[0].append(column)
            grouped[(key, theta, alpha)][1].append(float(config["beta"]))

        for (key, theta, alpha), (columns, betas) in grouped.items():
            theta_by_key.setdefault(key, []).append(theta)
            groups_by_key.setdefault(key, []).append(
                (theta, alpha, columns, np.asarray(betas, dtype=float))
            )
        for key, theta_values in theta_by_key.items():
            theta_by_key[key] = sorted(set(theta_values))

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            if not np.any(predicted):
                values[row, supported] = 0.0
                continue

            pred_start, pred_end = segment_bounds(predicted)
            features = _taf_prediction_features(
                pred_start,
                pred_end,
                true_start,
                true_end,
                truth_features,
                key_list,
            )

            for key in key_list:
                feature = features[key]
                scores = feature["scores"]
                max_prediction = feature["max_prediction"]
                prediction_score = scores.sum(axis=1) / max_prediction
                anomaly_score = np.minimum(1.0, scores.sum(axis=0) / max_anomaly)

                if any(
                    np.any(np.abs(prediction_score - theta) < 1e-10)
                    or np.any(np.abs(anomaly_score - theta) < 1e-10)
                    for theta in theta_by_key[key]
                ):
                    if feature["exact"] is None:
                        exact = _exact_score_matrix(
                            pred_start,
                            pred_end,
                            true_start,
                            true_end,
                            feature["ambiguous_start"],
                            feature["ambiguous_end"],
                        )
                        feature["exact"] = (
                            np.asarray(
                                [sum(exact[index, :]) for index in range(exact.shape[0])],
                                dtype=float,
                            ),
                            np.asarray(
                                [sum(exact[:, index]) for index in range(exact.shape[1])],
                                dtype=float,
                            ),
                        )
                    exact_prediction, exact_anomaly = feature["exact"]
                    prediction_score = exact_prediction / max_prediction
                    anomaly_score = np.minimum(1.0, exact_anomaly / max_anomaly)

                prediction_mean = float(np.mean(prediction_score))
                anomaly_mean = float(np.mean(anomaly_score))
                score_cache = {}
                for theta in theta_by_key[key]:
                    score_cache[theta] = (
                        prediction_mean,
                        float(np.mean(prediction_score >= theta)),
                        anomaly_mean,
                        float(np.mean(anomaly_score >= theta)),
                    )

                for theta, alpha, columns, betas in groups_by_key[key]:
                    prediction_mean, prediction_detected, anomaly_mean, anomaly_detected = (
                        score_cache[theta]
                    )
                    precision = (
                        alpha * prediction_detected
                        + (1.0 - alpha) * prediction_mean
                    )
                    recall = (
                        alpha * anomaly_detected
                        + (1.0 - alpha) * anomaly_mean
                    )
                    values[row, columns] = fbeta_from_pr(precision, recall, betas)

        return values


class PointadjustedAtKLFScoreBatch(BatchKernel):
    """Batch kernel for ``paklf``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute point-adjusted at K% F-scores with tolerance windows."""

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
        tolerance_values = sorted(
            {int(config["l"]) for config in configs if int(config["l"]) >= 0}
        )
        group_columns: Dict[Tuple[float, int], List[int]] = {}
        group_betas: Dict[Tuple[float, int], List[float]] = {}
        for column, config in enumerate(configs):
            key = (float(config["k"]), int(config["l"]))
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

            correct = np.asarray(
                [int(np.count_nonzero(predicted[start:end + 1]))
                 for start, end in zip(starts, ends)],
                dtype=np.int64,
            )
            original_false_positives = int(
                np.count_nonzero(np.logical_and(predicted, np.logical_not(truth)))
            )

            expanded_by_tolerance = {-1: correct}
            for tolerance in tolerance_values:
                expanded = np.zeros(len(starts), dtype=np.int64)
                for index, (start, end) in enumerate(zip(starts, ends)):
                    if correct[index] == 0:
                        continue
                    positions = np.flatnonzero(predicted[start:end + 1]) + int(start)
                    difference = np.zeros(int(end - start) + 2, dtype=np.int32)
                    for position in positions:
                        left = max(int(start), int(position) - tolerance)
                        right = min(int(end), int(position) + tolerance)
                        if left <= right:
                            difference[left - int(start)] += 1
                            difference[right - int(start) + 1] -= 1
                    expanded[index] = int(
                        np.count_nonzero(np.cumsum(difference[:-1]) > 0)
                    )
                expanded_by_tolerance[tolerance] = expanded

            for (k, tolerance), columns in group_columns.items():
                qualified = (correct > 0) & ~((correct / lengths) < k)
                expanded = expanded_by_tolerance[
                    tolerance if tolerance >= 0 else -1
                ]
                true_positives = int(
                    np.sum(np.where(qualified, expanded, correct), dtype=np.int64)
                )
                false_positives = original_false_positives
                false_negatives = true_total - true_positives

                precision = (
                    true_positives / (true_positives + false_positives)
                    if true_positives + false_positives > 0
                    else 0.0
                )
                recall = (
                    true_positives / (true_positives + false_negatives)
                    if true_positives + false_negatives > 0
                    else 0.0
                )
                values[row, columns] = fbeta_from_pr(
                    precision,
                    recall,
                    beta_arrays[(k, tolerance)],
                )

        return values
