"""Vectorized batch kernel for the TMEM metric family."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals,too-many-arguments,too-many-positional-arguments,too-many-branches,too-many-statements

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ...metrics.tem.tmem.EnhancedTimeseriesAwareFScore import (
    EnhancedTimeseriesAwareFScore,
)
from ..primitives import segment_bounds
from .base import BatchKernel, fill_scalar_column


class EnhancedTimeseriesAwareFScoreBatch(BatchKernel):
    """Batch kernel for ``etaf``."""

    def _score(
        self,
        overlap: np.ndarray,
        max_anomaly: np.ndarray,
        max_prediction: np.ndarray,
        prediction_weight: np.ndarray,
        prediction_weight_total: float,
        theta_p: float,
        theta_r: float,
    ) -> float:
        """Score one configuration from a precomputed overlap matrix."""

        pruned = overlap.copy()
        while True:
            anomaly_scores = pruned.sum(axis=1) / max_anomaly
            anomaly_ids = np.flatnonzero(
                (anomaly_scores < theta_r) & (anomaly_scores != 0.0)
            )
            pruned[anomaly_ids, :] = 0.0

            prediction_scores = pruned.sum(axis=0) / max_prediction
            prediction_ids = np.flatnonzero(
                (prediction_scores < theta_p) & (prediction_scores != 0.0)
            )
            pruned[:, prediction_ids] = 0.0

            if anomaly_ids.size == 0 and prediction_ids.size == 0:
                break

        anomaly_scores = pruned.sum(axis=1) / max_anomaly
        prediction_scores = pruned.sum(axis=0) / max_prediction

        detection_scores = np.where(
            anomaly_scores >= theta_r,
            1.0,
            anomaly_scores,
        )
        detection_scores = np.where(
            detection_scores < theta_r,
            0.0,
            detection_scores,
        )

        precision_detection = np.where(
            prediction_scores >= theta_p,
            1.0,
            prediction_scores,
        )
        precision_detection = np.where(
            precision_detection < theta_p,
            0.0,
            precision_detection,
        )
        precision_scores = (
            precision_detection + precision_detection * prediction_scores
        ) / 2.0
        precision = (
            float(np.dot(prediction_weight, precision_scores))
            / float(prediction_weight_total)
            if prediction_weight_total > 0.0
            else 0.0
        )

        recall_portion = np.where(anomaly_scores > 1.0, 1.0, anomaly_scores)
        recall_scores = (detection_scores + detection_scores * recall_portion) / 2.0
        recall = float(np.mean(recall_scores)) if recall_scores.size > 0 else 0.0

        if precision + recall == 0.0:
            return 0.0
        return 2.0 * precision * recall / (precision + recall)

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute enhanced time-series-aware F-scores for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values

        truth = np.asarray(y_true, dtype=np.bool_)
        if not np.any(truth):
            for column, config in enumerate(configs):
                fill_scalar_column(
                    values,
                    column,
                    EnhancedTimeseriesAwareFScore,
                    truth,
                    y_preds,
                    config,
                )
            return values

        true_start, true_end = segment_bounds(truth)
        max_anomaly = (true_end - true_start + 1).astype(float)

        threshold_keys: List[Tuple[float, float]] = []
        for config in configs:
            key = (float(config["theta_p"]), float(config["theta_r"]))
            if key not in threshold_keys:
                threshold_keys.append(key)

        for row, prediction in enumerate(y_preds):
            predicted = np.asarray(prediction, dtype=np.bool_)
            if not np.any(predicted):
                values[row, :] = 0.0
                continue

            pred_start, pred_end = segment_bounds(predicted)
            prediction_length = (pred_end - pred_start + 1).astype(float)
            prediction_weight = np.sqrt(prediction_length)
            prediction_weight_total = float(np.sum(prediction_weight))

            overlap = np.maximum(
                0,
                np.minimum(true_end[:, None], pred_end[None, :])
                - np.maximum(true_start[:, None], pred_start[None, :])
                + 1,
            ).astype(float)

            cache: Dict[Tuple[float, float], float] = {}
            for key in threshold_keys:
                cache[key] = self._score(
                    overlap,
                    max_anomaly,
                    prediction_length,
                    prediction_weight,
                    prediction_weight_total,
                    key[0],
                    key[1],
                )

            for column, config in enumerate(configs):
                key = (float(config["theta_p"]), float(config["theta_r"]))
                values[row, column] = cache[key]

        return values
