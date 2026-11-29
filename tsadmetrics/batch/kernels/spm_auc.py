"""Vectorized batch kernels for point-wise AUC metrics."""

# Numerical kernels keep intermediate arrays local to avoid hidden state.
# pylint: disable=duplicate-code,too-few-public-methods,too-many-locals

import warnings
from typing import Any, Mapping, Sequence

import numpy as np

from ...metrics.spm.PointwiseAucPr import PointwiseAucPr
from ...metrics.spm.PointwiseAucRoc import PointwiseAucRoc
from ...utils.functions_auc import auc
from .base import BatchKernel, fill_scalar_column


def _binary_counts(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> tuple:
    """Sort scores and accumulate true/false positives per row."""

    truth = np.asarray(y_true, dtype=np.bool_)
    scores = np.asarray(y_scores)
    order = np.argsort(scores, axis=1, kind="quicksort")[:, ::-1]
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    sorted_truth = truth[order]
    true_positives = np.cumsum(sorted_truth, axis=1, dtype=np.int64)
    ranks = np.arange(1, scores.shape[1] + 1, dtype=np.int64)
    false_positives = ranks[None, :] - true_positives
    distinct = np.ones(scores.shape, dtype=np.bool_)
    distinct[:, :-1] = sorted_scores[:, 1:] != sorted_scores[:, :-1]
    return false_positives, true_positives, distinct


class PointwiseAucRocBatch(BatchKernel):
    """Batch kernel for ``pw_auc_roc``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute point-wise AUC-ROC for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values
        if y_preds.shape[1] == 0:
            for column, config in enumerate(configs):
                fill_scalar_column(
                    values,
                    column,
                    PointwiseAucRoc,
                    y_true,
                    y_preds,
                    config,
                )
            return values

        false_positives, true_positives, distinct = _binary_counts(
            y_true,
            y_preds,
        )
        for row in range(y_preds.shape[0]):
            indices = np.flatnonzero(distinct[row])
            fps = false_positives[row, indices]
            tps = true_positives[row, indices]

            if fps.size > 2:
                optimal = np.where(
                    np.r_[
                        True,
                        np.logical_or(np.diff(fps, 2), np.diff(tps, 2)),
                        True,
                    ]
                )[0]
                fps = fps[optimal]
                tps = tps[optimal]

            curve_fps = np.r_[0.0, fps]
            curve_tps = np.r_[0.0, tps]
            if curve_fps[-1] <= 0:
                warnings.warn(
                    "No negative samples in y_true, false positive value should be "
                    "meaningless."
                )
                fpr = np.repeat(np.nan, curve_fps.shape)
            else:
                fpr = curve_fps / curve_fps[-1]
            if curve_tps[-1] <= 0:
                warnings.warn(
                    "No positive samples in y_true, true positive value should be "
                    "meaningless"
                )
                tpr = np.repeat(np.nan, curve_tps.shape)
            else:
                tpr = curve_tps / curve_tps[-1]
            values[row, :] = auc(fpr, tpr)

        return values


class PointwiseAucPrBatch(BatchKernel):
    """Batch kernel for ``pw_auc_pr``."""

    def compute(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        configs: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Compute point-wise AUC-PR for every prediction."""

        values = np.empty((y_preds.shape[0], len(configs)), dtype=float)
        if values.size == 0:
            return values
        if y_preds.shape[1] == 0:
            for column, config in enumerate(configs):
                fill_scalar_column(
                    values,
                    column,
                    PointwiseAucPr,
                    y_true,
                    y_preds,
                    config,
                )
            return values

        false_positives, true_positives, distinct = _binary_counts(
            y_true,
            y_preds,
        )
        for row in range(y_preds.shape[0]):
            indices = np.flatnonzero(distinct[row])
            fps = false_positives[row, indices]
            tps = true_positives[row, indices]

            positives = tps + fps
            precision = np.zeros_like(tps, dtype=float)
            np.divide(tps, positives, out=precision, where=positives != 0)
            if tps[-1] == 0:
                warnings.warn(
                    "No positive class found in y_true, recall is set to one for all "
                    "thresholds."
                )
                recall = np.ones_like(tps, dtype=float)
            else:
                recall = tps / tps[-1]

            precision = np.hstack((precision[::-1], 1.0))
            recall = np.hstack((recall[::-1], 0.0))
            values[row, :] = float(np.dot(-np.diff(recall), precision[:-1]))

        return values
