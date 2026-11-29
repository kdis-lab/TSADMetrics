"""Small numeric helpers shared by vectorized batch kernels."""

from typing import Tuple

import numpy as np


def segment_bounds(series: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return closed bounds of the runs of ones in a binary series.

    Parameters:
        series (np.ndarray):
            One-dimensional binary array.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            Start and end indices of each run of ones.
    """

    values = np.asarray(series, dtype=np.bool_)
    transitions = np.diff(values.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1) - 1
    return starts, ends


def events_from_binary(series: np.ndarray) -> list:
    """Return half-open event intervals from a binary series.

    The affiliation metrics represent an anomalous point ``i`` as the interval
    ``[i, i + 1)``.

    Parameters:
        series (np.ndarray):
            One-dimensional binary array.

    Returns:
        list:
            List of ``(start, stop)`` tuples.
    """

    starts, ends = segment_bounds(series)
    return [(int(start), int(end) + 1) for start, end in zip(starts, ends)]


def dilate_binary_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a binary mask by a closed radius.

    Parameters:
        mask (np.ndarray):
            One-dimensional binary array.
        radius (int):
            Number of positions added on each side. Negative radii produce an
            all-false mask.

    Returns:
        np.ndarray:
            Dilated boolean mask.
    """

    values = np.asarray(mask, dtype=np.bool_)
    size = int(values.size)
    if size == 0 or radius < 0:
        return np.zeros(size, dtype=np.bool_)

    indices = np.flatnonzero(values)
    if indices.size == 0:
        return np.zeros(size, dtype=np.bool_)

    left = np.maximum(0, indices - radius)
    right = np.minimum(size - 1, indices + radius)

    difference = np.zeros(size + 1, dtype=np.int32)
    np.add.at(difference, left, 1)
    np.add.at(difference, right + 1, -1)
    return np.cumsum(difference[:-1], dtype=np.int64) > 0


def fbeta_from_pr(precision: np.ndarray, recall: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Combine precision and recall into an F-beta score.

    The inputs may be scalars or arrays with the same shape. Entries with zero
    precision and recall produce zero.

    Parameters:
        precision (np.ndarray):
            Precision values.
        recall (np.ndarray):
            Recall values.
        beta (np.ndarray):
            Beta values.

    Returns:
        np.ndarray:
            F-beta scores.
    """

    precision = np.asarray(precision, dtype=float)
    recall = np.asarray(recall, dtype=float)
    beta = np.asarray(beta, dtype=float)
    beta_squared = beta * beta
    denominator = beta_squared * precision + recall
    numerator = (1.0 + beta_squared) * precision * recall
    result = np.zeros(np.broadcast(precision, recall, beta).shape, dtype=float)
    np.divide(numerator, denominator, out=result, where=denominator != 0)
    return result


def union_length(intervals: np.ndarray, size: int) -> int:
    """Return the number of positions covered by closed intervals.

    Parameters:
        intervals (np.ndarray):
            Array with shape ``(n, 2)`` containing closed intervals.
        size (int):
            Length of the coordinate space.

    Returns:
        int:
            Number of covered positions.
    """

    if intervals.size == 0 or size <= 0:
        return 0
    difference = np.zeros(size + 1, dtype=np.int32)
    for left, right in intervals:
        left = max(0, int(left))
        right = min(size - 1, int(right))
        if left <= right:
            difference[left] += 1
            difference[right + 1] -= 1
    return int(np.count_nonzero(np.cumsum(difference[:-1]) > 0))
