"""Shared helpers for the binary and continuous PATE kernels."""

# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals

from typing import Any, Dict, List, Sequence, Tuple

from ...utils.functions_pate import extract_id


def _missed_point_weight(
    prediction_range: Sequence[int],
    label_range: Sequence[int],
    buffer_length: int,
) -> float:
    """Weight of one missed point in the PATE partial-miss penalty."""

    label_start, label_end = label_range
    buffer_end = label_start + buffer_length
    length = label_end - label_start + 1
    maximum_distance = length * (length - 1) / 2.0
    point = int(prediction_range[0])
    if point <= buffer_end:
        return 1.0
    if maximum_distance == 0:
        return 1.0
    end = min(label_end, buffer_end)
    count = max(0, end - label_start + 1)
    distance = count * point - (count * (label_start + end) / 2.0)
    return 1.0 - distance / maximum_distance


def _post_buffer_weight(
    prediction_range: Sequence[int],
    label_range: Sequence[int],
    buffer_end: int,
) -> Tuple[float, int]:
    """True-positive weight and point count for a post-buffer range."""

    label_start, label_end = label_range
    start = max(int(prediction_range[0]), label_end + 1)
    end = min(int(prediction_range[1]), buffer_end)
    if start > end:
        return 0.0, 0
    length = label_end - label_start + 1
    maximum_distance = (
        length * buffer_end - (length * (label_start + label_end) / 2.0)
    )
    if maximum_distance == 0:
        count = end - start + 1
        return float(count), count
    count = end - start + 1
    prediction_sum = (start + end) * count / 2.0
    label_sum = (label_start + label_end) * length / 2.0
    total = length * prediction_sum - count * label_sum
    return count - total / maximum_distance, count


def _pre_buffer_weight(
    prediction_range: Sequence[int],
    label_range: Sequence[int],
    buffer_start: int,
) -> Tuple[float, int]:
    """True-positive weight and point count for a pre-buffer range."""

    label_start, label_end = label_range
    start = max(int(prediction_range[0]), buffer_start)
    end = min(int(prediction_range[1]), label_start - 1)
    if start > end:
        return 0.0, 0
    length = label_end - label_start + 1
    maximum_distance = (
        (length * (label_start + label_end) / 2.0) - length * buffer_start
    )
    if maximum_distance == 0:
        count = end - start + 1
        return float(count), count
    count = end - start + 1
    prediction_sum = (start + end) * count / 2.0
    label_sum = (label_start + label_end) * length / 2.0
    total = count * label_sum - length * prediction_sum
    return count - total / maximum_distance, count


def _apply_weights_fast(
    categorized: Dict[str, List[Dict[str, Any]]],
    label_ranges: Sequence[Sequence[int]],
) -> Tuple[float, float]:
    """Compute PATE precision and recall from categorized ranges."""

    true_by_label: Dict[int, List[Dict[str, Any]]] = {}
    for item in categorized["true_detection"]:
        true_by_label.setdefault(extract_id(item["id"]), []).append(item)

    true_positive = 0.0
    false_positive = 0.0
    false_negative = 0.0
    for item in categorized["true_detection"]:
        true_positive += item["range"][1] - item["range"][0] + 1

    for item in categorized["partial_missed"]:
        label_id = extract_id(item["id"])
        if label_id in true_by_label:
            false_negative += _missed_point_weight(
                item["range"],
                label_ranges[label_id],
                true_by_label[label_id][0]["range"][1]
                - true_by_label[label_id][0]["range"][0]
                + 1,
            )

    for category in ("post_buffer", "pre_buffer"):
        for item in categorized[category]:
            label_id = extract_id(item["id"])
            length = item["range"][1] - item["range"][0] + 1
            if category == "post_buffer":
                weight, _ = _post_buffer_weight(
                    item["range"],
                    label_ranges[label_id],
                    item["post_buffer_end"],
                )
                true_positive += weight
                false_positive += length - weight
            elif label_id in true_by_label:
                weight, _ = _pre_buffer_weight(
                    item["range"],
                    label_ranges[label_id],
                    item["pre_buffer_start"],
                )
                true_positive += weight
                false_positive += length - weight
            else:
                false_positive += length

    for item in categorized["outside"]:
        false_positive += item["range"][1] - item["range"][0] + 1

    for label_id, label_range in enumerate(label_ranges):
        if label_id not in true_by_label:
            false_negative += label_range[1] - label_range[0] + 1

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = (
        true_positive / precision_denominator
        if precision_denominator > 0
        else 0.0
    )
    recall = (
        true_positive / recall_denominator
        if recall_denominator > 0
        else 0.0
    )
    return precision, recall
