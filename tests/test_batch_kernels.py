# Test names describe the behaviour under check.
# pylint: disable=duplicate-code,missing-function-docstring,missing-class-docstring
"""Equivalence tests for optimized batch kernels."""

import unittest
import warnings

import numpy as np

from tsadmetrics.batch import BatchEvaluator
from tsadmetrics.batch.kernels.registry import available_kernels
from tsadmetrics.metrics.Registry import Registry

_CONFIGS = {
    "wdd": [{}, {"k": 1}, {"k": 10}],
    "taf": [
        {},
        {"delta": 0},
        {"delta": 10},
        {"past_range": True, "delta": 0.5},
    ],
    "paklf": [{}, {"k": 0.1, "l": 0}, {"k": 0.5, "l": 5}],
    "rbf": [
        {},
        {"p_bias": "front", "r_bias": "back", "cardinality_mode": "reciprocal"},
        {"p_alpha": 0.0, "r_alpha": 1.0},
    ],
    "bpaf": [{}, {"w": 0}, {"w": 10}],
    "pate_f1": [{}, {"early": 0, "delay": 0}, {"early": 2, "delay": 3}],
    "aff_f": [{}, {"beta": 0.1}, {"beta": 10.0}],
    "naff_f": [{}, {"alpha": 0.3, "beta": 1.0}, {"alpha": 0.5, "beta": 5.0}],
    "ttf": [{}, {"t": 0}, {"t": 3}],
    "lsaf": [{}, {"ni": 2}, {"ni": 5, "beta": 2.0}],
    "etaf": [
        {},
        {"theta_p": 0.0, "theta_r": 0.0},
        {"theta_p": 0.8, "theta_r": 0.8},
    ],
    "pwf": [{}, {"beta": 0.1}, {"beta": 10.0}],
    "dicec": [{}],
    "adc": [{}],
    "dair": [{}, {"k": 0}, {"k": 10}],
    "tdir": [{}, {"k": 0}, {"k": 10}],
    "pakf": [{}, {"k": 0.1}, {"k": 0.8}, {"k": 0.5, "beta": 2.0}],
    "cf": [{}, {"beta": 0.1}, {"beta": 10.0}],
    "swf": [{}, {"beta": 0.1}, {"beta": 10.0}],
    "paf": [{}, {"beta": 0.1}, {"beta": 10.0}],
    "mttd": [{}],
    "eds": [{}],
    "dtpaf": [{}, {"k": 0}, {"k": 5}, {"k": 3, "beta": 2.0}],
    "nab_score": [{}],
    "add": [{}],
    "td": [{"distance": "absolute"}, {"distance": "squared"}],
}

_CONTINUOUS_CONFIGS = {
    "pak": [{}],
    "pw_auc_roc": [{}],
    "pw_auc_pr": [{}],
    "pa_auc_roc": [{}],
    "pa_auc_pr": [{}],
    "vus_roc": [{"window": 0}, {"window": 2}],
    "vus_pr": [{"window": 0}, {"window": 2}],
    "pate": [
        {},
        {"early": 0, "delay": 0},
        {"early": 5, "delay": 3},
    ],
}


def _random_case(seed=0, length=120, n_predictions=6):
    rng = np.random.default_rng(seed)
    truth = np.zeros(length, dtype=int)
    for start in (5, 30, 70):
        truth[start:start + rng.integers(3, 10)] = 1

    predictions = rng.integers(0, 2, size=(n_predictions, length))
    predictions[0, :] = 0
    predictions[1, :] = 1
    predictions[2, 5:12] = 1
    predictions[2, 30:35] = 1
    predictions[3, 65:80] = 1
    return truth, predictions


def _scalar_values(metric_name, y_true, y_preds, configs):
    values = []
    for config in configs:
        metric = Registry.get_metric(metric_name, **config)
        values.append([metric.compute(y_true, prediction) for prediction in y_preds])
    return np.asarray(values, dtype=float).T


def _exceptions_match(test_case, metric_name, y_true, y_preds, configs):
    scalar_error = None
    batch_error = None
    try:
        scalar_values = _scalar_values(metric_name, y_true, y_preds, configs)
    except Exception as error:  # pylint: disable=broad-except
        scalar_error = error
    try:
        batch_values = BatchEvaluator(metric_name, y_true, y_preds, configs).compute().values
    except Exception as error:  # pylint: disable=broad-except
        batch_error = error

    if scalar_error is not None:
        test_case.assertIsNotNone(batch_error)
        test_case.assertIsInstance(batch_error, type(scalar_error))
        return
    test_case.assertIsNone(batch_error)
    np.testing.assert_allclose(
        batch_values,
        scalar_values,
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    )


class TestBatchKernels(unittest.TestCase):
    def setUp(self):
        self._old_warning_filters = warnings.filters[:]
        warnings.simplefilter("ignore", RuntimeWarning)
        self.addCleanup(self._restore_warning_filters)

    def _restore_warning_filters(self):
        warnings.filters[:] = self._old_warning_filters

    def test_every_optimized_metric_has_a_kernel(self):
        self.assertEqual(
            set(available_kernels()),
            set(_CONFIGS) | set(_CONTINUOUS_CONFIGS),
        )

    def test_random_predictions_match_scalar(self):
        y_true, y_preds = _random_case()
        for metric_name, configs in _CONFIGS.items():
            with self.subTest(metric=metric_name):
                values = BatchEvaluator(
                    metric_name,
                    y_true,
                    y_preds,
                    configs,
                ).compute().values
                expected = _scalar_values(metric_name, y_true, y_preds, configs)
                np.testing.assert_allclose(
                    values,
                    expected,
                    rtol=0,
                    atol=1e-12,
                    equal_nan=True,
                )

    def test_uniform_predictions_match_scalar(self):
        y_true, _ = _random_case()
        predictions = np.zeros((3, len(y_true)), dtype=int)
        predictions[1, 5:12] = 1
        predictions[2, :] = 1
        for metric_name, configs in _CONFIGS.items():
            with self.subTest(metric=metric_name):
                values = BatchEvaluator(
                    metric_name,
                    y_true,
                    predictions,
                    configs,
                ).compute().values
                expected = _scalar_values(metric_name, y_true, predictions, configs)
                np.testing.assert_allclose(
                    values,
                    expected,
                    rtol=0,
                    atol=1e-12,
                    equal_nan=True,
                )

    def test_empty_predictions_match_scalar(self):
        y_true, _ = _random_case()
        predictions = np.empty((0, len(y_true)), dtype=int)
        for metric_name, configs in _CONFIGS.items():
            with self.subTest(metric=metric_name):
                values = BatchEvaluator(
                    metric_name,
                    y_true,
                    predictions,
                    configs,
                ).compute().values
                self.assertEqual(values.shape, (0, len(configs)))

    def test_no_true_anomalies_match_scalar_behaviour(self):
        _, predictions = _random_case()
        truth = np.zeros(predictions.shape[1], dtype=int)
        for metric_name, configs in _CONFIGS.items():
            with self.subTest(metric=metric_name):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    _exceptions_match(
                        self,
                        metric_name,
                        truth,
                        predictions,
                        configs,
                    )

    def test_no_predicted_anomalies_match_scalar(self):
        y_true, _ = _random_case()
        predictions = np.zeros((4, len(y_true)), dtype=int)
        for metric_name, configs in _CONFIGS.items():
            with self.subTest(metric=metric_name):
                values = BatchEvaluator(
                    metric_name,
                    y_true,
                    predictions,
                    configs,
                ).compute().values
                expected = _scalar_values(metric_name, y_true, predictions, configs)
                np.testing.assert_allclose(
                    values,
                    expected,
                    rtol=0,
                    atol=1e-12,
                    equal_nan=True,
                )

    def test_dair_tdir_match_python_slice_boundaries(self):
        truth = np.zeros(30, dtype=int)
        truth[2:4] = 1
        truth[20:22] = 1
        predictions = np.zeros((2, 30), dtype=int)
        predictions[0, 21] = 1
        predictions[1, 2:22] = 1
        configs = [{"k": 10}]
        for metric_name in ("dair", "tdir"):
            with self.subTest(metric=metric_name):
                values = BatchEvaluator(
                    metric_name,
                    truth,
                    predictions,
                    configs,
                ).compute().values
                expected = _scalar_values(metric_name, truth, predictions, configs)
                np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)

    def test_continuous_kernels_match_scalar(self):
        y_true, _ = _random_case(length=80)
        rng = np.random.default_rng(17)
        scores = rng.random((3, len(y_true)))
        for metric_name, configs in _CONTINUOUS_CONFIGS.items():
            with self.subTest(metric=metric_name):
                values = BatchEvaluator(
                    metric_name,
                    y_true,
                    scores,
                    configs,
                ).compute().values
                expected = []
                for config in configs:
                    metric = Registry.get_metric(metric_name, **config)
                    expected.append(
                        [metric.compute(y_true, row) for row in scores]
                    )
                expected = np.asarray(expected, dtype=float).T
                np.testing.assert_allclose(
                    values,
                    expected,
                    rtol=0,
                    atol=1e-12,
                    equal_nan=True,
                )

    def test_pointwise_hits_are_independent_of_label_dtype(self):
        for dtype in (np.bool_, np.int8, np.uint8, object):
            truth = np.zeros(400, dtype=dtype)
            truth[:300] = 1
            predictions = np.zeros((2, 400), dtype=dtype)
            predictions[0] = truth
            predictions[1, 50:] = 1
            # The second prediction has 250 hits. All 350 tied scores qualify.
            for name, inputs, expected in (
                ("dicec", predictions, [[1.0], [2 * 250 / (300 + 350)]]),
                ("pak", predictions.astype(float), [[1.0], [250 / 350]]),
            ):
                with self.subTest(dtype=dtype, metric=name):
                    scalar = _scalar_values(name, truth, inputs, [{}])
                    batch = BatchEvaluator(name, truth, inputs, [{}]).compute().values
                    np.testing.assert_allclose(scalar, expected, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(batch, expected, rtol=0, atol=1e-12)

    def test_dice_uint8_dot_matches_scalar(self):
        truth = np.zeros(1000, dtype=np.uint8)
        truth[:300] = 1
        predictions = np.zeros((2, 1000), dtype=np.uint8)
        predictions[0] = truth
        predictions[1, :350] = 1
        values = BatchEvaluator("dicec", truth, predictions, [{}]).compute().values
        expected = _scalar_values("dicec", truth, predictions, [{}])
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)

    def test_precision_at_k_uint8_dot_matches_scalar(self):
        truth = np.zeros(1000, dtype=np.uint8)
        truth[:300] = 1
        rng = np.random.default_rng(13)
        scores = truth.astype(float) + rng.random(1000) * 0.01
        values = BatchEvaluator("pak", truth, scores[None, :], [{}]).compute().values
        expected = np.asarray(
            [[Registry.get_metric("pak").compute(truth, scores)]]
        )
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)

    def test_precision_at_k_matches_scalar(self):
        y_true, _ = _random_case()
        rng = np.random.default_rng(11)
        scores = rng.random((5, len(y_true)))
        values = BatchEvaluator("pak", y_true, scores, [{}]).compute().values
        expected = np.asarray(
            [[Registry.get_metric("pak").compute(y_true, row)] for row in scores]
        )
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)

    def test_rbf_unsupported_bias_uses_scalar_column(self):
        y_true, y_preds = _random_case()
        configs = [{"p_bias": "udf_delta", "r_bias": "flat"}]
        values = BatchEvaluator("rbf", y_true, y_preds, configs).compute().values
        expected = _scalar_values("rbf", y_true, y_preds, configs)
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)

    def test_rbf_invalid_bias_propagates_error(self):
        y_true, y_preds = _random_case()
        configs = [{"p_bias": "not_a_bias"}]
        with self.assertRaises(ValueError):
            BatchEvaluator("rbf", y_true, y_preds, configs).compute()

    def test_taf_non_integer_delta_uses_scalar_column(self):
        y_true, y_preds = _random_case()
        configs = [{"delta": 1.5, "past_range": False}]
        _exceptions_match(self, "taf", y_true, y_preds, configs)

    def test_wdd_no_true_anomalies_with_large_tolerance(self):
        truth = np.zeros(50, dtype=int)
        predictions = np.zeros((3, 50), dtype=int)
        predictions[1, 5:10] = 1
        predictions[2, ::3] = 1
        configs = [{"k": 5}, {"k": 100}]
        values = BatchEvaluator("wdd", truth, predictions, configs).compute().values
        expected = _scalar_values("wdd", truth, predictions, configs)
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)

    def test_ttf_zero_beta_uses_scalar_column(self):
        y_true, _ = _random_case()
        predictions = np.ones((2, len(y_true)), dtype=int)
        configs = [{"t": 2, "beta": 0.0}]
        _exceptions_match(self, "ttf", y_true, predictions, configs)
