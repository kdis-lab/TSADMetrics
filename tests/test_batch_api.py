# Test names describe the behaviour under check.
# pylint: disable=missing-function-docstring,missing-class-docstring,too-many-public-methods
"""Tests for the public batch evaluation API."""

import unittest
import warnings

import numpy as np

from tsadmetrics.batch import BatchEvaluator
from tsadmetrics.batch.kernels.generic import GenericKernel
from tsadmetrics.batch.kernels.registry import available_kernels
from tsadmetrics.batch.validation import validate_configs
from tsadmetrics.metrics.Registry import Registry

_CONTINUOUS_KERNELS = {
    "pak",
    "pw_auc_roc",
    "pw_auc_pr",
    "pa_auc_roc",
    "pa_auc_pr",
    "vus_roc",
    "vus_pr",
    "pate",
}
_NONZERO_EMPTY_KERNELS = {"pak", "td"}


def _example_series(length=80):
    truth = np.zeros(length, dtype=int)
    truth[10:20] = 1
    truth[40:46] = 1
    rng = np.random.default_rng(7)
    predictions = rng.integers(0, 2, size=(6, length))
    return truth, predictions


class TestBatchApi(unittest.TestCase):
    def setUp(self):
        self.y_true, self.y_preds = _example_series()
        self.configs = [{"k": 1}, {"k": 5}, {"k": 10}]

    def test_get_metric_class(self):
        self.assertEqual(Registry.get_metric_class("pwf").name, "pwf")
        with self.assertRaises(ValueError):
            Registry.get_metric_class("not_a_metric")

    def test_batch_result_metadata(self):
        result = BatchEvaluator("wdd", self.y_true, self.y_preds, self.configs).compute()
        self.assertEqual(result.metric_name, "wdd")
        self.assertEqual(result.values.shape, (len(self.y_preds), len(self.configs)))
        self.assertEqual(result.configs[0]["k"], 1)
        self.assertEqual(result.configs[-1]["k"], 10)

    def test_explicit_configs_are_not_a_grid(self):
        configs = [{"k": 1}, {"k": 10}]
        result = BatchEvaluator("wdd", self.y_true, self.y_preds, configs).compute()
        self.assertEqual(result.values.shape, (len(self.y_preds), 2))

        for column, config in enumerate(configs):
            metric = Registry.get_metric("wdd", **config)
            expected = np.asarray(
                [metric.compute(self.y_true, prediction) for prediction in self.y_preds]
            )
            np.testing.assert_allclose(result.values[:, column], expected, atol=1e-12)

    def test_config_defaults_are_applied(self):
        result = BatchEvaluator("wdd", self.y_true, self.y_preds, [{}]).compute()
        self.assertEqual(result.configs[0]["k"], 5)

    def test_config_order_is_preserved(self):
        configs = [{"k": 10}, {"k": 1}, {"k": 5}]
        result = BatchEvaluator("wdd", self.y_true, self.y_preds, configs).compute()
        self.assertEqual([config["k"] for config in result.configs], [10, 1, 5])

    def test_tuple_configs_are_accepted(self):
        result = BatchEvaluator(
            "wdd",
            self.y_true,
            self.y_preds,
            ({"k": 1}, {"k": 5}),
        ).compute()
        self.assertEqual(result.values.shape, (len(self.y_preds), 2))

    def test_single_prediction_is_reshaped(self):
        result = BatchEvaluator(
            "wdd",
            self.y_true,
            self.y_preds[0],
            [{"k": 5}],
        ).compute()
        self.assertEqual(result.values.shape, (1, 1))
        self.assertAlmostEqual(
            result.values[0, 0],
            Registry.get_metric("wdd", k=5).compute(self.y_true, self.y_preds[0]),
            places=12,
        )

    def test_metric_compute_batch_matches_scalar(self):
        metric = Registry.get_metric("wdd", k=5)
        batch = metric.compute_batch(self.y_true, self.y_preds)
        scalar = np.asarray(
            [metric.compute(self.y_true, prediction) for prediction in self.y_preds]
        )
        np.testing.assert_allclose(batch, scalar, atol=1e-12)

    def test_metric_compute_batch_all_optimized_metrics(self):
        for metric_name in available_kernels():
            if metric_name in _CONTINUOUS_KERNELS:
                continue
            with self.subTest(metric=metric_name):
                metric = Registry.get_metric(metric_name)
                batch = metric.compute_batch(self.y_true, self.y_preds)
                scalar = np.asarray(
                    [metric.compute(self.y_true, prediction) for prediction in self.y_preds]
                )
                np.testing.assert_allclose(batch, scalar, rtol=0, atol=1e-12)

    def test_metric_compute_batch_configs_matches_scalar(self):
        values = Registry.get_metric_class("wdd").compute_batch_configs(
            self.y_true,
            self.y_preds,
            self.configs,
        )
        for column, config in enumerate(self.configs):
            metric = Registry.get_metric("wdd", **config)
            expected = np.asarray(
                [metric.compute(self.y_true, prediction) for prediction in self.y_preds]
            )
            np.testing.assert_allclose(values[:, column], expected, atol=1e-12)

    def test_empty_predictions_return_empty_matrix(self):
        predictions = np.empty((0, len(self.y_true)), dtype=int)
        result = BatchEvaluator("wdd", self.y_true, predictions, self.configs).compute()
        self.assertEqual(result.values.shape, (0, len(self.configs)))

    def test_no_predicted_anomalies_return_zero(self):
        predictions = np.zeros((4, len(self.y_true)), dtype=int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for metric_name in available_kernels():
                if (
                    metric_name in _NONZERO_EMPTY_KERNELS
                    or metric_name in _CONTINUOUS_KERNELS
                ):
                    continue
                result = BatchEvaluator(
                    metric_name,
                    self.y_true,
                    predictions,
                    [{}],
                ).compute()
                np.testing.assert_array_equal(result.values[:, 0], np.zeros(4))

    def test_generic_fallback_matches_scalar(self):
        metric_cls = Registry.get_metric_class("pwf")
        configs = validate_configs(metric_cls, [{"beta": 1.0}, {"beta": 2.0}])
        result = GenericKernel(metric_cls).compute(
            self.y_true,
            self.y_preds,
            configs,
        )
        for column, config in enumerate(configs):
            metric = Registry.get_metric("pwf", **config)
            expected = np.asarray(
                [metric.compute(self.y_true, prediction) for prediction in self.y_preds]
            )
            np.testing.assert_allclose(result[:, column], expected, atol=1e-12)

    def test_rejects_single_config_mapping(self):
        with self.assertRaises(TypeError):
            BatchEvaluator("wdd", self.y_true, self.y_preds, {"k": 5})

    def test_rejects_empty_configs(self):
        with self.assertRaises(ValueError):
            BatchEvaluator("wdd", self.y_true, self.y_preds, [])

    def test_rejects_non_mapping_config(self):
        with self.assertRaises(TypeError):
            BatchEvaluator("wdd", self.y_true, self.y_preds, [5])

    def test_rejects_unknown_metric(self):
        with self.assertRaises(ValueError):
            BatchEvaluator("not_a_metric", self.y_true, self.y_preds, [{}])

    def test_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            BatchEvaluator("wdd", self.y_true, self.y_preds[:, :-1], [{}])

    def test_rejects_non_binary_predictions(self):
        predictions = np.asarray(self.y_preds, dtype=float)
        predictions[0, 0] = 0.5
        with self.assertRaises(ValueError):
            BatchEvaluator("wdd", self.y_true, predictions, [{}])

    def test_rejects_non_binary_truth(self):
        truth = np.asarray(self.y_true, dtype=float)
        truth[0] = 2.0
        with self.assertRaises(ValueError):
            BatchEvaluator("wdd", truth, self.y_preds, [{}])

    def test_config_validation_is_preserved(self):
        with self.assertRaises(ValueError):
            BatchEvaluator("naff_f", self.y_true, self.y_preds, [{"alpha": 1.0}])
