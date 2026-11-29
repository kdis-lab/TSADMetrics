Batch Evaluation
================

The batch API evaluates one metric over many predictions and many explicit
configurations without changing the scalar contract of
:meth:`tsadmetrics.base.Metric.Metric.compute`.

Concepts
--------

A metric instance still represents one point of the parameter space. The batch
API adds three operations on top of that model:

* :meth:`tsadmetrics.base.Metric.Metric.compute` evaluates one prediction with
  one configuration.
* :meth:`tsadmetrics.base.Metric.Metric.compute_batch` evaluates many
  predictions with the configuration stored in the instance.
* :meth:`tsadmetrics.base.Metric.Metric.compute_batch_configs` is the
  class-level convenience form for many predictions and many configurations.
* :class:`tsadmetrics.batch.BatchEvaluator` evaluates many predictions with an
  explicit list of configurations and exposes the validated configuration
  labels in the result.

The list of configurations is literal: each element is one complete parameter
mapping. The evaluator does not build a Cartesian product. This allows
arbitrary combinations, including irregular designs where not every parameter
value is combined with every other value.

Basic usage
-----------

.. code-block:: python

    import numpy as np

    from tsadmetrics.batch import BatchEvaluator
    from tsadmetrics.metrics.Registry import Registry

    y_true = np.array([0, 0, 1, 1, 1, 0, 0, 1, 0, 0])
    predictions = np.array([
        [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 1, 0, 0],
    ])

    metric = Registry.get_metric("wdd", k=5)
    scores = metric.compute_batch(y_true, predictions)

    configurations = [
        {"k": 1},
        {"k": 5},
        {"k": 20},
        {"k": 50},
    ]
    result = BatchEvaluator("wdd", y_true, predictions, configurations).compute()

    result.values    # shape (2, 4)
    result.configs   # validated configurations in column order
    result.metric_name

Every configuration is validated with the metric parameter schema, so defaults
are filled and type errors are reported exactly as in the scalar API. Custom
metric classes must be registered with ``Registry.register`` before they can be
used through the named batch API.

Shapes
------

``y_true`` has shape ``(n_timesteps,)``. ``predictions`` has shape
``(n_predictions, n_timesteps)`` or ``(n_timesteps,)`` for a single prediction.
All predictions in a batch share the same ground truth. To evaluate different
datasets, create one evaluator per dataset.

``BatchResult.values`` has shape ``(n_predictions, n_configs)``. Column ``j``
corresponds to ``BatchResult.configs[j]``.

Optimized metrics
-----------------

All registered metrics have a vectorized kernel, including the binary metrics,
``pak`` (Precision at K), the point-wise and point-adjusted AUC metrics,
``vus_roc``, ``vus_pr`` and continuous ``pate``. The generic scalar fallback
remains available for custom metrics and for future metrics without a dedicated
kernel.

The optimized kernels preserve the scalar definitions. They precompute
configuration-independent features once and then evaluate the explicit
configurations with NumPy. When an unsupported configuration or an undefined
edge case is detected, the kernel falls back to the scalar implementation so
the observable result is preserved.

Performance and memory
----------------------

The batch API is single-process. Process orchestration, worker counts, memory
mapping and distributed execution belong to the caller. In the measured TFM
workload, 128 to 512 predictions per call gave the best throughput; larger
batches did not improve it and increased latency. A default of 256 predictions
per worker is a robust compromise.

For the best speedup, pass many predictions in one call and chunk predictions
rather than configurations. Kernels precompute truth-dependent features once
per call, so splitting configurations repeats that work. The result matrix has
shape ``(n_predictions, n_configs)`` and therefore uses approximately
``8 * n_predictions * n_configs`` bytes, in addition to the input prediction
matrix and any intermediate kernel arrays. Chunk predictions to keep peak
memory bounded when the number of configurations is large.

The following example chunks predictions while keeping all configurations in
one call:

.. code-block:: python

    from tsadmetrics.batch import BatchEvaluator

    chunk_size = 1024
    chunks = []
    for start in range(0, len(predictions), chunk_size):
        chunk = predictions[start:start + chunk_size]
        result = BatchEvaluator("taf", y_true, chunk, configurations).compute()
        chunks.append(result.values)

    values = np.concatenate(chunks, axis=0)

Do not average metric values across chunks. Concatenate the per-prediction
values first and compute any aggregate statistic afterwards.

Extending the batch layer
-------------------------

A new optimized kernel is a class with one ``compute`` method in the
corresponding family module under ``tsadmetrics/batch/kernels``. It receives
validated inputs and returns a ``(n_predictions, n_configs)`` matrix. Register
the class in ``tsadmetrics/batch/kernels/registry.py`` and add an equivalence
test against the scalar implementation.

Kernels should reuse the scalar reference helpers when possible, keep all
intermediate state local to ``compute``, and fall back to scalar evaluation for
configurations or inputs that cannot be vectorized safely.
