# TSADmetrics - Time Series Anomaly Detection Metrics

[![PyPI version](https://badge.fury.io/py/tsadmetrics.svg)](https://pypi.org/project/tsadmetrics/)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://github.com/kdis-lab/TSADMetrics/blob/main/pyproject.toml)
[![Documentation](https://readthedocs.org/projects/tsadmetrics/badge/?version=latest)](https://tsadmetrics.readthedocs.io/en/latest/)
[![License: GPLv3](https://img.shields.io/badge/license-GPLv3-blue)](https://github.com/kdis-lab/TSADMetrics/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.neucom.2026.134154-blue)](https://doi.org/10.1016/j.neucom.2026.134154)

**TSADmetrics** is a Python library for evaluating anomaly detection algorithms in time series data.  
It provides a comprehensive set of metrics specifically designed to handle the temporal nature of anomalies. These metrics are organized into a taxonomy according to the temporal characteristics they evaluate, including point-wise performance, event coverage, temporal alignment, detection delay, and tolerance to temporal shifts. A detailed description is available in the [Metric taxonomy](https://tsadmetrics.readthedocs.io/en/latest/taxonomy.html) section of the online documentation.

This is the official source repository for the [TSADmetrics Python package](https://pypi.org/project/tsadmetrics/) described in our [*Neurocomputing* paper](https://doi.org/10.1016/j.neucom.2026.134154).

---

## Key features

- **Metric Taxonomy**: Metrics are categorized into types based on how they handle temporal context:

  - **Single-Point-based Metrics (SPM)**: Evaluate predictions at each point independently, ignoring temporal continuity.
  - **Temporal Evaluation Metrics (TEM)**: Consider temporal context, analyzing when and how anomalies occur.
    - **Tolerant Partial Detection Metrics (TPDM)**: Partial detection within a real anomaly event counts as correct.
    - **Precise Temporal Detection Metrics (PTDM)**: Requires detection to cover a significant fraction of the real anomaly.
    - **Temporal Matching Evaluation Metrics (TMEM)**: Measures alignment of real vs predicted anomaly events.
    - **Delay-Penalized Metrics (DPM)**: Penalizes late detections.
    - **Temporal Shift-Tolerant Metrics (TSTM)**: Allows temporal tolerance for early or late detections.

- **Direct Metric Usage**: Instantiate any metric class and call `compute()` for individual evaluation.

- **Multi-Dataset Evaluation**: Use `Runner` to evaluate multiple datasets and metrics at once, with support for both direct data and CSV/JSON input.

- **Vectorized Batch Evaluation**: Use `BatchEvaluator` to evaluate many predictions and explicit configurations for one metric without changing `compute()`.

- **Flexible Configuration**: Load metrics from YAML configuration files or global evaluation config files.


---

## Getting the library

The project can be download in this repository. Detailed information about getting and running the library can be consulted in user’s manual where all dependencies and libraries necessaries are commented.

---

## Installation

TSADmetrics is available on PyPI. If you manage your project with `uv`, add it as a dependency:

```bash
uv add tsadmetrics
```

Alternatively, install it with `pip` in your Python environment:

```bash
python -m pip install tsadmetrics
```

## Tutorials and documentation

The complete documentation for TSADmetrics is available at:  
📚 [https://tsadmetrics.readthedocs.io/](https://tsadmetrics.readthedocs.io/)

User's manual can be found in the main directory documentation of this repository and includes:
- Getting and installing the library.
- A description of library architecture.
- Run metrics in the library.
- Add new metrics in the library.
- API reference.

## Metric included

TSADmetrics includes 34 metrics, organized according to the proposed taxonomy for time series anomaly detection metrics.

| Category | Subcategory | Metric                              |
| -------- | ----------- | ----------------------------------- |
| SPM      | —           | PointwiseFScore                     |
| SPM      | —           | DiceCoefficient                     |
| SPM      | —           | PointwiseAucRoc                     |
| SPM      | —           | PointwiseAucPr                      |
| SPM      | —           | PrecisionAtK                        |
| TEM      | TPDM        | PointadjustedFScore                 |
| TEM      | TPDM        | BalancedPointadjustedFScore         |
| TEM      | TPDM        | SegmentwiseFScore                   |
| TEM      | TPDM        | CompositeFScore                     |
| TEM      | TPDM        | PointadjustedAucPr                  |
| TEM      | TPDM        | PointadjustedAucRoc                 |
| TEM      | TPDM        | RangebasedFScore                    |
| TEM      | DPM         | DelayThresholdedPointadjustedFScore |
| TEM      | DPM         | EarlyDetectionScore                 |
| TEM      | DPM         | LatencySparsityawareFScore          |
| TEM      | DPM         | MeanTimeToDetect                    |
| TEM      | DPM         | NabScore                            |
| TEM      | PTDM        | AverageDetectionCount               |
| TEM      | PTDM        | TotalDetectedInRange                |
| TEM      | PTDM        | DetectionAccuracyInRange            |
| TEM      | PTDM        | WeightedDetectionDifference         |
| TEM      | PTDM        | PointadjustedAtKFScore              |
| TEM      | PTDM        | PointadjustedAtKLFScore             |
| TEM      | PTDM        | TimeseriesAwareFScore               |
| TEM      | TMEM        | AbsoluteDetectionDistance           |
| TEM      | TMEM        | EnhancedTimeseriesAwareFScore       |
| TEM      | TMEM        | TemporalDistance                    |
| TEM      | TSTM        | AffiliationbasedFScore              |
| TEM      | TSTM        | NormalizedAffiliationbasedFScore    |
| TEM      | TSTM        | PateFScore                          |
| TEM      | TSTM        | Pate                                |
| TEM      | TSTM        | TimeTolerantFScore                  |
| TEM      | TSTM        | VusRoc                              |
| TEM      | TSTM        | VusPr                               |


## Acknowledgements

This library was supported in part by the PID2023-148396NB-I00 project of Spanish Ministry of Science and Innovation and the European Regional Development Fund, by the ProyExcel-0069 project of the Andalusian University, Research and Innovation Department.

## Citation
If TSADmetrics has been useful to you, and you would like to cite it in a scientific publication, please refer to the [paper](https://doi.org/10.1016/j.neucom.2026.134154) published in *Neurocomputing*:

```bibtex
@article{velasco2026tsadmetrics,
  author = {Velasco, Pedro R. and Zafra, Amelia},
  title = {TSADmetrics: A library for evaluating time series anomaly detection methods},
  journal = {Neurocomputing},
  volume = {698},
  pages = {134154},
  year = {2026},
  doi = {10.1016/j.neucom.2026.134154},
  url = {https://doi.org/10.1016/j.neucom.2026.134154}
}
```

## References
This library is based on the concepts and implementations from:  
Sørbø, S., & Ruocco, M. (2023). *Navigating the metric maze: a taxonomy of evaluation metrics for anomaly detection in time series*. https://doi.org/10.1007/s10618-023-00988-8

## Licence

The tools is free and open source, under the GNU General Public GPLv3 license.

## Reporting bugs

Feel free to open an issue at Github if anything is not working as expected. Merge request are also encouraged, it will be carefully reviewed and merged if everything is all right.
