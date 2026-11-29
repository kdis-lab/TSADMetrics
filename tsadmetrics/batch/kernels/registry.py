"""Registry of optimized batch kernels."""

from typing import Dict, List, Type

from ...base.Metric import Metric
from .base import BatchKernel
from .dpm import LatencySparsityawareFScoreBatch
from .dpm_simple import (
    DelayThresholdedPointadjustedFScoreBatch,
    EarlyDetectionScoreBatch,
    MeanTimeToDetectBatch,
    NabScoreBatch,
)
from .generic import GenericKernel
from .ptdm import (
    PointadjustedAtKLFScoreBatch,
    TimeseriesAwareFScoreBatch,
    WeightedDetectionDifferenceBatch,
)
from .ptdm_counts import (
    AverageDetectionCountBatch,
    DetectionAccuracyInRangeBatch,
    PointadjustedAtKFScoreBatch,
    TotalDetectedInRangeBatch,
)
from .spm import (
    DiceCoefficientBatch,
    PointwiseFScoreBatch,
    PrecisionAtKBatch,
)
from .spm_auc import PointwiseAucPrBatch, PointwiseAucRocBatch
from .tmem import EnhancedTimeseriesAwareFScoreBatch
from .tmem_simple import (
    AbsoluteDetectionDistanceBatch,
    TemporalDistanceBatch,
)
from .tpdm import BalancedPointadjustedFScoreBatch, RangebasedFScoreBatch
from .tpdm_auc import (
    PointadjustedAucPrBatch,
    PointadjustedAucRocBatch,
)
from .tpdm_simple import (
    CompositeFScoreBatch,
    PointadjustedFScoreBatch,
    SegmentwiseFScoreBatch,
)
from .tstm import (
    AffiliationbasedFScoreBatch,
    NormalizedAffiliationbasedFScoreBatch,
    PateFScoreBatch,
    TimeTolerantFScoreBatch,
)
from .tstm_pate import PateBatch
from .tstm_vus import VusPrBatch, VusRocBatch

_KERNELS: Dict[str, Type[BatchKernel]] = {
    "wdd": WeightedDetectionDifferenceBatch,
    "taf": TimeseriesAwareFScoreBatch,
    "paklf": PointadjustedAtKLFScoreBatch,
    "rbf": RangebasedFScoreBatch,
    "bpaf": BalancedPointadjustedFScoreBatch,
    "pate_f1": PateFScoreBatch,
    "aff_f": AffiliationbasedFScoreBatch,
    "naff_f": NormalizedAffiliationbasedFScoreBatch,
    "ttf": TimeTolerantFScoreBatch,
    "lsaf": LatencySparsityawareFScoreBatch,
    "etaf": EnhancedTimeseriesAwareFScoreBatch,
    "pwf": PointwiseFScoreBatch,
    "dicec": DiceCoefficientBatch,
    "pak": PrecisionAtKBatch,
    "adc": AverageDetectionCountBatch,
    "dair": DetectionAccuracyInRangeBatch,
    "tdir": TotalDetectedInRangeBatch,
    "pakf": PointadjustedAtKFScoreBatch,
    "cf": CompositeFScoreBatch,
    "swf": SegmentwiseFScoreBatch,
    "paf": PointadjustedFScoreBatch,
    "mttd": MeanTimeToDetectBatch,
    "eds": EarlyDetectionScoreBatch,
    "dtpaf": DelayThresholdedPointadjustedFScoreBatch,
    "nab_score": NabScoreBatch,
    "add": AbsoluteDetectionDistanceBatch,
    "td": TemporalDistanceBatch,
    "pw_auc_roc": PointwiseAucRocBatch,
    "pw_auc_pr": PointwiseAucPrBatch,
    "pa_auc_roc": PointadjustedAucRocBatch,
    "pa_auc_pr": PointadjustedAucPrBatch,
    "vus_roc": VusRocBatch,
    "vus_pr": VusPrBatch,
    "pate": PateBatch,
}


def resolve_kernel(metric_name: str, metric_cls: Type[Metric]) -> BatchKernel:
    """Return the optimized kernel for a metric or the generic fallback.

    Parameters:
        metric_name (str):
            Registered metric name.
        metric_cls (Type[Metric]):
            Metric class used by the generic fallback.

    Returns:
        BatchKernel:
            Kernel instance for the metric.
    """

    kernel_cls = _KERNELS.get(metric_name)
    if kernel_cls is None:
        return GenericKernel(metric_cls)
    return kernel_cls()


def available_kernels() -> List[str]:
    """Return the metric names with an optimized batch kernel."""

    return sorted(_KERNELS)
