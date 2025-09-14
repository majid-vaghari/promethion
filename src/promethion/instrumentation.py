"""Prometheus instrumentation helper.

Provides a single `instrument` decorator that records:
 - call counter (Counter _total)
 - current in-progress operations (Gauge _in_progress)
 - latency histogram (Histogram _seconds)
 - exception counter (Counter _exceptions_total)

Works for both sync and async functions.

Usage:
    metrics = Metrics(namespace="app_name")
    @metrics.instrument("db_access", labels={"operation": "read", "collection": "..."})
    async def repository_method(...): ...

    or as a context manager:
    with metrics.instrument("db_access", labels={"operation": "..."}):
        # access database
"""

import functools
import inspect
import logging
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, overload

from prometheus_client import (
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
)

logger = logging.getLogger(__name__)


def _sanitize_metric_name(name: str) -> str:
    """Basic sanitizer: replace spaces with underscore."""
    """Caller still responsible for good names."""
    return name.replace(" ", "_")


def _safe(action: Callable) -> None:
    try:
        action()
    except Exception as e:
        logger.debug("metrics operation failed", exc_info=e)


# small config object
@dataclass(frozen=True)
class InstrumentConfig:
    count_calls: bool = True
    track_inprogress: bool = True
    track_latency: bool = True
    track_exceptions: bool = True
    exception_types: type[BaseException] | tuple[type[BaseException], ...] = Exception


# presets for convenience
INSTRUMENT_FULL = InstrumentConfig()
INSTRUMENT_NO_EXCEPTIONS = InstrumentConfig(track_exceptions=False)
INSTRUMENT_MINIMAL = InstrumentConfig(
    count_calls=False,
    track_inprogress=False,
    track_latency=True,
    track_exceptions=True,
)


class InstrumentContext:
    """
    Module-level helper that:
      - lazily creates metrics on first use (via metrics._ensure_metric)
      - provides context manager protocol
      - exposes .as_decorator(metrics, key, labels, cfg) -> decorator
    """

    __slots__ = (
        "_calls",
        "_exc",
        "_hist",
        "_inprog",
        "_label_names_tuple",
        "cfg",
        "key",
        "labeled_calls",
        "labeled_exc",
        "labeled_hist",
        "labeled_inprog",
        "labels",
        "metrics",
        "start",
    )

    def __init__(
        self,
        metrics,
        key: str,
        labels: Mapping[str, str] | None,
        cfg: InstrumentConfig,
    ):
        self.metrics = metrics
        self.key = key
        self.labels = labels
        self.cfg = cfg
        self._label_names_tuple = (
            tuple(sorted(self.labels.keys())) if self.labels else None
        )
        # unlabeled metric handles (lazy)
        self._hist = None
        self._inprog = None
        self._exc = None
        self._calls = None
        # labeled instances (populated on enter)
        self.labeled_hist = None
        self.labeled_inprog = None
        self.labeled_exc = None
        self.labeled_calls = None
        self.start = None

    # ----- lazy getters that call metrics._ensure_metric only when needed -----
    def _get_hist(self):
        if self._hist is None:
            self._hist = self.metrics._ensure_metric(
                self.key,
                Histogram,
                "_seconds",
                label_names=self._label_names_tuple,
            )
        return self._hist

    def _get_inprog(self):
        if self._inprog is None:
            self._inprog = self.metrics._ensure_metric(
                self.key,
                Gauge,
                "_in_progress",
                label_names=self._label_names_tuple,
            )
        return self._inprog

    def _get_exc(self):
        if self._exc is None:
            self._exc = self.metrics._ensure_metric(
                self.key,
                Counter,
                "_exceptions_total",
                label_names=self._label_names_tuple,
            )
        return self._exc

    def _get_calls(self):
        if self._calls is None:
            self._calls = self.metrics._ensure_metric(
                self.key,
                Counter,
                "_total",
                label_names=self._label_names_tuple,
            )
        return self._calls

    def _ensure_labeled(self):
        """Create labeled metric instances for this invocation
        only if the cfg asks for them.
        """
        if self.cfg.track_latency:
            self.labeled_hist = self.metrics._get_labeled(self._get_hist(), self.labels)
        if self.cfg.track_inprogress:
            self.labeled_inprog = self.metrics._get_labeled(
                self._get_inprog(), self.labels
            )
        if self.cfg.track_exceptions:
            self.labeled_exc = self.metrics._get_labeled(self._get_exc(), self.labels)
        if self.cfg.count_calls:
            self.labeled_calls = self.metrics._get_labeled(
                self._get_calls(), self.labels
            )

    # ----- context manager protocol (sync) -----
    def __enter__(self):
        self._ensure_labeled()
        if self.labeled_calls is not None:
            _safe(self.labeled_calls.inc)
        if self.labeled_inprog is not None:
            _safe(self.labeled_inprog.inc)
        if self.cfg.track_latency:
            self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        if (
            exc is not None
            and self.labeled_exc
            and isinstance(exc, self.cfg.exception_types)
        ):
            _safe(self.labeled_exc.inc)
        if self.labeled_inprog is not None:
            _safe(self.labeled_inprog.dec)
        if self.labeled_hist and self.start is not None:
            try:
                duration = time.perf_counter() - self.start
                self.labeled_hist.observe(duration)
            except Exception as e:
                logger.debug("metrics operation failed", exc_info=e)
        return False


class Instrument:
    """
    Lightweight factory object that is both:
     - a context manager (sync) and
     - a decorator (callable).
    It creates a fresh InstrumentContext for each actual use so state is not shared
    between concurrent invocations.
    """

    __slots__ = ("_ctx", "cfg", "key", "labels", "metrics")

    def __init__(
        self,
        metrics,
        key: str,
        labels: Mapping[str, str] | None,
        cfg: InstrumentConfig,
    ):
        self.metrics = metrics
        self.key = key
        self.labels = labels
        self.cfg = cfg
        self._ctx = None  # used only for the lifetime of a single `with` block

    # ------- context manager (sync) -------
    def __enter__(self):
        # create per-use context and enter it
        self._ctx = InstrumentContext(self.metrics, self.key, self.labels, self.cfg)
        return self._ctx.__enter__()

    def __exit__(self, exc_type, exc, tb):
        try:
            if self._ctx:
                return self._ctx.__exit__(exc_type, exc, tb)
            else:
                logger.debug("__exit__ called on a None instrument context")
        finally:
            self._ctx = None

    # ------- callable so it can be used as a decorator -------
    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        is_coro = inspect.iscoroutinefunction(func)

        if is_coro:

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                # create a fresh context for this call
                with InstrumentContext(self.metrics, self.key, self.labels, self.cfg):
                    return await func(*args, **kwargs)

            return async_wrapper

        else:

            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                with InstrumentContext(self.metrics, self.key, self.labels, self.cfg):
                    return func(*args, **kwargs)

            return sync_wrapper


class Metrics:
    """Prometheus metrics factory and decorator.

    Args:
        namespace: optional namespace prefix for metric names (e.g. "myservice").
        registry: CollectorRegistry to register metrics into (default: global REGISTRY).
        buckets: default histogram buckets for latency histograms.
    """

    def __init__(
        self,
        namespace: str | None = None,
        registry: CollectorRegistry | None = None,
        buckets: Sequence[float] | None = None,
    ) -> None:
        self.namespace = namespace.strip("_") if namespace else None
        self.registry = registry or REGISTRY
        if buckets:
            self.buckets = tuple(buckets)
        self._lock = threading.RLock()
        # key -> metric instance (unlabeled Metric) stored for reuse
        self._metrics: dict[str, object] = {}
        # key -> tuple(sorted_label_names)
        self._label_names: dict[str, tuple[str, ...]] = {}

    # -------------- metric creation & validation --------------

    def _full_name(self, base: str, suffix: str) -> str:
        base = _sanitize_metric_name(base)
        name = f"{base}{suffix}"
        if self.namespace:
            name = f"{self.namespace}_{name}"
        return name

    def _ensure_metric[M: (Histogram, Counter, Gauge)](
        self,
        base_key: str,
        metric_type: type[M],
        suffix: str,
        doc: str | None = None,
        label_names: Iterable[str] | None = None,
        **kwargs,
    ) -> M:
        """Create or validate a metric object."""
        """Returns the (possibly unlabeled) metric factory object."""
        metric_key = f"{base_key}{suffix}"
        label_names_tuple = tuple(sorted(label_names)) if label_names else ()

        with self._lock:
            # If already created, validate labels
            if base_key in self._label_names:
                expected = self._label_names[base_key]
                if expected != label_names_tuple:
                    raise ValueError(
                        f"Label mismatch for metric '{base_key}': "
                        f"expected={expected} got={label_names_tuple}"
                    )
            # If this particular suffix already exists return it (after type check).
            if metric_key in self._metrics:
                metric = self._metrics[metric_key]
                if not isinstance(metric, metric_type):
                    raise ValueError(
                        f"Type mismatch for metric '{metric_key}': "
                        f"expected={metric_type} got={type(metric)}"
                    )
                return metric

            # Create metric with label names (if any)
            name = self._full_name(base_key, suffix)
            documentation = doc or name.replace("_", " ")
            # instantiate
            if metric_type is Histogram:
                kwargs.setdefault("buckets", self.buckets)
            metric = metric_type(
                name,
                documentation,
                labelnames=label_names_tuple,
                registry=self.registry,
                **kwargs,
            )

            self._metrics[metric_key] = metric
            self._label_names[base_key] = label_names_tuple
            return metric

    def _get_labeled[M: (Histogram, Counter, Gauge)](
        self,
        metric_obj: M,
        labels: Mapping[str, str] | None,
    ) -> M:
        """Return .labels(...) if labels provided else the raw metric object."""
        if labels:
            # metric_obj has .labels(...) method provided by client lib
            return metric_obj.labels(**labels)
        return metric_obj

    @overload
    def instrument[**P, R](
        self,
        key: Callable[P, R],
    ) -> Callable[P, R]: ...

    @overload
    def instrument(
        self,
        key: str,
        *,
        labels: Mapping[str, str] | None = None,
        cfg: InstrumentConfig = INSTRUMENT_FULL,
    ) -> Instrument: ...

    def instrument[**P, R](
        self,
        key: str | Callable[P, R],
        *,
        labels: Mapping[str, str] | None = None,
        cfg: InstrumentConfig = INSTRUMENT_FULL,
    ) -> Callable[P, R] | Instrument:
        try:
            if callable(key):
                func = key
                assert hasattr(func, "__name__")
                name = func.__name__
                assert isinstance(name, str)
                return Instrument(self, name, labels, cfg)(func)
            assert isinstance(key, str)
            return Instrument(self, key, labels, cfg)
        except AssertionError as e:
            raise ValueError(
                "Unexpected argument to instrument method. "
                "Use either as decorator or contextmanager."
            ) from e

    def inc_count(
        self,
        key: str,
        *,
        labels: Mapping[str, str] | None = None,
        amount: float = 1.0,
        doc: str | None = None,
    ) -> None:
        """Increment (or create) a counter `<key>_total` by amount."""
        label_names = tuple(sorted(labels.keys())) if labels else None
        c = self._ensure_metric(
            key, Counter, "_total", doc=doc, label_names=label_names
        )
        labeled = self._get_labeled(c, labels)
        with self._lock:
            _safe(lambda: labeled.inc(amount))
