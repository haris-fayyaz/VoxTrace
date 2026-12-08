"""Prometheus metrics, exposed at ``/metrics`` for Grafana and other scrapers."""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    ProcessCollector,
    generate_latest,
)

from voxtrace.monitoring.drift import DriftResult

NAN = float("nan")
CLIENT_ERROR_FROM = 400
SERVER_ERROR_FROM = 500
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)
SCORE_BUCKETS = tuple(-2.0 + 0.25 * step for step in range(17))  # -2.0 to 2.0
DURATION_BUCKETS = (2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0)


class ServingMetrics:
    """Counters and histograms of the prediction endpoint, in their own registry."""

    def __init__(self, model_family: str, model_version: str) -> None:
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)
        self._requests = Counter(
            "voxtrace_requests_total",
            "Prediction requests by outcome.",
            ["outcome"],
            registry=self.registry,
        )
        self._latency = Histogram(
            "voxtrace_request_latency_seconds",
            "Time to decode and analyse an upload.",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self._predictions = Counter(
            "voxtrace_predictions_total",
            "Verdicts returned.",
            ["prediction"],
            registry=self.registry,
        )
        self._score = Histogram(
            "voxtrace_mean_spoof_score",
            "Mean spoof score of a recording. A shift here is a sign of drift.",
            buckets=SCORE_BUCKETS,
            registry=self.registry,
        )
        self._duration = Histogram(
            "voxtrace_audio_duration_seconds",
            "Duration of analysed recordings.",
            buckets=DURATION_BUCKETS,
            registry=self.registry,
        )
        Gauge(
            "voxtrace_model_info",
            "The model that is served.",
            ["model_family", "model_version"],
            registry=self.registry,
        ).labels(model_family, model_version).set(1)

        self._drift_psi = Gauge(
            "voxtrace_drift_max_psi",
            "Highest PSI of any input feature in the drift window. NaN until enough requests.",
            registry=self.registry,
        )
        self._drift_ks = Gauge(
            "voxtrace_drift_score_ks_p_value",
            "KS test p-value of the live spoof scores against the dev scores. NaN until enough.",
            registry=self.registry,
        )
        self._drift_flag = Gauge(
            "voxtrace_drift_detected",
            "1 when drift is detected, 0 when stable. NaN until enough requests.",
            registry=self.registry,
        )
        self._drift_samples = Gauge(
            "voxtrace_drift_window_samples",
            "Requests inside the drift window.",
            registry=self.registry,
        )
        for gauge in (self._drift_psi, self._drift_ks, self._drift_flag):
            gauge.set(NAN)

    def observe_drift(self, result: DriftResult | None) -> None:
        """Publish the latest drift check. ``None`` or too little data gives NaN, not zero."""
        if result is None:
            return
        self._drift_samples.set(result.samples)
        enough = result.status != "insufficient_data"
        self._drift_psi.set(result.max_psi if result.max_psi is not None else NAN)
        self._drift_ks.set(result.ks_p_value if result.ks_p_value is not None else NAN)
        self._drift_flag.set((1.0 if result.status == "drift_detected" else 0.0) if enough else NAN)

    def observe_success(
        self, *, latency_seconds: float, prediction: str, mean_score: float, duration_seconds: float
    ) -> None:
        """Count a request that returned a prediction."""
        self._requests.labels("ok").inc()
        self._latency.observe(latency_seconds)
        self._predictions.labels(prediction).inc()
        self._score.observe(mean_score)
        self._duration.observe(duration_seconds)

    def observe_failure(self, *, status_code: int, latency_seconds: float) -> None:
        """Count a request that was rejected or failed."""
        outcome = "server_error" if status_code >= SERVER_ERROR_FROM else "client_error"
        self._requests.labels(outcome).inc()
        self._latency.observe(latency_seconds)

    def render(self) -> tuple[bytes, str]:
        """Return the metrics page and its content type."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
