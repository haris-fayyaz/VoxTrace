from voxtrace.serving.metrics import ServingMetrics


def test_metrics_page_reflects_requests() -> None:
    metrics = ServingMetrics("cnn", "3")
    metrics.observe_success(
        latency_seconds=0.2, prediction="spoof", mean_score=0.7, duration_seconds=12.0
    )
    metrics.observe_failure(status_code=400, latency_seconds=0.01)
    metrics.observe_failure(status_code=500, latency_seconds=0.01)

    body, content_type = metrics.render()
    page = body.decode()
    assert content_type.startswith("text/plain")
    assert 'voxtrace_requests_total{outcome="ok"} 1.0' in page
    assert 'voxtrace_requests_total{outcome="client_error"} 1.0' in page
    assert 'voxtrace_requests_total{outcome="server_error"} 1.0' in page
    assert 'voxtrace_predictions_total{prediction="spoof"} 1.0' in page
    assert 'voxtrace_model_info{model_family="cnn",model_version="3"} 1.0' in page
    assert "voxtrace_mean_spoof_score_bucket" in page


def test_each_instance_has_its_own_registry() -> None:
    first, second = ServingMetrics("cnn", "1"), ServingMetrics("cnn", "1")
    first.observe_failure(status_code=400, latency_seconds=0.0)
    assert 'outcome="client_error"} 1.0' in first.render()[0].decode()
    assert 'outcome="client_error"' not in second.render()[0].decode()
