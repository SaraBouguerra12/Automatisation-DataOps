from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend_api.monitoring import (
    MonitoringMiddleware,
    router as monitoring_router,
)


def create_monitoring_app():
    app = FastAPI()
    app.add_middleware(MonitoringMiddleware)
    app.include_router(monitoring_router)

    @app.get("/monitoring-test-ok")
    def successful_request():
        return {"status": "ok"}

    @app.get("/monitoring-test-error")
    def failed_request():
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="Test error")

    return app


def test_metrics_endpoint_exposes_prometheus_metrics():
    client = TestClient(create_monitoring_app())

    client.get("/monitoring-test-ok")
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]

    body = response.text

    assert "moderation_http_requests_total" in body
    assert "moderation_http_request_duration_seconds_bucket" in body
    assert "moderation_process_cpu_seconds" in body
    assert "moderation_process_resident_memory_bytes" in body

    assert 'route="/monitoring-test-ok"' in body
    assert 'route="/metrics"' not in body


def test_monitoring_counts_http_errors():
    client = TestClient(create_monitoring_app())

    response = client.get("/monitoring-test-error")
    assert response.status_code == 400

    metrics_response = client.get("/metrics")
    assert metrics_response.status_code == 200

    body = metrics_response.text

    assert "moderation_http_errors_total" in body
    assert 'route="/monitoring-test-error"' in body
    assert 'status="400"' in body
