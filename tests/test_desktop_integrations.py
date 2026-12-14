"""Десктоп ≡ веб: паритет API источников, дрейфа и переобучения (NF-10).

Регрессия: общий шаблон web/templates/index.html рендерит карточки
«Источники данных», «Дрейф», «Переобучение», но десктоп-бэкенд раньше не
имел соответствующих маршрутов — кнопки в настольном приложении получали
404. Эти тесты фиксируют паритет url_map и работоспособность портированных
эндпоинтов: Prometheus (F-ING-06), OTLP (F-ING-02), дрейф (F-THR-03/04),
переобучение с SSE (F-RET-06/07).
"""
from __future__ import annotations

import time

import pytest

import desktop_app
from config import Config
from export_onnx import export_onnx
from src.detect import load_model_bundle
from src.generator import generate_telemetry
from src.ingestion import IngestError
from src.train import train


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("desktop_int")
    df = generate_telemetry(days=1, start="2026-03-01", seed=11)
    cfg = Config()
    cfg.window = 10
    cfg.epochs = 2
    cfg.model_dir = tmp
    cfg.report_dir = tmp / "reports"
    cfg.data_dir = tmp / "data"
    cfg.ensure_dirs()
    train(cfg, df, model_path=tmp / "model.pt", verbose=False)
    bundle = load_model_bundle(tmp / "model.pt")
    export_onnx(bundle, tmp / "model.onnx", tmp / "model_onnx.json")
    desktop_app.MODEL = desktop_app.load_onnx_model(
        tmp / "model.onnx", tmp / "model_onnx.json"
    )
    desktop_app.STATE.clear()
    df.to_csv(tmp / "telemetry.csv", index=False)
    desktop_app.load_data(tmp / "telemetry.csv")
    with desktop_app.app.test_client() as test_client:
        yield test_client, tmp


# ---------- паритет маршрутов ------------------------------------------------


def test_desktop_api_covers_web_api() -> None:
    """Каждый маршрут веб-версии обязан существовать в десктопе (NF-10)."""
    from web import app as web_app

    web_rules = {r.rule for r in web_app.app.url_map.iter_rules()}
    desktop_rules = {r.rule for r in desktop_app.app.url_map.iter_rules()}
    missing = web_rules - desktop_rules
    assert not missing, f"в десктопе нет маршрутов веб-версии: {sorted(missing)}"


# ---------- источники: Prometheus --------------------------------------------


def test_sources_payload(client) -> None:
    app_client, _ = client
    response = app_client.get("/api/sources")
    assert response.status_code == 200
    data = response.get_json()
    assert data["prometheus"]["url"]
    assert data["otlp"]["endpoint"]
    assert data["resample"]["freq"]


def test_sources_test_otlp(client) -> None:
    app_client, _ = client
    response = app_client.post("/api/sources/test", json={"source": "otlp"})
    assert response.status_code == 200
    assert response.get_json()["ok"] is True


def test_sources_test_prometheus_ok_and_fail(client, monkeypatch) -> None:
    app_client, _ = client

    class FakeOk:
        def __init__(self, url, timeout=None):
            self.url = url

        def test_connection(self):
            return {"ok": True, "url": self.url, "version": "2.55.0"}

    class FakeFail(FakeOk):
        def test_connection(self):
            return {"ok": False, "url": self.url, "error": "connection refused"}

    monkeypatch.setattr(desktop_app, "PrometheusClient", FakeOk)
    response = app_client.post(
        "/api/sources/test", json={"source": "prometheus", "url": "http://x:9090"}
    )
    assert response.status_code == 200
    assert response.get_json()["source"] == "prometheus"

    monkeypatch.setattr(desktop_app, "PrometheusClient", FakeFail)
    response = app_client.post("/api/sources/test", json={"source": "prometheus"})
    assert response.status_code == 502

    response = app_client.post("/api/sources/test", json={"source": "kafka"})
    assert response.status_code == 400


def test_sources_ingest_loads_dashboard(client, monkeypatch, tmp_path) -> None:
    app_client, _ = client
    monkeypatch.setattr(desktop_app, "DATA_DIR", tmp_path)
    frame = generate_telemetry(days=1, start="2026-03-02", seed=5)

    def fake_fetch(cfg, **kwargs):
        return frame, {"rows": int(len(frame)), "queries": 8}

    monkeypatch.setattr(desktop_app, "fetch_prometheus", fake_fetch)
    response = app_client.post(
        "/api/sources/ingest",
        json={"source": "prometheus", "url": "http://localhost:9090", "start": "-1h"},
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["ok"] is True
    assert data["output"]["loaded"] is True
    assert (tmp_path / "data" / "telemetry_ingested.csv").exists()
    # дашборд действительно переключился на принятый ряд
    assert desktop_app.STATE["source"] == "telemetry_ingested.csv"

    response = app_client.post("/api/sources/ingest", json={"source": "otlp"})
    assert response.status_code == 400

    def broken_fetch(cfg, **kwargs):
        raise IngestError("Prometheus недоступен")

    monkeypatch.setattr(desktop_app, "fetch_prometheus", broken_fetch)
    response = app_client.post("/api/sources/ingest", json={"source": "prometheus"})
    assert response.status_code == 502


# ---------- источники: OTLP ----------------------------------------------------


def _otlp_payload(points: int = 40) -> dict:
    base_ns = 1767225600000000000  # 2026-01-01T00:00:00Z
    return {
        "resourceMetrics": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "orders"}}
                    ]
                },
                "scopeMetrics": [
                    {
                        "metrics": [
                            {
                                "name": "system.cpu.utilization",
                                "gauge": {
                                    "dataPoints": [
                                        {
                                            "timeUnixNano": str(base_ns + i * 60_000_000_000),
                                            "asDouble": 0.3 + 0.01 * (i % 5),
                                        }
                                        for i in range(points)
                                    ]
                                },
                            }
                        ]
                    }
                ],
            }
        ]
    }


def _otlp_protobuf(points: int = 5) -> bytes:
    """Собирает настоящий OTLP ExportMetricsServiceRequest в protobuf."""
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
        ExportMetricsServiceRequest,
    )

    message = ExportMetricsServiceRequest()
    resource = message.resource_metrics.add().resource
    resource.attributes.add(key="service.name").value.string_value = "orders"
    scope = message.resource_metrics[0].scope_metrics.add()
    metric = scope.metrics.add(name="system.cpu.utilization")
    gauge = metric.gauge
    base_ns = 1767225600000000000
    for index in range(points):
        point = gauge.data_points.add()
        point.time_unix_nano = base_ns + index * 60_000_000_000
        point.as_double = 0.3 + 0.01 * (index % 5)
    return message.SerializeToString()


def test_otlp_receiver_and_apply(client, monkeypatch, tmp_path) -> None:
    app_client, _ = client
    monkeypatch.setattr(desktop_app, "DATA_DIR", tmp_path)
    desktop_app.OTLP_COLLECTOR.clear()

    response = app_client.post("/v1/metrics", json=_otlp_payload())
    assert response.status_code == 200
    assert response.get_json()["received"] == 40

    response = app_client.get("/v1/metrics")
    assert response.status_code == 200
    info = response.get_json()
    assert info["protocol"] == "OTLP/HTTP"
    assert "application/x-protobuf" in info["formats"]

    # стандартный экспортёр OpenTelemetry шлёт protobuf — он обязан работать
    response = app_client.post(
        "/v1/metrics",
        data=_otlp_protobuf(points=5),
        content_type="application/x-protobuf",
    )
    assert response.status_code == 200
    assert response.get_json()["received"] == 5

    response = app_client.post(
        "/v1/metrics",
        data=b"\xff\xff\xff\xff",
        content_type="application/x-protobuf",
    )
    assert response.status_code == 400

    response = app_client.post("/v1/metrics", json={"bad": "payload"})
    assert response.status_code == 400

    response = app_client.post(
        "/api/sources/otlp/apply", json={"allow_missing": True, "clear": True}
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["ok"] is True
    assert data["rows"] >= 30
    assert data["output"]["loaded"] is True
    assert desktop_app.STATE["source"] == "telemetry_otlp.csv"

    # после clear буфер пуст — повторный apply честно сообщает об этом
    response = app_client.post("/api/sources/otlp/apply", json={"allow_missing": True})
    assert response.status_code == 400


# ---------- дрейф ---------------------------------------------------------------


def test_drift_report(client) -> None:
    app_client, _ = client
    # возвращаем исходный ряд после ingest-тестов
    response = app_client.get("/api/drift")
    assert response.status_code == 200
    data = response.get_json()
    assert "drift_detected" in data
    assert "severity" in data


def test_drift_service_filter(client) -> None:
    app_client, _ = client
    service = str(desktop_app.STATE["df"]["service"].iloc[0])
    response = app_client.get(f"/api/drift?service={service}")
    assert response.status_code == 200
    assert response.get_json()["service"] == service
    response = app_client.get("/api/drift?service=no-such-service")
    assert response.status_code == 400


# ---------- переобучение ----------------------------------------------------------


def test_retrain_light_mode_returns_409_with_hint(client, monkeypatch) -> None:
    app_client, _ = client
    monkeypatch.setattr(desktop_app, "APP_MODE", "light")
    response = app_client.post("/api/retrain", json={"days": 7})
    assert response.status_code == 409
    assert "Полный" in response.get_json()["error"]


def test_retrain_full_mode_task_lifecycle(client, monkeypatch) -> None:
    app_client, _ = client
    monkeypatch.setattr(desktop_app, "APP_MODE", "full")
    monkeypatch.setattr(desktop_app, "full_mode_available", lambda: True)

    import src.retrain as retrain_mod

    def fake_run(cfg, df, settings=None, progress=None):
        if progress:
            progress("train", 0.5, "эпоха 1/1", {"loss_history": [{"epoch": 1}]})
        return {"replaced": False, "message": "улучшения нет — модель не заменена"}

    monkeypatch.setattr(retrain_mod, "run_retrain", fake_run)

    response = app_client.post("/api/retrain", json={"days": 7})
    assert response.status_code == 202
    task_id = response.get_json()["task_id"]

    deadline = time.monotonic() + 10
    status = None
    while time.monotonic() < deadline:
        snapshot = app_client.get(f"/api/retrain/{task_id}").get_json()
        status = snapshot["status"]
        if status in ("done", "error"):
            break
        time.sleep(0.1)
    assert status == "done"
    assert snapshot["result"]["replaced"] is False
    assert snapshot["loss_history"]

    # SSE-поток завершённой задачи отдаёт снимок и событие end
    stream = app_client.get(f"/api/retrain/{task_id}/stream")
    assert stream.status_code == 200
    assert stream.mimetype == "text/event-stream"
    body = stream.get_data(as_text=True)
    assert "event: end" in body

    assert app_client.get("/api/retrain/unknown").status_code == 404
    assert app_client.get("/api/retrain/unknown/stream").status_code == 404


def test_retrain_validation(client, monkeypatch) -> None:
    app_client, _ = client
    monkeypatch.setattr(desktop_app, "APP_MODE", "full")
    monkeypatch.setattr(desktop_app, "full_mode_available", lambda: True)
    assert app_client.post("/api/retrain", json={"days": 0}).status_code == 400
    assert app_client.post("/api/retrain", json={"holdout_frac": 0.9}).status_code == 400
    assert (
        app_client.post("/api/retrain", json={"min_f1_improvement": -1}).status_code
        == 400
    )


def test_retrain_history(client) -> None:
    app_client, _ = client
    response = app_client.get("/api/retrain/history")
    assert response.status_code == 200
    data = response.get_json()
    assert {"current", "history", "total"} <= set(data)


def test_retrain_auto_toggle(client) -> None:
    app_client, _ = client
    response = app_client.get("/api/retrain/auto")
    assert response.status_code == 200
    assert "cooldown_min" in response.get_json()

    response = app_client.post("/api/retrain/auto", json={"enabled": True, "days": 14})
    assert response.status_code == 200
    assert response.get_json() == {"enabled": True, "days": 14}

    assert app_client.post("/api/retrain/auto", json={"days": 0}).status_code == 400
    assert (
        app_client.post("/api/retrain/auto", json={"days": "abc"}).status_code == 400
    )
    app_client.post("/api/retrain/auto", json={"enabled": False, "days": 7})
