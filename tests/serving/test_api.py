import pytest
from fastapi.testclient import TestClient

from tests.serving.conftest import VISITOR_A, VISITOR_B, wav_bytes

SAVE = {"save_history": "true"}


def predict(
    client: TestClient, visitor: str | None = None, save: bool = False, name: str = "voice.wav"
) -> dict:  # type: ignore[type-arg]
    headers = {"X-Visitor-Id": visitor} if visitor else {}
    data = SAVE if save else {"save_history": "false"}
    response = client.post(
        "/api/predict", files={"file": (name, wav_bytes(), "audio/wav")}, data=data, headers=headers
    )
    assert response.status_code == 200, response.text
    body: dict = response.json()  # type: ignore[type-arg]
    return body


def test_health_reports_database_and_model(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["database_ok"] is True
    assert body["run_id"] == "run-1"


def test_prediction_without_saving_keeps_nothing(client: TestClient) -> None:
    body = predict(client, VISITOR_A)
    assert body["prediction"] == "spoof"
    assert body["history_id"] is None
    listing = client.get("/api/history", headers={"X-Visitor-Id": VISITOR_A}).json()
    assert listing["items"] == []


def test_saved_recording_appears_in_history_and_can_be_played(client: TestClient) -> None:
    body = predict(client, VISITOR_A, save=True, name="my voice.wav")
    assert body["history_id"]

    listing = client.get("/api/history", headers={"X-Visitor-Id": VISITOR_A}).json()
    assert listing["total"] == 1
    assert listing["retention_days"] == 7
    (item,) = listing["items"]
    assert item["id"] == body["history_id"]
    assert item["filename"] == "my voice.wav"
    assert item["prediction"] == "spoof"
    assert item["windows"][0]["prediction"] == "spoof"
    assert item["audio_url"].startswith("/api/audio/")

    audio = client.get(item["audio_url"])
    assert audio.status_code == 200
    assert audio.headers["content-type"] == "audio/wav"
    assert audio.content == wav_bytes()


def test_history_is_private_to_each_visitor(client: TestClient) -> None:
    body = predict(client, VISITOR_A, save=True)
    other = client.get("/api/history", headers={"X-Visitor-Id": VISITOR_B}).json()
    assert other["items"] == []
    refused = client.delete(
        f"/api/history/{body['history_id']}", headers={"X-Visitor-Id": VISITOR_B}
    )
    assert refused.status_code == 404
    still_there = client.get("/api/history", headers={"X-Visitor-Id": VISITOR_A}).json()
    assert still_there["total"] == 1


def test_delete_removes_entry_and_audio(client: TestClient) -> None:
    predict(client, VISITOR_A, save=True)
    item = client.get("/api/history", headers={"X-Visitor-Id": VISITOR_A}).json()["items"][0]
    deleted = client.delete(f"/api/history/{item['id']}", headers={"X-Visitor-Id": VISITOR_A})
    assert deleted.status_code == 204
    assert client.get(item["audio_url"]).status_code == 404
    assert client.get("/api/history", headers={"X-Visitor-Id": VISITOR_A}).json()["total"] == 0
    again = client.delete(f"/api/history/{item['id']}", headers={"X-Visitor-Id": VISITOR_A})
    assert again.status_code == 404


def test_delete_all(client: TestClient) -> None:
    predict(client, VISITOR_A, save=True)
    predict(client, VISITOR_A, save=True)
    predict(client, VISITOR_B, save=True)
    response = client.delete("/api/history", headers={"X-Visitor-Id": VISITOR_A})
    assert response.json() == {"deleted": 2}
    assert client.get("/api/history", headers={"X-Visitor-Id": VISITOR_B}).json()["total"] == 1


def test_history_keeps_only_the_newest_entries_per_visitor(client: TestClient) -> None:
    ids = [predict(client, VISITOR_A, save=True)["history_id"] for _ in range(5)]
    listing = client.get("/api/history", headers={"X-Visitor-Id": VISITOR_A}).json()
    assert listing["total"] == 3  # the test settings allow three
    assert {item["id"] for item in listing["items"]} == set(ids[2:])


def test_history_paging(client: TestClient) -> None:
    for _ in range(3):
        predict(client, VISITOR_A, save=True)
    page = client.get("/api/history?limit=2&offset=2", headers={"X-Visitor-Id": VISITOR_A}).json()
    assert page["total"] == 3
    assert len(page["items"]) == 1
    assert (
        client.get("/api/history?limit=0", headers={"X-Visitor-Id": VISITOR_A}).status_code == 422
    )


@pytest.mark.parametrize("header", [None, "", "not-a-uuid", "../../etc/passwd"])
def test_history_needs_a_valid_visitor_id(client: TestClient, header: str | None) -> None:
    headers = {"X-Visitor-Id": header} if header is not None else {}
    assert client.get("/api/history", headers=headers).status_code == 400
    assert client.delete("/api/history", headers=headers).status_code == 400


def test_saving_needs_a_visitor_id(client: TestClient) -> None:
    response = client.post(
        "/api/predict", files={"file": ("v.wav", wav_bytes(), "audio/wav")}, data=SAVE
    )
    assert response.status_code == 400


def test_invalid_audio_is_rejected_and_counted(client: TestClient) -> None:
    response = client.post("/api/predict", files={"file": ("bad.wav", b"not audio", "audio/wav")})
    assert response.status_code == 400
    predict(client)
    stats = client.get("/api/stats").json()
    assert stats["requests_total"] == 2
    assert stats["error_rate"] == pytest.approx(0.5)
    assert stats["latency_ms_p50"] is not None


def test_metrics_endpoint_counts_requests(client: TestClient) -> None:
    predict(client)
    client.post("/api/predict", files={"file": ("bad.wav", b"x", "audio/wav")})
    page = client.get("/metrics")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/plain")
    assert 'voxtrace_requests_total{outcome="ok"} 1.0' in page.text
    assert 'voxtrace_requests_total{outcome="client_error"} 1.0' in page.text


def test_unknown_api_path_is_not_found(client: TestClient) -> None:
    assert client.get("/api/nope").status_code == 404


def test_audio_link_with_bad_token_is_not_found(client: TestClient) -> None:
    assert client.get("/api/audio/garbage").status_code == 404


def test_performance_is_unavailable_without_reports(client: TestClient) -> None:
    assert client.get("/api/performance").status_code == 503
