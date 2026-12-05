from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_home_returns_api_metadata() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["name"] == "MindLatticeAI"


def test_health_check() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_run_executes_cognitive_loop() -> None:
    response = client.post("/api/run", json={"prompt": "Calculate 21 * 2"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["text"]
    assert payload["strategy_id"]
    assert payload["metrics"]
