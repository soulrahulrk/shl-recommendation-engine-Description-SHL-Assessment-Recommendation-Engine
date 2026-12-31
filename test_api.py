import pytest
from fastapi.testclient import TestClient

from api import app
from shl_service import recommend


@pytest.fixture()
def client(monkeypatch):
    for key in ("SHL_SEMANTIC", "SHL_RERANK"):
        monkeypatch.delenv(key, raising=False)
    with TestClient(app) as client:
        yield client


def test_startup_and_pagination(client):
    assert client.get("/").status_code == 200
    info = client.get("/health").json()
    assert info["total_assessments"] == 377 and info["mode"] == "hybrid"
    assert len(client.get("/assessments?offset=375&limit=4").json()["assessments"]) == 2
    assert client.get("/assessments?limit=-2").status_code == 422


def test_recommendations(client):
    rows = client.post(
        "/recommend", json={"query": "Data analyst with Python, SQL and Excel", "limit": 3}
    ).json()["recommended_assessments"]
    assert len(rows) == len({r["url"] for r in rows}) == 3
    assert all(any(skill in r["name"] for r in rows) for skill in ("Python", "SQL", "Excel"))
    assert all(r["url"].startswith("https://www.shl.com/") for r in rows)
    assert recommend("Java")[0]["name"].split()[0] == "Java"
    assert recommend("zzzzzzzzzz") == []


def test_constraints():
    hits = recommend("Java under 30 min", test_type="knowledge & skills", remote_only=True)
    assert hits and all(
        0 < r["duration"] < 30
        and r["remote_support"] == "Yes"
        and "Knowledge & Skills" in r["test_type"]
        for r in hits
    )
    assert not recommend("Java", max_duration=1)
    assert all(r["adaptive_support"] == "Yes" for r in recommend("numerical", adaptive_only=True))


@pytest.mark.parametrize(
    "body",
    [
        {"query": " "},
        {"query": "x" * 5001},
        {"query": "123"},
        {"query": "Java", "test_type": "fake"},
        {"query": "SQL", "limit": 11},
        {"query": "java", "remote_only": 1},
    ],
)
def test_invalid(client, body):
    assert client.post("/recommend", json=body).status_code == 422


@pytest.mark.parametrize(
    "time_budget, cap",
    [
        ("under an hour", 59),
        ("one hour", 60),
        ("half an hour", 30),
        ("1.5 hours", 90),
        ("under 15 minutes", 14),
    ],
)
def test_natural_time_budgets(time_budget, cap):
    from shl_service import _query_limit

    assert _query_limit(time_budget) == cap


def test_unknown_model_links_are_ignored():
    class Fake:
        def rerank(self, *args, **kwargs):
            return {"recommendations": [{"url": "https://invalid.example.org"}]}

    assert recommend("SQL", limit=1, reranker=Fake()) == recommend("SQL", limit=1)


def test_fallback_and_constraints(client, monkeypatch):
    from shl_service import rerank

    monkeypatch.setattr(rerank, "configured", lambda request: False)
    request = {"query": "Python and SQL", "use_llm": True, "max_duration": 15}
    result = client.post("/recommend", json=request).json()
    assert result["llm_status"] == "unavailable"
    assert result["retrieval"] == "hybrid"
    assert result["recommended_assessments"]
    assert all(r["duration"] <= 15 for r in result["recommended_assessments"])


def test_model_cannot_add_records(client):
    query = "A software engineer using SQL for relational databases"
    def run(**kwargs):
        result = client.post("/recommend", json={"query": query, **kwargs})
        assert result.status_code == 200
        return result.json()

    first, second = run(use_llm=False), run()
    assert first["llm_status"] == "off"
    assert second["llm_status"] == "applied"
    assert second["llm_model"] == "google/flan-t5-small"
    assert any("SQL" in r["name"] for r in second["recommended_assessments"])
    assert {x["url"] for x in first["recommended_assessments"]} == {
        x["url"] for x in second["recommended_assessments"]
    }


def test_inference_failure_preserves_order(client, monkeypatch):
    from shl_service import rerank

    body = {"query": "Python and Excel", "limit": 3}
    baseline = client.post("/recommend", json=dict(body, use_llm=False)).json()
    def fail(*args):
        raise RuntimeError("offline")
    monkeypatch.setattr(rerank, "score", fail)
    response = client.post("/recommend", json=body).json()
    assert response["llm_status"] == "inference_failed"
    assert response["recommended_assessments"] == baseline["recommended_assessments"]
