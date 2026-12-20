import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
SAMPLES = json.loads(
    (Path(__file__).resolve().parent.parent / "artifacts" / "sample_applicants.json").read_text()
)


def _sample(sample_id: str) -> dict:
    for s in SAMPLES:
        if s["id"] == sample_id:
            return dict(s["payload"])
    raise KeyError(sample_id)


def test_health_and_samples():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["policy_sections_indexed"] == 6

    s = client.get("/samples")
    assert s.status_code == 200
    assert len(s.json()["samples"]) >= 4


def test_invalid_schema_returns_422():
    bad = _sample("sample_p1")
    bad["enq_L3m"] = -5
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_hard_redline_90dpd_overrides_prime_applicant():
    prime_with_deliq = _sample("sample_p1")
    prime_with_deliq["max_recent_level_of_deliq"] = 120
    r = client.post("/predict", json=prime_with_deliq)
    assert r.status_code == 200
    body = r.json()
    assert body["final_decision"] == "AUTO_REJECT"
    assert "HARD_REDLINE_90DPD_REJECT" in body["guardrail_triggers"]


def test_p3_mandatory_human_review_escalation():
    r = client.post("/predict", json=_sample("sample_p3"))
    assert r.status_code == 200
    body = r.json()
    assert body["ml_prediction"]["predicted_tier"] == "P3"
    assert body["final_decision"] == "HUMAN_REVIEW"
    assert "P3_LOW_RECALL_MANDATORY_ESCALATION" in body["guardrail_triggers"]


def test_triage_degraded_fallback_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r = client.post("/triage", json=_sample("sample_p3"))
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "DEGRADED_FALLBACK"
    assert body["final_decision"] == "HUMAN_REVIEW"
    assert len(body["retrieved_policy_sections"]) >= 1
    assert "analyst_summary" in body["analyst_memo"]
