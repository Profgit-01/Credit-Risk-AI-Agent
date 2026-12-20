import json
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.engine import ARTIFACTS_DIR, ApplicantProfile, CreditRiskEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Credit Risk Underwriting & Policy Agent",
    description=(
        "Production credit underwriting microservice combining deterministic Pydantic/policy "
        "guardrails, a serialized Top-12 XGBoost pipeline, TF-IDF policy RAG, and Gemini tool calling."
    ),
    version="1.0.0",
)

engine = CreditRiskEngine()
SAMPLE_APPLICANTS = json.loads((ARTIFACTS_DIR / "sample_applicants.json").read_text(encoding="utf-8"))
MODEL_METRICS = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))


@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": engine.pipeline is not None,
        "selected_feature_count": len(engine.selected_features),
        "policy_sections_indexed": len(engine.rag.sections),
        "llm_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "llm_model": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    }


@app.get("/samples")
def get_samples():
    return {"samples": SAMPLE_APPLICANTS}


@app.get("/metrics")
def get_metrics():
    return MODEL_METRICS


@app.post("/predict")
def predict_fast(applicant: ApplicantProfile):
    """Low-latency (<50ms) deterministic + ML endpoint without LLM overhead."""
    ml_result = engine.score_applicant(applicant)
    rule_result = engine.run_policy_rules(applicant)
    guarded = engine.compute_guarded_decision(ml_result, rule_result)
    return {
        "final_decision": guarded["final_decision"],
        "mode": "DETERMINISTIC_ML_ONLY",
        "guardrail_triggers": guarded["guardrail_triggers"],
        "ml_prediction": ml_result,
        "rule_checks": rule_result,
    }


@app.post("/triage")
def triage_with_agent(applicant: ApplicantProfile):
    """Full underwriting pipeline: Pydantic -> Gemini Tool Calling -> XGBoost + RAG -> Guardrail Override."""
    return engine.evaluate_with_agent(applicant)
