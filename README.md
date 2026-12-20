# Credit Risk Underwriting & Policy Agent

A production-ready **FastAPI** credit underwriting microservice migrated out of Jupyter/Colab notebooks. It combines three engineering paradigms into one auditable API:
1. **Deterministic Code:** Pydantic v2 schema validation, hard financial red-lines (90+ DPD auto-reject), and non-overridable probability guardrails.
2. **Predictive ML:** A serialized `scikit-learn` + `XGBoost` `Pipeline` trained on 42,064 cleaned internal banking and CIBIL bureau records to classify applicants into tiers `P1`–`P4`.
3. **Agentic LLM + RAG:** Gemini tool calling (`run_credit_risk_model`, `search_lending_policy`) grounded in a structured underwriting policy (`artifacts/lending_policy.md`) via section-level TF-IDF retrieval.

**Live App:** https://credit-risk-ai-agent.onrender.com  
**Interactive API Docs (Swagger):** https://credit-risk-ai-agent.onrender.com/docs


---

## Architecture

```text
Applicant JSON -> Pydantic Schema Check (HTTP 422 on invalid input)
               -> Gemini Agent (Chat AFC, max 3 tool calls, 25s timeout)
                    ├── Tool 1: run_credit_risk_model() -> XGBoost Pipeline + Rule Checks
                    └── Tool 2: search_lending_policy() -> TF-IDF RAG over lending_policy.md
               -> Deterministic Guardrail Override Layer
                    ├── Hard 90+ DPD Red-Line         -> AUTO_REJECT
                    ├── Predicted Tier == P3          -> HUMAN_REVIEW (low-recall safety gate)
                    ├── Confidence < 0.65 / Margin < 0.15 -> HUMAN_REVIEW
                    ├── P(P4) >= 0.25 on Approval     -> HUMAN_REVIEW (asymmetric tail-risk gate)
                    └── LLM Timeout / Malformed JSON  -> DEGRADED_FALLBACK (ML + RAG, HTTP 200)
