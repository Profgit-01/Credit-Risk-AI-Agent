import json
import os
import re
import time
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.pipeline import Pipeline
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "credit_pipeline.joblib"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
XGB_MODEL_PATH = ARTIFACTS_DIR / "xgb_model.json"
POLICY_PATH = ARTIFACTS_DIR / "lending_policy.md"

EducationType = Literal[
    "12TH",
    "GRADUATE",
    "OTHERS",
    "POST-GRADUATE",
    "PROFESSIONAL",
    "SSC",
    "UNDER GRADUATE",
]
ProductEnqType = Literal["AL", "CC", "ConsumerLoan", "HL", "PL", "others"]
DecisionType = Literal["AUTO_APPROVE", "APPROVE_STANDARD", "HUMAN_REVIEW", "AUTO_REJECT"]

CONFIDENCE_FLOOR = 0.65
MARGIN_FLOOR = 0.15
P4_TAIL_RISK_LIMIT = 0.25


class ApplicantProfile(BaseModel):
    """Strict schema matching the Top-12 production credit risk pipeline."""

    enq_L3m: int = Field(..., ge=0, le=100, description="Bureau inquiries in last 3 months")
    Age_Oldest_TL: int = Field(..., ge=0, le=1000, description="Age of oldest tradeline (months)")
    num_std_12mts: int = Field(..., ge=0, le=500, description="Standard payment counts in last 12 months")
    pct_PL_enq_L6m_of_ever: float = Field(
        ..., ge=0.0, le=1.0, description="Share of lifetime PL inquiries made in last 6 months"
    )
    max_recent_level_of_deliq: int = Field(
        ..., ge=0, le=1000, description="Max recent delinquency level (DPD)"
    )
    time_since_recent_enq: int = Field(
        ..., ge=0, le=10000, description="Days since most recent credit inquiry"
    )
    last_prod_enq2: ProductEnqType = Field(..., description="Most recently inquired product type")
    recent_level_of_deliq: int = Field(
        ..., ge=0, le=1000, description="Most recent delinquency level (DPD)"
    )
    EDUCATION: EducationType = Field(..., description="Applicant education category")
    first_prod_enq2: ProductEnqType = Field(..., description="First ever inquired product type")
    Secured_TL: int = Field(..., ge=0, le=200, description="Number of secured tradelines")
    Age_Newest_TL: int = Field(..., ge=0, le=1000, description="Age of newest tradeline (months)")


class PolicyRAG:
    """Section-level TF-IDF retriever over lending_policy.md (fast, transparent, zero GPU/RAM bloat)."""

    def __init__(self, policy_path: Path = POLICY_PATH):
        text = policy_path.read_text(encoding="utf-8")
        raw_sections = re.split(r"\n(?=##\s+)", text)
        self.sections: list[dict] = []
        for chunk in raw_sections:
            chunk = chunk.strip()
            if not chunk.startswith("## "):
                continue
            lines = chunk.splitlines()
            header = lines[0].replace("## ", "").strip()
            sec_id = header.split(":")[0].strip()
            body = "\n".join(lines[1:]).strip()
            self.sections.append(
                {
                    "section_id": sec_id,
                    "title": header,
                    "content": body,
                }
            )
        corpus = [f"{s['title']}\n{s['content']}" for s in self.sections]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        top_idx = np.argsort(scores)[::-1][:top_k]
        results = []
        for i in top_idx:
            results.append(
                {
                    "section_id": self.sections[i]["section_id"],
                    "title": self.sections[i]["title"],
                    "relevance_score": round(float(scores[i]), 4),
                    "content": self.sections[i]["content"],
                }
            )
        return results


class CreditRiskEngine:
    def __init__(self, model_path: Path = MODEL_PATH, policy_path: Path = POLICY_PATH):
        if PREPROCESSOR_PATH.exists() and XGB_MODEL_PATH.exists():
            self.bundle = joblib.load(PREPROCESSOR_PATH)
            clf = xgb.XGBClassifier()
            clf.load_model(str(XGB_MODEL_PATH))
            self.pipeline = Pipeline(
                [("preprocessor", self.bundle["preprocessor"]), ("classifier", clf)]
            )
        else:
            self.bundle = joblib.load(model_path)
            self.pipeline = self.bundle["pipeline"]
        self.classes: list[str] = self.bundle["classes"]
        self.selected_features: list[str] = self.bundle["selected_features"]
        self.rag = PolicyRAG(policy_path)

    def score_applicant(self, applicant: ApplicantProfile) -> dict:
        row_df = pd.DataFrame([applicant.model_dump()])[self.selected_features]
        probs = self.pipeline.predict_proba(row_df)[0]
        prob_map = {cls: round(float(p), 4) for cls, p in zip(self.classes, probs)}

        sorted_idx = np.argsort(probs)[::-1]
        top_tier = self.classes[sorted_idx[0]]
        confidence = float(probs[sorted_idx[0]])
        margin = float(probs[sorted_idx[0]] - probs[sorted_idx[1]])

        return {
            "predicted_tier": top_tier,
            "probabilities": prob_map,
            "confidence": round(confidence, 4),
            "top2_margin": round(margin, 4),
            "p4_tail_risk": prob_map.get("P4", 0.0),
        }

    def run_policy_rules(self, applicant: ApplicantProfile) -> dict:
        hard_reject_flags: list[str] = []
        soft_review_flags: list[str] = []

        if applicant.max_recent_level_of_deliq >= 90 or applicant.recent_level_of_deliq >= 90:
            hard_reject_flags.append(
                f"SEC-2: Severe delinquency >= 90 DPD (recent={applicant.recent_level_of_deliq}, max={applicant.max_recent_level_of_deliq})"
            )

        if applicant.enq_L3m >= 4:
            soft_review_flags.append(
                f"SEC-3: High recent inquiry velocity (enq_L3m={applicant.enq_L3m} >= 4)"
            )

        if applicant.pct_PL_enq_L6m_of_ever >= 0.75 and applicant.enq_L3m >= 3:
            soft_review_flags.append(
                f"SEC-3: High personal-loan inquiry concentration ({applicant.pct_PL_enq_L6m_of_ever:.2f} with {applicant.enq_L3m} inquiries)"
            )

        if applicant.Age_Oldest_TL < 6:
            soft_review_flags.append(
                f"SEC-4: Thin credit file (Age_Oldest_TL={applicant.Age_Oldest_TL} < 6 months)"
            )

        return {
            "hard_reject_flags": hard_reject_flags,
            "soft_review_flags": soft_review_flags,
        }

    def compute_guarded_decision(self, ml_result: dict, rule_result: dict) -> dict:
        tier = ml_result["predicted_tier"]
        base_map = {
            "P1": "AUTO_APPROVE",
            "P2": "APPROVE_STANDARD",
            "P3": "HUMAN_REVIEW",
            "P4": "AUTO_REJECT",
        }
        decision = base_map[tier]
        triggers: list[str] = []

        if rule_result["hard_reject_flags"]:
            decision = "AUTO_REJECT"
            triggers.append("HARD_REDLINE_90DPD_REJECT")
            return {"final_decision": decision, "guardrail_triggers": triggers}

        if tier == "P3":
            decision = "HUMAN_REVIEW"
            triggers.append("P3_LOW_RECALL_MANDATORY_ESCALATION")

        if ml_result["confidence"] < CONFIDENCE_FLOOR:
            decision = "HUMAN_REVIEW"
            triggers.append(
                f"LOW_CONFIDENCE_ESCALATION ({ml_result['confidence']:.2f} < {CONFIDENCE_FLOOR})"
            )

        if ml_result["top2_margin"] < MARGIN_FLOOR:
            decision = "HUMAN_REVIEW"
            triggers.append(
                f"NARROW_MARGIN_ESCALATION ({ml_result['top2_margin']:.2f} < {MARGIN_FLOOR})"
            )

        if decision in ("AUTO_APPROVE", "APPROVE_STANDARD") and ml_result["p4_tail_risk"] >= P4_TAIL_RISK_LIMIT:
            decision = "HUMAN_REVIEW"
            triggers.append(
                f"P4_TAIL_RISK_GUARDRAIL (P(P4)={ml_result['p4_tail_risk']:.2f} >= {P4_TAIL_RISK_LIMIT})"
            )

        if decision in ("AUTO_APPROVE", "APPROVE_STANDARD") and rule_result["soft_review_flags"]:
            decision = "HUMAN_REVIEW"
            triggers.append("POLICY_SOFT_FLAG_ESCALATION")

        return {"final_decision": decision, "guardrail_triggers": triggers}

    @staticmethod
    def _parse_llm_json(raw_text: str) -> dict | None:
        if not raw_text:
            return None
        cleaned = raw_text.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)
        else:
            brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if brace:
                cleaned = brace.group(0)
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None

    def _build_deterministic_memo(
        self,
        applicant: ApplicantProfile,
        ml_result: dict,
        rule_result: dict,
        guarded: dict,
        policy_hits: list[dict],
    ) -> dict:
        tier = ml_result["predicted_tier"]
        decision = guarded["final_decision"]
        cited = [h["section_id"] for h in policy_hits]
        risk_factors = (
            rule_result["hard_reject_flags"]
            + rule_result["soft_review_flags"]
            + [
                f"Recent 3M inquiries: {applicant.enq_L3m}",
                f"Oldest tradeline: {applicant.Age_Oldest_TL} months | Secured lines: {applicant.Secured_TL}",
                f"Max recent delinquency: {applicant.max_recent_level_of_deliq} DPD",
            ]
        )
        summary = (
            f"Decision: {decision} (ML Tier {tier}, confidence {ml_result['confidence']:.2%}, "
            f"P(P4)={ml_result['p4_tail_risk']:.2%}). "
            + (
                f"Guardrails triggered: {', '.join(guarded['guardrail_triggers'])}."
                if guarded["guardrail_triggers"]
                else "No escalation guardrails triggered; applicant meets policy criteria."
            )
        )
        return {
            "analyst_summary": summary,
            "cited_sections": cited,
            "key_risk_factors": risk_factors[:5],
        }

    def evaluate_with_agent(self, applicant: ApplicantProfile) -> dict:
        t0 = time.perf_counter()
        tool_trace: list[dict] = []
        cached_ml: dict | None = None
        cached_rules: dict | None = None
        retrieved_policies: list[dict] = []

        def run_credit_risk_model() -> dict:
            """Score the applicant with the serialized XGBoost pipeline and run deterministic rule checks."""
            nonlocal cached_ml, cached_rules
            cached_ml = self.score_applicant(applicant)
            cached_rules = self.run_policy_rules(applicant)
            tool_trace.append(
                {
                    "tool": "run_credit_risk_model",
                    "args": {},
                    "predicted_tier": cached_ml["predicted_tier"],
                    "confidence": cached_ml["confidence"],
                }
            )
            return {"ml_prediction": cached_ml, "rule_checks": cached_rules}

        def search_lending_policy(query: str) -> list[dict]:
            """Retrieve relevant sections from the bank's lending policy using RAG."""
            hits = self.rag.search(query, top_k=3)
            for h in hits:
                if h["section_id"] not in {p["section_id"] for p in retrieved_policies}:
                    retrieved_policies.append(h)
            tool_trace.append(
                {
                    "tool": "search_lending_policy",
                    "args": {"query": query},
                    "returned_sections": [h["section_id"] for h in hits],
                }
            )
            return hits

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        mode = "AGENTIC_LLM"
        fallback_reason: str | None = None
        llm_decision: str | None = None
        llm_parsed: dict | None = None

        if not api_key or genai is None:
            mode = "DEGRADED_FALLBACK"
            fallback_reason = "GEMINI_API_KEY not configured; served safely via deterministic ML + RAG."
        else:
            try:
                client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(timeout=25_000),
                )
                prompt = (
                    "You are a senior bank credit underwriting analyst.\n"
                    "Mandatory steps (be fast and concise):\n"
                    "1. Call `run_credit_risk_model` ONCE. Never guess the tier.\n"
                    "2. Call `search_lending_policy` ONCE with one combined query covering the predicted tier and key risk signals.\n"
                    "3. Immediately return ONLY a valid JSON object (no extra text) with exact keys:\n"
                    '   - "recommended_decision": one of ["AUTO_APPROVE", "APPROVE_STANDARD", "HUMAN_REVIEW", "AUTO_REJECT"]\n'
                    '   - "analyst_summary": concise 2-3 sentence underwriting memo citing exact metrics and policy sections\n'
                    '   - "cited_sections": list of section IDs like ["SEC-1", "SEC-5"]\n'
                    '   - "key_risk_factors": list of 3-5 short bullet strings\n\n'
                    f"Applicant Payload:\n{json.dumps(applicant.model_dump(), indent=2)}"
                )
                cfg_kwargs = {
                    "tools": [run_credit_risk_model, search_lending_policy],
                    "temperature": 0.1,
                }
                if hasattr(types, "AutomaticFunctionCallingConfig"):
                    cfg_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                        maximum_remote_calls=3
                    )
                chat = client.chats.create(
                    model=model_name,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                response = chat.send_message(prompt)
                llm_parsed = self._parse_llm_json(response.text or "")
                if llm_parsed is None:
                    mode = "DEGRADED_FALLBACK"
                    fallback_reason = "LLM returned malformed JSON; fell back to deterministic memo."
                else:
                    llm_decision = llm_parsed.get("recommended_decision")
            except Exception as exc:
                mode = "DEGRADED_FALLBACK"
                fallback_reason = f"LLM call failed ({type(exc).__name__}: {exc}); served via deterministic fallback."

        # Guarantee ML & policy rules always executed (prevents LLM tool-bypass bugs)
        tool_bypass_detected = cached_ml is None
        if cached_ml is None:
            cached_ml = self.score_applicant(applicant)
        if cached_rules is None:
            cached_rules = self.run_policy_rules(applicant)

        if not retrieved_policies:
            rag_query = (
                f"Tier {cached_ml['predicted_tier']} approval escalation rules "
                f"inquiries {applicant.enq_L3m} delinquency {applicant.max_recent_level_of_deliq}"
            )
            retrieved_policies = self.rag.search(rag_query, top_k=3)

        guarded = self.compute_guarded_decision(cached_ml, cached_rules)
        final_decision = guarded["final_decision"]

        guardrail_override = False
        override_reason: str | None = None
        if mode == "AGENTIC_LLM":
            if tool_bypass_detected:
                guardrail_override = True
                override_reason = "LLM bypassed ML tool; deterministic pipeline enforced decision."
            elif llm_decision != final_decision:
                guardrail_override = True
                override_reason = (
                    f"LLM proposed '{llm_decision}', overridden to '{final_decision}' by deterministic guardrails."
                )

        if mode == "AGENTIC_LLM" and llm_parsed:
            memo = {
                "analyst_summary": str(llm_parsed.get("analyst_summary", "")).strip(),
                "cited_sections": llm_parsed.get("cited_sections") or [p["section_id"] for p in retrieved_policies],
                "key_risk_factors": llm_parsed.get("key_risk_factors") or [],
            }
        else:
            memo = self._build_deterministic_memo(
                applicant, cached_ml, cached_rules, guarded, retrieved_policies
            )

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "final_decision": final_decision,
            "mode": mode,
            "fallback_reason": fallback_reason,
            "llm_proposed_decision": llm_decision,
            "guardrail_override": guardrail_override,
            "override_reason": override_reason,
            "guardrail_triggers": guarded["guardrail_triggers"],
            "ml_prediction": cached_ml,
            "rule_checks": cached_rules,
            "analyst_memo": memo,
            "retrieved_policy_sections": [
                {"section_id": p["section_id"], "title": p["title"], "relevance_score": p["relevance_score"]}
                for p in retrieved_policies
            ],
            "tool_trace": tool_trace,
            "latency_ms": latency_ms,
        }
