# Retail Credit Underwriting & Escalation Policy (v2.1)

## SEC-1: Approval Tier Definitions and Base Routing
The bank classifies retail loan applicants into four risk tiers derived from bureau history and internal credit behavior:
- **Tier P1 (Prime — Low Risk):** Strong credit tenure, clean standard-account history (`num_std_12mts`), and minimal recent inquiry pressure. Base routing: `AUTO_APPROVE` at prime interest rates.
- **Tier P2 (Standard — Acceptable Risk):** Healthy repayment profile with moderate credit history. Base routing: `APPROVE_STANDARD` under standard pricing and loan caps.
- **Tier P3 (Borderline — High Classification Variance):** Applicants whose bureau signals overlap prime and high-risk segments. Because historical model recall on Tier P3 is low (~28%), automated approval or rejection is prohibited. Mandatory routing: `HUMAN_REVIEW`.
- **Tier P4 (Subprime — High Default Risk):** Elevated inquiry velocity (`enq_L3m`), recent delinquency severity, or weak repayment track record. Base routing: `AUTO_REJECT` with adverse-action notice.

## SEC-2: Hard Deterministic Red-Lines (Zero-Exception Auto-Reject)
Regardless of ML tier or agent reasoning, deterministic code must immediately block approval and route to `AUTO_REJECT` if any severe delinquency red-line is breached:
- `max_recent_level_of_deliq >= 90` days past due (DPD), OR
- `recent_level_of_deliq >= 90` days past due (DPD).
No automated system or LLM agent may override a 90+ DPD delinquency block.

## SEC-3: Inquiry Velocity and Credit-Hungry Behavior
Recent credit-seeking surges strongly correlate with near-term default risk:
- **High Recent Inquiry Velocity (`enq_L3m >= 4`):** Applicants with 4 or more bureau inquiries in the last 3 months require enhanced underwriting scrutiny and cannot be auto-approved.
- **Unsecured Personal Loan Concentration (`pct_PL_enq_L6m_of_ever >= 0.75` combined with `enq_L3m >= 3`):** Signals acute liquidity stress; must escalate to `HUMAN_REVIEW` if not already rejected.
- **Very Recent Inquiry (`time_since_recent_enq <= 7` days):** Note as an active-shopping risk factor in the underwriting memo, especially when `last_prod_enq2` is `PL` or `CC`.

## SEC-4: Credit Depth, Collateral, and Thin-File Rules
- **Thin Credit File (`Age_Oldest_TL < 6` months):** Insufficient historical performance to trust automated approval. Any `AUTO_APPROVE` or `APPROVE_STANDARD` prediction on a thin file must downgrade to `HUMAN_REVIEW`.
- **Secured Credit Buffer (`Secured_TL >= 2`):** Presence of multiple secured tradelines (home, auto, or gold loans) and long credit tenure (`Age_Oldest_TL >= 60` months) act as stabilizing risk mitigants.
- **Rapid New Account Opening (`Age_Newest_TL <= 2` months):** Opening new lines immediately before applying indicates stacking risk; disclose in the analyst memo.

## SEC-5: Model Uncertainty and Tail-Risk Guardrails
Automated decisions must never rely on ambiguous model scores:
- **Low Confidence Escalation:** If the highest predicted class probability `max_prob < 0.65`, override any automated approval or rejection to `HUMAN_REVIEW`.
- **Narrow Margin Escalation:** If the probability gap between the top two tiers `p1 - p2 < 0.15`, override to `HUMAN_REVIEW`.
- **Asymmetric P4 Tail-Risk Guardrail:** Approving a true P4 borrower is far costlier than reviewing a borderline P2 borrower. If predicted probability `P(P4) >= 0.25` while the top predicted class is `P1` or `P2`, block approval and force `HUMAN_REVIEW`.

## SEC-6: Auditability and Degraded-Mode Continuity
Every underwriting decision must return:
1. The exact ML class probability distribution (`P1`–`P4`),
2. All triggered deterministic rules and guardrail override flags,
3. Cited policy section IDs (`SEC-1` through `SEC-6`).
If the LLM explanation service times out, hits rate limits, or returns malformed JSON, the system must fall back to `DEGRADED_FALLBACK` mode using deterministic rules + ML scoring + RAG clauses without failing the HTTP request.
