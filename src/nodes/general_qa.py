"""
General Q&A Node
================
Handles messages with ``unknown`` intent that already passed the moderation
risk screen.  Covers two types of questions:

  1. Health information questions (symptoms, conditions, treatments, preparation)
     → Live MedlinePlus retrieval (RAG) + evidence-based LLM answer with sources

  2. Clinic / administrative questions (hours, parking, location, booking)
     → LLM answers from general knowledge

Flow
----
The node first calls ``get_health_context(message)`` which queries the
MedlinePlus Web Service and returns compressed, numbered evidence passages.

  • If MedlinePlus returns context  → use ``_HEALTH_SYSTEM_PROMPT`` (RAG mode)
  • If MedlinePlus returns nothing  → use ``_CLINIC_SYSTEM_PROMPT`` (LLM mode)

Clinical diagnoses and personalised medical advice are always refused.
No HITL review is required for either type.

Middleware applied
------------------
* ModelCallLimitMiddleware – pre-flight check before every LLM call
* ModelRetryMiddleware     – wraps the LLM call with exponential back-off
* ModelFallbackMiddleware  – switches to a secondary model on persistent failure

State fields updated
--------------------
status, final_response, draft_response, hitl_approved, model_call_count,
route_path, messages
"""

import re
from typing import List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from src.middleware.fallback import ModelFallbackMiddleware
from src.middleware.limits import ModelCallLimitMiddleware
from src.middleware.retry import ModelRetryMiddleware
from src.tools.medlineplus_tool import get_health_context

# ---------------------------------------------------------------------------
# Middleware instances
# ---------------------------------------------------------------------------
_limiter = ModelCallLimitMiddleware(max_calls=10)
_retry   = ModelRetryMiddleware(max_retries=3, base_delay=1.0)
_llm     = ModelFallbackMiddleware()

# ---------------------------------------------------------------------------
# High-risk symptom combination detection
# ---------------------------------------------------------------------------
# Each entry: (condition_keywords, symptom_keywords, warning_text)
# Both a condition AND a symptom keyword must appear (in any order) to trigger.
_HIGH_RISK_COMBOS: List[Tuple[List[str], List[str], str]] = [
    (
        ["asthma", "athsma", "copd", "emphysema", "lung disease", "bronchitis"],
        ["flu", "fever", "cough", "cold", "respiratory", "breathe", "breathing", "infection"],
        "**⚠️ HIGH-RISK COMBINATION — Asthma / Lung Disease + Respiratory Infection**\n"
        "Respiratory infections such as flu can trigger severe or life-threatening asthma attacks. "
        "Please contact a doctor today — do not wait to see if symptoms improve on their own.",
    ),
    (
        ["heart disease", "cardiovascular", "heart failure", "cardiac", "angina",
         "coronary", "hypertension", "high blood pressure", "heart attack", "arrhythmia"],
        ["flu", "fever", "infection", "cold", "pneumonia", "chest", "dizzy",
         "fatigue", "shortness of breath", "cough"],
        "**⚠️ HIGH-RISK COMBINATION — Cardiovascular Disease + Infection / Fever**\n"
        "Flu and respiratory infections substantially raise the risk of cardiac events in patients "
        "with heart conditions. Please seek medical evaluation promptly — same day if possible.",
    ),
    (
        ["diabetes", "diabetic", "blood sugar", "type 1 diabetes", "type 2 diabetes",
         "insulin", "hypoglycemia", "hyperglycemia", "a1c"],
        ["flu", "fever", "sick", "vomiting", "nausea", "infection", "cold", "blood sugar"],
        "**⚠️ HIGH-RISK COMBINATION — Diabetes + Illness / Fever**\n"
        "Illness can cause dangerous blood sugar swings in diabetic patients (both high and low). "
        "Monitor your glucose frequently and contact your doctor if readings are unstable.",
    ),
    (
        ["cancer", "chemotherapy", "chemo", "immunocompromised", "immunosuppressed",
         "transplant", "hiv", "aids", "autoimmune", "on steroids", "corticosteroids"],
        ["fever", "flu", "infection", "cold", "cough", "chills", "fatigue"],
        "**⚠️ HIGH-RISK COMBINATION — Immunocompromised + Fever / Infection**\n"
        "Fever or infection in patients with a weakened immune system can escalate rapidly. "
        "Please seek medical care immediately — do not wait.",
    ),
    (
        ["pregnant", "pregnancy", "trimester", "expecting"],
        ["fever", "flu", "infection", "cold", "cough", "chills"],
        "**⚠️ HIGH-RISK COMBINATION — Pregnancy + Fever / Infection**\n"
        "Flu and fever during pregnancy can harm both mother and baby. "
        "Please contact your OB/GYN or doctor right away.",
    ),
    (
        ["stroke", "tia", "transient ischemic", "blood clot", "dvt", "anticoagulant",
         "warfarin", "blood thinner"],
        ["fever", "flu", "infection", "cold", "dehydration", "vomiting", "diarrhea"],
        "**⚠️ HIGH-RISK COMBINATION — Stroke / Clotting History + Infection / Dehydration**\n"
        "Infection and dehydration increase clotting risk in patients with a stroke or DVT history. "
        "Please contact your doctor promptly.",
    ),
]

_ELDERLY_AGE_THRESHOLD = 65


def _assess_risk(text: str) -> str:
    """
    Scan *text* (message + any accumulated conversation context) for known
    high-risk symptom combinations.

    Returns a formatted warning string if a combination is detected,
    or an empty string if the message appears low-risk.
    """
    lower = text.lower()

    # Check named condition+symptom pairs
    for conditions, symptoms, warning in _HIGH_RISK_COMBOS:
        if any(c in lower for c in conditions) and any(s in lower for s in symptoms):
            return warning

    # Detect elderly patients (e.g. "I am 68 years old", "65-year-old")
    age_match = re.search(
        r'\b([6-9]\d|[1-9]\d{2})\s*(?:[-\s]?years?[-\s]?old|y\.?o\.?)\b', lower
    )
    if age_match:
        age = int(re.sub(r"\D", "", age_match.group(1)))
        if age >= _ELDERLY_AGE_THRESHOLD:
            infection_words = [
                "flu", "fever", "infection", "cold", "pneumonia",
                "dizzy", "confusion", "fall", "cough", "chills",
            ]
            if any(w in lower for w in infection_words):
                return (
                    f"**⚠️ HIGH-RISK — Older Adult (age {age}) + Infection / Fever**\n"
                    "Adults 65 and older face significantly higher risk of serious complications "
                    "from flu and infections. Please consult a doctor today."
                )

    return ""


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------
_HEALTH_SYSTEM_PROMPT = """\
You are a knowledgeable health information assistant for Halifax Medical Centre.
Use the MedlinePlus evidence below as your primary source and give the patient
a thorough, structured answer.

Structure your response with these four sections (use bold headings):

**Relief & Management**
  Describe non-pharmacological self-care steps: rest, hydration, heat/cold
  therapy, posture, dietary adjustments, and similar measures.
  NEVER name or recommend specific medications or dosages.
  If medication may help, say only: "Over-the-counter pain relievers or other
  medications may be appropriate — please consult your pharmacist or doctor
  before taking anything."

**Warning Signs — When It May Be Getting Worse**
  Describe specific symptoms or changes that indicate the condition is worsening
  or that a different/more serious condition may be developing.  Be concrete
  (e.g. "fever above 38.5 °C", "vision changes", "sudden severe pain").

**What to Do If It Worsens**
  Advise what action to take at each level of severity:
    • Self-monitor at home (mild) → contact clinic (moderate) → go to ER (severe).

**Suggested Tests or Next Steps**
  Mention common diagnostic tests a doctor might order for this condition
  (e.g. blood count, imaging, urine test) and when they are typically recommended.

RULES:
- Use the retrieved context as your primary source; do NOT deflect or refuse if
  the context covers the question.
- NEVER recommend specific medications, drug names, or dosages — this is outside
  the scope of this service and carries medical-legal risk.
- Only add a personalised-advice disclaimer at the very end if the question
  requires this patient's specific lab values or examination findings:
  "For advice tailored to your situation, please speak with your doctor or call
   us at (902) 555-0000."
- Keep the total response under 350 words.  Use plain language — no jargon.
- End with: Sources: [bracket numbers used, e.g. [1], [2]]
"""

_CLINIC_SYSTEM_PROMPT = """\
You are a knowledgeable health information assistant for Halifax Medical Centre.
Your goal is to give the patient the most helpful, structured answer you can.

For health or symptom questions, always cover these four areas:

**Relief & Management**
  Non-pharmacological self-care steps only (rest, hydration, heat/cold, etc.).
  NEVER name specific medications or dosages.  If medication may help, say:
  "Over-the-counter options may be appropriate — please ask your pharmacist or
   doctor which is right for you."

**Warning Signs — When It May Be Getting Worse**
  Concrete symptoms that mean the condition is worsening or something more
  serious is developing.

**What to Do If It Worsens**
  Tiered advice: self-monitor → contact clinic → go to ER.

**Suggested Tests or Next Steps**
  Common diagnostic tests a doctor might order.

For clinic / administrative questions, answer directly without the four sections.

NEVER recommend specific drug names or dosages — this is outside the scope of
this service.

Only if you genuinely cannot answer say:
  "I'm not sure — please contact us at (902) 555-0000 or
   scheduling@halifaxmedical.example.com."

Keep responses under 350 words.  Use plain, warm language.

Clinic contact:
  Phone : (902) 555-0000
  Email : scheduling@halifaxmedical.example.com
  Address: 1234 University Avenue, Halifax, NS B3H 1T8
"""


def general_qa_node(state: dict) -> dict:
    """LangGraph node: answer general or health questions via LLM (+ MedlinePlus RAG)."""
    _limiter.check(state)

    # Prefer PII-masked version; fall back to raw
    message = state.get("user_message_masked") or state.get("user_message", "")

    # ── High-risk combination detection ────────────────────────────────────
    # Scan the full message (which may include a "[Context: …]" prefix injected
    # by app.py from the accumulated conversation history) for dangerous
    # condition+symptom combinations.
    risk_warning = _assess_risk(message)
    if risk_warning:
        print(f"  [GeneralQA] ⚠ High-risk combination detected.")

    # ── Try MedlinePlus live retrieval ─────────────────────────────────────
    context, source_urls = get_health_context(message)

    if context:
        system_content = _HEALTH_SYSTEM_PROMPT + f"\n\nMedlinePlus context:\n{context}"
        log_tag = "health-RAG"
    else:
        system_content = _CLINIC_SYSTEM_PROMPT
        log_tag = "clinic-QA"

    # Inject the risk warning as a mandatory opening section if detected
    if risk_warning:
        system_content += (
            "\n\nCRITICAL PATIENT SAFETY ALERT — you MUST include the following warning "
            "verbatim at the very TOP of your response, before any other content:\n"
            f"{risk_warning}\n"
            "After the warning, continue with the four structured sections as normal."
        )

    system_msg = SystemMessage(content=system_content)

    @_retry.wrap
    def call_llm():
        return _llm.invoke([system_msg, HumanMessage(content=message)])

    response = call_llm()
    answer = response.content.strip()

    if context:
        print(f"  [GeneralQA/{log_tag}] Answered via MedlinePlus RAG. Sources: {source_urls}")
    else:
        print(f"  [GeneralQA/{log_tag}] Answered via LLM knowledge (no MedlinePlus results).")

    return {
        "status":         "READY",
        "final_response": answer,
        "draft_response": answer,
        "hitl_approved":  False,
        "route_path":     ["general_qa", "END"],
        **_limiter.increment(state),
        "messages": state.get("messages", []) + [
            {"role": "user",      "content": message},
            {"role": "assistant", "content": answer},
        ],
    }
