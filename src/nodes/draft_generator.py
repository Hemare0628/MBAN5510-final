"""
Draft Generation Node
=====================
Generates a professional, patient-facing draft response using the LLM,
based on the intent and the structured result stored in ``action_result``.

The draft is intentionally labelled as *unreviewed* until it passes through
the Human-in-the-Loop (HITL) node that follows.

Middleware applied
------------------
* ModelCallLimitMiddleware – enforces LLM call budget
* ModelRetryMiddleware     – handles transient failures
* ModelFallbackMiddleware  – falls back to secondary model if needed

State fields updated
--------------------
draft_response, model_call_count, route_path, messages
"""

import json

from langchain_core.messages import HumanMessage, SystemMessage

from src.middleware.fallback import ModelFallbackMiddleware
from src.middleware.limits import ModelCallLimitMiddleware
from src.middleware.retry import ModelRetryMiddleware

_limiter = ModelCallLimitMiddleware(max_calls=10)
_retry   = ModelRetryMiddleware(max_retries=3, base_delay=1.0)
_llm     = ModelFallbackMiddleware()

_SYSTEM_PROMPT = """\
You are a professional patient communication specialist at Halifax Medical Centre.
Write a clear, empathetic, and concise response to a patient based on the
appointment action that was just completed.

Guidelines:
- Use a warm but professional tone.
- Address the patient by name if available.
- Confirm the key details of the action taken (date, type, doctor).
- For prep instructions: present them as a numbered list.
- Do NOT offer clinical advice or medical opinions.
- Keep the response under 150 words.
- End with an invitation to contact the scheduling office if they have questions.
"""


def _build_user_prompt(state: dict) -> str:
    """Construct the LLM user-turn prompt from workflow state."""
    intent = state.get("intent", "unknown")
    result = state.get("action_result") or {}
    patient = state.get("patient_name") or result.get("patient_name", "")

    if intent == "reschedule":
        # Detect "one month later" case: date is approximate, staff must confirm.
        is_approx = str(state.get("preferred_date", "")).strip().upper() == "ONE_MONTH_LATER"
        if is_approx:
            instruction = (
                "Write a confirmation response for the reschedule.\n"
                "IMPORTANT: The patient asked to reschedule 'one month later' — the date shown "
                "is a computed estimate. Phrase the draft as TENTATIVE: use wording like "
                "'tentatively rescheduled' and end with exactly this sentence: "
                "'Our scheduling team will confirm the final date and time with you shortly.'"
            )
        else:
            instruction = "Write a confirmation response for the reschedule."
        return (
            f"Patient name: {patient or 'the patient'}\n"
            f"Action: Reschedule appointment\n"
            f"Details: {json.dumps(result, indent=2)}\n\n"
            f"{instruction}"
        )
    elif intent == "cancel":
        return (
            f"Patient name: {patient or 'the patient'}\n"
            f"Action: Cancel appointment\n"
            f"Details: {json.dumps(result, indent=2)}\n\n"
            "Write a confirmation response for the cancellation."
        )
    elif intent == "prep_instructions":
        instructions = result.get("instructions", [])
        apt_type = result.get("appointment_type", state.get("appointment_type", "your appointment"))
        return (
            f"Patient name: {patient or 'the patient'}\n"
            f"Action: Provide preparation instructions\n"
            f"Procedure: {apt_type}\n"
            f"Instructions: {json.dumps(instructions, indent=2)}\n\n"
            "Write a patient-friendly message presenting these instructions."
        )
    else:
        return (
            f"Patient name: {patient or 'the patient'}\n"
            f"Intent: {intent}\n"
            f"Details: {json.dumps(result, indent=2)}\n\n"
            "Write an appropriate response for this appointment request."
        )


def draft_generation_node(state: dict) -> dict:
    """LangGraph node: generate a draft patient response using the LLM."""
    _limiter.check(state)

    # ── Short-circuit: action failed (appointment type not found for this patient) ──
    result = state.get("action_result") or {}
    if result.get("success") is False:
        error   = result.get("error", "Appointment not found.")
        patient = state.get("patient_name") or result.get("patient_name", "")
        intent  = state.get("intent", "unknown")
        action_word = "reschedule" if intent == "reschedule" else "cancel"
        greeting    = f"Hi **{patient}**,\n\n" if patient else ""
        draft = (
            f"{greeting}We were unable to **{action_word}** your appointment.\n\n"
            f"{error}\n\n"
            "Please check your active appointments in the panel on the left, "
            "or contact us at **(902) 555-0000** / "
            "scheduling@halifaxmedical.example.com for assistance."
        )
        print(f"  [DraftGeneration] action_result.success=False — skipping LLM.")
        return {
            "draft_response": draft,
            "final_response": draft,
            "status":         "NEED_INFO",
            "route_path":     ["draft_generation"],
            **_limiter.increment(state),
            "messages": state.get("messages", []) + [
                {"role": "assistant", "content": f"[NOT FOUND] {draft}"},
            ],
        }

    user_prompt = _build_user_prompt(state)

    @_retry.wrap
    def call_llm():
        return _llm.invoke([
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ])

    response = call_llm()
    draft = response.content.strip()

    print(f"  [DraftGeneration] Draft generated ({len(draft)} chars).")

    return {
        "draft_response": draft,
        "route_path":     ["draft_generation"],
        **_limiter.increment(state),
        "messages": state.get("messages", []) + [
            {"role": "assistant", "content": f"[DRAFT] {draft}"},
        ],
    }
