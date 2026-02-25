"""
MBAN 5510 Final Project — Appointment Assistance System
Web UI (Gradio)
===============
Optional web interface for demonstration purposes.

Run:
    python app.py
    # opens http://127.0.0.1:7860  in your browser

Three-panel layout
------------------
LEFT   – Message input + NEED_INFO prompt (shown inline) + Login panel + Patient profile
CENTRE – Execution Trace (live node-by-node progress)
RIGHT  – HITL Review panel (approve / edit draft) → Final Response

Authentication flow
-------------------
1. User types a message and submits — no pre-selection required.
2. The workflow classifies intent first.
   - If login is needed (cancel/reschedule) → login panel appears.
3. User enters:  username = patient name without spaces (e.g. AlexMorgan)
                 password = 123 (same for everyone)
4. On success the workflow re-runs with [Patient: name] prepended.
   - If required info is missing → NEED_INFO prompt appears above the input box.
   - If info is complete → HITL review or direct response.
   Patient profile panel shows name, phone, and full active-appointment table.
5. Logged-in state persists for the session tab.  Logout button clears state.

Prep-instruction and general-question requests are answered immediately
without requiring login.
"""

import re as _re_dt
import shutil
import traceback
import uuid
from datetime import date as _date_cls, datetime, timedelta as _timedelta
from io import StringIO
from pathlib import Path
import sys

import gradio as gr
from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()

from src.state import initial_state
from src.workflow import build_workflow
from src.tools.appointment_tools import set_active_file

# ---------------------------------------------------------------------------
# Session database  (master is never modified; session resets on each launch)
# ---------------------------------------------------------------------------
_MASTER_PATH  = Path(__file__).parent / "data" / "appointments.json"
_SESSION_PATH = Path(__file__).parent / "data" / "appointments_session.json"

shutil.copy(_MASTER_PATH, _SESSION_PATH)
set_active_file(_SESSION_PATH)

# ---------------------------------------------------------------------------
# In-memory run registry  (maps thread_id → workflow + last_state)
# ---------------------------------------------------------------------------
_registry: dict = {}


# ---------------------------------------------------------------------------
# Log-capturing helper
# ---------------------------------------------------------------------------

class _Capture:
    """Redirect stdout prints to a string buffer during workflow execution."""
    def __init__(self):
        self._buf = StringIO()
        self._old = None

    def __enter__(self):
        self._old = sys.stdout
        sys.stdout = self._buf
        return self

    def __exit__(self, *_):
        sys.stdout = self._old

    def value(self) -> str:
        return self._buf.getvalue()


# ---------------------------------------------------------------------------
# Credential & patient helpers
# ---------------------------------------------------------------------------

def _build_credentials() -> dict:
    """
    Return {username_lower: patient_name} from the session file.
    Username is the patient's full name with spaces removed, lowercased.
    e.g. "Alex Morgan" → "alexmorgan": "Alex Morgan"
    """
    import json
    with open(_SESSION_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return {
        apt["patient_name"].replace(" ", "").lower(): apt["patient_name"]
        for apt in data["appointments"]
    }


def _validate_login(username: str, password: str):
    """
    Validate login credentials.  Returns patient_name string on success,
    None on failure.
    """
    if password.strip() != "123":
        return None
    key = username.strip().lower().replace(" ", "")
    return _build_credentials().get(key)


def _patient_profile(patient_name: str) -> str:
    """
    Return a rich Markdown profile panel for the logged-in patient.
    Shows patient name, phone, and a full active-appointment table
    (item ID, procedure, date & time, doctor, location).
    Reads from session file so cancelled/rescheduled items are reflected live.
    """
    import json
    if not patient_name:
        return ""

    with open(_SESSION_PATH, encoding="utf-8") as f:
        data = json.load(f)

    apts = [a for a in data["appointments"]
            if patient_name.lower() in a["patient_name"].lower()]
    if not apts:
        return f"_No appointments found for {patient_name}._"

    rec = apts[0]   # primary record for basic patient info
    rows = []
    for apt in apts:
        if apt.get("status") == "cancelled":
            continue
        for item in apt.get("items", []):
            if item.get("status") == "cancelled":
                continue
            datetime_display = _fmt_appointment_dt(
                str(item.get("date", apt["date"])),
                str(item.get("time", "")),
            )
            rows.append(
                f"| `{item['item_id']}` | **{item['type']}** "
                f"| {datetime_display} "
                f"| {item['doctor']} "
                f"| {item['location']} |"
            )

    if not rows:
        active_block = "_No active appointments._"
    else:
        header = (
            "| Item ID | Procedure | Date & Time | Doctor | Location |\n"
            "|---------|-----------|-------------|--------|----------|"
        )
        active_block = header + "\n" + "\n".join(rows)

    return (
        f"### 👤 {rec['patient_name']}\n"
        f"📞 {rec['patient_phone']}\n\n"
        f"**Active Appointments**\n\n"
        f"{active_block}"
    )


def _fmt_appointment_dt(date_str: str, time_str: str) -> str:
    """
    Normalise a stored appointment date + time to a single consistent display string.

    Target format : "Apr 15, 2026 · 9:00 AM"
    Fallback      : original strings joined with ' · ' if parsing fails

    Handles:
      - ISO dates       "2026-04-15"
      - Long/short name "March 15, 2026" / "Mar 15, 2026"
      - No-year dates   "April 15"  (year inferred as current year)
      - Embedded time   "2026-04-15 9:00am"  (time extracted from date_str)
      - Relative dates  "next Tuesday"  (returned as-is, cannot parse)
    """
    # Extract time embedded inside date_str (e.g. "2026-04-15 9:00am")
    tm = _re_dt.search(
        r'(\d{1,2}:\d{2}\s*(?:am|pm)|\b\d{1,2}\s*(?:am|pm)\b)',
        date_str, _re_dt.IGNORECASE,
    )
    if tm:
        if not time_str:
            time_str = tm.group(1).strip()
        date_str = date_str[:tm.start()].strip().rstrip(',').strip()

    # Parse date — year-bearing formats first, then inject current year for no-year formats
    date_obj = None
    cur_year = datetime.now().year
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            date_obj = datetime.strptime(date_str.strip(), fmt)
            break
        except ValueError:
            pass
    if date_obj is None:
        for fmt in ("%B %d", "%b %d", "%m/%d"):
            try:
                d = datetime.strptime(f"{date_str.strip()} {cur_year}", fmt + " %Y")
                date_obj = d
                break
            except ValueError:
                pass

    # Parse time
    time_obj = None
    if time_str:
        for fmt in ("%I:%M %p", "%I:%M%p", "%I %p", "%I%p", "%H:%M"):
            try:
                time_obj = datetime.strptime(time_str.strip().upper(), fmt)
                break
            except ValueError:
                pass

    # Format — platform-safe (avoid %-d / %#d)
    if date_obj:
        date_display = f"{date_obj.strftime('%b')} {date_obj.day}, {date_obj.year}"
    else:
        date_display = date_str  # unparseable (e.g. "next Tuesday") — keep as-is

    if time_obj:
        h = time_obj.hour % 12 or 12
        time_display = f"{h}:{time_obj.strftime('%M')} {'AM' if time_obj.hour < 12 else 'PM'}"
    elif time_str:
        time_display = time_str  # unparseable time — keep as-is
    else:
        time_display = ""

    return f"{date_display} · {time_display}" if time_display else date_display


def _split_date_time(raw: str) -> "tuple[str, str | None]":
    """
    Split a combined date-time string into (date_part, time_part).

    Examples
    --------
    "2026-04-15T11:00:00" → ("2026-04-15", "11:00 AM")
    "2026-04-15 9:00am"   → ("2026-04-15", "9:00 AM")
    "April 15 at 2pm"     → ("April 15 at", "2:00 PM")   ← trailing words stripped
    "April 15"            → ("April 15", None)
    """
    # Handle ISO datetime "YYYY-MM-DDTHH:MM[:SS]" (LLM sometimes outputs this)
    iso_m = _re_dt.match(r'^(\d{4}-\d{2}-\d{2})[T ](\d{1,2}):(\d{2})(?::\d{2})?$', raw.strip())
    if iso_m:
        date_part = iso_m.group(1)
        h, mn = int(iso_m.group(2)), int(iso_m.group(3))
        period = "PM" if h >= 12 else "AM"
        h12 = h % 12 or 12
        return date_part, f"{h12}:{mn:02d} {period}"

    m = _re_dt.search(
        r'(\d{1,2}:\d{2}\s*(?:am|pm)|\b\d{1,2}\s*(?:am|pm)\b)',
        raw, _re_dt.IGNORECASE,
    )
    if not m:
        return raw, None
    time_raw  = m.group(1).strip()
    date_part = _re_dt.sub(r',?\s+at\s*$', '', raw[:m.start()].strip(), count=1).strip() or raw
    # Normalise: "9:00am" → "9:00 AM",  "2pm" → "2:00 PM"
    time_norm = _re_dt.sub(
        r'\s*(am|pm)$',
        lambda x: ' ' + x.group(1).upper(),
        time_raw,
        flags=_re_dt.IGNORECASE,
    )
    if ':' not in time_norm:
        time_norm = time_norm.replace(' AM', ':00 AM').replace(' PM', ':00 PM')
    return date_part, time_norm


# ---------------------------------------------------------------------------
# Date extraction helper
# ---------------------------------------------------------------------------

_MONTH_ABBR_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4,
    "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

def _extract_confirmed_date(text: str) -> str:
    """
    Extract the first date (+ optional time) mentioned in free-form staff text.
    Returns a string suitable for ``action_result["new_date"]``, or ``""`` if
    no date is found.

    Examples
    --------
    "we only available at April 24 10:00Am"     → "2026-04-24 10:00Am"
    "confirmed: 2026-04-24 at 10:00 AM"         → "2026-04-24 10:00 AM"
    "April 24"                                  → "2026-04-24"
    """
    if not text:
        return ""
    # 1. ISO date YYYY-MM-DD [optional time]
    m = _re_dt.search(
        r'\b(\d{4}-\d{2}-\d{2})'
        r'(?:[\s,Tt]+(\d{1,2}:\d{2}\s*(?:am|pm)?))?\b',
        text, _re_dt.IGNORECASE,
    )
    if m:
        return (m.group(1) + (" " + m.group(2) if m.group(2) else "")).strip()

    # 2. "Month Day [Year] [at] [time]" — e.g. "April 24 10:00Am" or "April 24"
    m = _re_dt.search(
        r'\b(January|February|March|April|May|June|July|August|September|'
        r'October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)'
        r'\s+(\d{1,2})'
        r'(?:\s*,?\s*(\d{4}))?'
        r'(?:\s+(?:at\s+)?(\d{1,2}(?::\d{2})?\s*(?:am|pm)))?\b',
        text, _re_dt.IGNORECASE,
    )
    if m:
        month_num = _MONTH_ABBR_MAP.get(m.group(1).lower(), 0)
        day       = int(m.group(2))
        year      = int(m.group(3)) if m.group(3) else _date_cls.today().year
        if 1 <= month_num <= 12 and 1 <= day <= 31:
            iso = f"{year}-{month_num:02d}-{day:02d}"
            time_str = m.group(4) or ""
            return (iso + (" " + time_str if time_str else "")).strip()
    return ""


# ---------------------------------------------------------------------------
# Workflow helpers
# ---------------------------------------------------------------------------

def _run_first_pass(message: str, patient_name: str = "") -> tuple[str, str, str, bool, str]:
    """
    Execute the workflow until it either completes or hits the HITL interrupt.

    Returns
    -------
    run_id       : str
    trace_log    : str   – captured stdout from all nodes
    draft        : str   – draft response (empty if no HITL needed)
    needs_hitl   : bool
    direct_resp  : str   – final response if no HITL
    """
    run_id    = f"run_{uuid.uuid4().hex[:8]}"
    timestamp = datetime.now().isoformat(timespec="seconds")

    full_message = f"[Patient: {patient_name}] {message}" if patient_name else message

    wf     = build_workflow()
    config = {"configurable": {"thread_id": run_id}}
    s0     = initial_state(run_id, timestamp, full_message)

    with _Capture() as cap:
        last = {}
        for snap in wf.stream(s0, config, stream_mode="values"):
            last = snap

    gstate = wf.get_state(config)
    _registry[run_id] = {"wf": wf, "config": config, "last": last}

    trace = cap.value()
    route = " → ".join(last.get("route_path", []))
    needs_hitl = bool(gstate.next)
    display_status = "PENDING_REVIEW" if needs_hitl else (last.get("status") or "?")

    identity_ok = last.get("identity_verified", True)
    identity_str = "verified ✓" if identity_ok else ((last.get("status") or "FAILED") + " ✗")

    trace_display = (
        f"Run ID    : {run_id}\n"
        f"Timestamp : {timestamp}\n"
        f"Status    : {display_status}\n"
        f"Intent    : {last.get('intent', '?')}\n"
        f"Identity  : {identity_str}\n"
        f"PII       : {'detected – masked' if last.get('pii_detected') else 'none detected'}\n"
        f"Route     : {route}\n"
        f"\n── Node logs ──────────────────────────────\n"
        f"{trace}"
    )
    draft       = last.get("draft_response", "") if needs_hitl else ""
    direct_resp = last.get("final_response", "") if not needs_hitl else ""

    return run_id, trace_display, draft, needs_hitl, direct_resp


def _resume(run_id: str, action: str, edited: str) -> tuple[str, str]:
    """Resume a paused workflow after human review."""
    entry = _registry.get(run_id)
    if not entry:
        return "ERROR: run not found in registry.", ""

    wf, config = entry["wf"], entry["config"]
    decision = {"action": action}
    if action == "edit" and edited.strip():
        decision["edited_response"] = edited.strip()
    elif action == "approve" and entry.get("last", {}).get("draft_regenerated"):
        # The reviewer regenerated the draft via key info; the MemorySaver
        # checkpoint still holds the original draft_response.  Forward the
        # regenerated version as an edited approval so human_review_node
        # uses it instead of the stale checkpoint value.
        regenerated = entry["last"].get("draft_response", "")
        if regenerated:
            decision = {"action": "edit", "edited_response": regenerated}

    with _Capture() as cap:
        last = {}
        for snap in wf.stream(Command(resume=decision), config, stream_mode="values"):
            last = snap

    _registry[run_id]["last"] = last
    route = " → ".join(last.get("route_path", []))
    trace_update = (
        f"\n── HITL Resume ────────────────────────────\n"
        f"Action    : {action.upper()}\n"
        f"Status    : {last.get('status', '?')}\n"
        f"Route     : {route}\n"
        f"{cap.value()}"
    )
    return trace_update, last.get("final_response", "")


def _compute_available_dates(notes: str, ref_date: _date_cls) -> list:
    """
    Parse day-of-week mentions from staff notes and return specific upcoming
    dates for those days (next 5 occurrences per mentioned day, starting tomorrow).

    E.g. notes = "Available Monday and Friday next month"
         → [2026-03-02 (Mon), 2026-03-06 (Fri), 2026-03-09 (Mon), ...]
    """
    DAY_NAMES = {
        "monday": 0, "tuesday": 1, "wednesday": 2,
        "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
    }
    notes_lower = notes.lower()
    target_days = [num for name, num in DAY_NAMES.items() if name in notes_lower]
    if not target_days:
        return []

    slots: list = []
    start = ref_date + _timedelta(days=1)       # never suggest today itself
    for day_num in target_days:
        current = start
        for _ in range(5):
            days_ahead = (day_num - current.weekday()) % 7
            if days_ahead == 0:
                days_ahead = 7
            next_dt = current + _timedelta(days=days_ahead)
            slots.append(next_dt)
            current = next_dt + _timedelta(days=1)

    return sorted(set(slots))


def _regenerate_draft(run_id: str, key_info: str) -> "tuple[str, str]":
    """
    Call the LLM to produce a new email draft using the full appointment context
    plus key information entered by the reviewer (treated as hard constraints).
    Updates the registry so a subsequent Approve uses the regenerated draft.
    """
    key_info = (key_info or "").strip()
    entry = _registry.get(run_id, {})
    if not entry:
        return "", ""

    last          = entry.get("last", {})
    original      = last.get("draft_response", "")
    patient_name  = (last.get("patient_name") or "the patient")
    intent        = last.get("intent", "")
    user_message  = last.get("user_message", "")
    action_result = last.get("action_result") or {}

    if not key_info:
        return original, ""

    from langchain_core.messages import HumanMessage, SystemMessage
    from src.middleware.fallback import ModelFallbackMiddleware

    # Build a structured appointment context block from action_result
    apt_context_lines = []
    if action_result.get("success"):
        scope = action_result.get("scope", "")
        if scope == "single_item":
            apt_context_lines += [
                f"  Appointment ID : {action_result.get('appointment_id', '')}",
                f"  Item ID        : {action_result.get('item_id', '')}",
                f"  Procedure      : {action_result.get('appointment_type', '')}",
                f"  Description    : {action_result.get('description', '')}",
                f"  Original date  : {action_result.get('old_date', '')} at {action_result.get('old_time', '')}",
                f"  Proposed date  : {action_result.get('new_date', '')}",
                f"  Doctor         : {action_result.get('doctor', '')}",
                f"  Location       : {action_result.get('location', '')}",
            ]
        elif scope == "whole_appointment":
            apt_context_lines += [
                f"  Appointment ID : {action_result.get('appointment_id', '')}",
                f"  Items          : {action_result.get('items_summary', '')}",
                f"  Original date  : {action_result.get('old_date', '')}",
                f"  Proposed date  : {action_result.get('new_date', '')}",
            ]
        elif intent == "cancel":
            # cancel result (single_item or whole_appointment already handled above)
            apt_context_lines += [
                f"  Appointment ID : {action_result.get('appointment_id', '')}",
                f"  Date           : {action_result.get('date', '')}",
                f"  Time           : {action_result.get('time', '')}",
                f"  Doctor         : {action_result.get('doctor', '')}",
            ]
    apt_context = "\n".join(apt_context_lines) if apt_context_lines else "  (not available)"

    # ── Slot validation ────────────────────────────────────────────────────
    # If staff mentions specific days of week, calculate concrete dates and
    # check whether the patient's requested date falls on an available day.
    today = _date_cls.today()
    available_slots = _compute_available_dates(key_info, today)

    slot_context = ""
    if available_slots:
        slots_str = "\n    ".join(d.strftime("%Y-%m-%d (%A)") for d in available_slots)
        slot_context = f"\nAVAILABLE SLOT DATES (computed from staff notes):\n    {slots_str}"

        # Try to parse the patient's preferred_date for day-of-week validation
        preferred_raw = (last.get("preferred_date") or "").strip()
        patient_date = None
        for fmt in ("%Y-%m-%d", "%Y.%m.%d", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y"):
            try:
                patient_date = datetime.strptime(preferred_raw, fmt).date()
                break
            except ValueError:
                pass

        avail_weekdays = {d.weekday() for d in available_slots}   # set of int
        if patient_date:
            if patient_date.weekday() in avail_weekdays:
                slot_context += (
                    f"\n\nVALIDATION: Patient's requested date "
                    f"{patient_date.strftime('%Y-%m-%d (%A)')} falls on an available day. "
                    f"Confirm this date in the email."
                )
            else:
                avail_day_names = sorted({d.strftime('%A') for d in available_slots})
                slot_context += (
                    f"\n\nVALIDATION: Patient's requested date "
                    f"{patient_date.strftime('%Y-%m-%d (%A)')} does NOT fall on an "
                    f"available day ({', '.join(avail_day_names)}). "
                    f"Do NOT confirm that date. Instead, offer the specific available "
                    f"dates listed above."
                )

    system = """\
You are a professional medical appointment coordinator at Halifax Medical Centre.
Your task is to write a warm, clear, and concise patient-facing email draft.

RULES — follow these exactly:
1. The "Staff Review Notes" below are AUTHORITATIVE HARD CONSTRAINTS.
   They represent the actual availability, policy, or decision made by staff.
   You MUST incorporate every piece of information in the notes into the email —
   do NOT override, omit, or contradict them.
2. If AVAILABLE SLOT DATES are provided, use those specific dates in the email
   (not vague day names). If VALIDATION says the patient's date is invalid,
   do NOT confirm it — offer the listed specific dates instead.
3. Use the Appointment Context to personalise the email (correct names, procedures).
4. Keep the email under 180 words.
5. Use a warm, professional tone appropriate for a medical centre.
6. Do NOT invent dates, doctors, or details not present in the notes or context.
"""

    human = (
        f"PATIENT'S ORIGINAL REQUEST:\n{user_message}\n\n"
        f"INTENT: {intent}\n\n"
        f"APPOINTMENT CONTEXT:\n{apt_context}\n\n"
        f"ORIGINAL AI DRAFT:\n{original}\n\n"
        f"STAFF REVIEW NOTES (hard constraints — incorporate verbatim):\n{key_info}"
        f"{slot_context}\n\n"
        f"Write a new polished patient email to {patient_name} that reflects "
        f"the Staff Review Notes exactly."
    )

    llm = ModelFallbackMiddleware()
    try:
        response = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
        new_draft = response.content.strip()
    except Exception:
        new_draft = original

    # Persist so Approve / Confirm-Edit uses the regenerated draft.
    # Also set a flag so _resume knows to forward the new draft to the
    # workflow (the MemorySaver checkpoint still holds the original draft).
    if new_draft:
        _registry[run_id]["last"]["draft_response"] = new_draft
        _registry[run_id]["last"]["draft_regenerated"] = True

        # If the staff entered a specific confirmed date in key_info, persist it
        # at the ENTRY level (not inside "last") so it survives the _resume()
        # call that overwrites "last" with the final checkpoint state.
        # _apply_to_session reads this key to use the staff-confirmed date.
        if action_result.get("success") and key_info:
            confirmed = _extract_confirmed_date(key_info)
            if confirmed:
                _registry[run_id]["confirmed_new_date"] = confirmed
                print(f"  [_regenerate_draft] Confirmed date extracted from key_info: {confirmed!r}")

    return new_draft, ""  # second value clears key_info_box


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

_CSS = """
#trace_box textarea { font-family: 'Courier New', monospace; font-size: 13px; }
#final_box textarea { font-size: 15px; line-height: 1.6; }
#draft_box textarea { font-size: 14px; background: #fffbf0; }
#need_info_box { background: #f0f7ff; border-left: 4px solid #3b82f6;
                 border-radius: 6px; padding: 12px 16px; margin-bottom: 8px; }
#escalation_alert { background: #fff0f0; border-left: 4px solid #ef4444;
                    border-radius: 6px; padding: 12px 16px; margin-bottom: 8px; }
.status-badge { font-weight: bold; }
"""


def build_ui():
    with gr.Blocks(title="Appointment Assistance System — MBAN 5510") as demo:

        # ── Persistent state ──────────────────────────────────────────────
        run_id_state            = gr.State("")
        trace_state             = gr.State("")
        logged_in_patient_state = gr.State("")   # "" = not logged in
        pending_msg_state       = gr.State("")   # message stored while awaiting login
        patient_context_state   = gr.State("")   # accumulated health-conversation context

        # ── Header ────────────────────────────────────────────────────────
        gr.Markdown(
            """
            # 🏥 Appointment Assistance System
            **MBAN 5510 Final Project** | Middleware-Driven LangGraph Workflow with Human-in-the-Loop

            > Supports: **Reschedule** · **Cancel** · **Preparation Instructions** · **Escalation** · **General Q&A**
            """
        )

        with gr.Row():
            # ── LEFT COLUMN: Input + NEED_INFO + Login + Profile ───────────
            with gr.Column(scale=4):

                # Logged-in banner (hidden until login succeeds)
                logged_in_banner = gr.Markdown("", visible=False)

                gr.Markdown("### 📝 Your Request")

                # NEED_INFO inline prompt — shown above the input box when
                # the system needs more information from the patient.
                need_info_md = gr.Markdown(
                    "",
                    visible=False,
                    elem_id="need_info_box",
                )

                msg_input = gr.Textbox(
                    label="Enter your request",
                    placeholder='e.g. "Cancel my MRI" · "Reschedule APT-001 to April 5" · "What are your hours?"',
                    lines=3,
                )
                submit_btn = gr.Button("▶  Submit Request", variant="primary", size="lg")

                # Login panel — appears when LOGIN_REQUIRED is returned
                with gr.Group(visible=False) as login_panel:
                    gr.Markdown("### 🔐 Login Required")
                    gr.Markdown(
                        "To cancel or reschedule you must log in.\n\n"
                        "**Username:** your full name without spaces  \n"
                        "*(e.g. Alex Morgan → `AlexMorgan`)*\n\n"
                        "**Password:** `123`"
                    )
                    username_input = gr.Textbox(
                        label="Username",
                        placeholder="e.g. AlexMorgan",
                    )
                    password_input = gr.Textbox(
                        label="Password",
                        type="password",
                        placeholder="Password",
                    )
                    login_btn      = gr.Button("🔑  Log In", variant="primary")
                    login_error_md = gr.Markdown("")

                # Patient profile panel — shown after successful login
                with gr.Group(visible=False) as patient_profile_panel:
                    patient_profile_md = gr.Markdown("")
                    logout_btn = gr.Button("🚪  Log Out", variant="secondary", size="sm")

                gr.Markdown(
                    """
                    ---
                    **Status Legend**
                    | Status | Meaning |
                    |---|---|
                    | `READY` | Completed successfully |
                    | `NEED_INFO` | Missing required information |
                    | `ESCALATE` | Safety risk — directed to clinical staff |
                    | `LOGIN_REQUIRED` | Authentication needed |
                    """
                )

            # ── CENTRE COLUMN: Execution Trace ────────────────────────
            with gr.Column(scale=5):
                gr.Markdown("### 🔍 Execution Trace")
                trace_box = gr.Textbox(
                    label="Run log (route · middleware · nodes)",
                    lines=22,
                    max_lines=30,
                    interactive=False,
                    elem_id="trace_box",
                )

            # ── RIGHT COLUMN: HITL + Final Response ───────────────────
            with gr.Column(scale=5):
                gr.Markdown("### 👤 Human Review (HITL)")

                with gr.Group(visible=False) as hitl_panel:
                    escalation_alert_md = gr.Markdown(
                        "", visible=False, elem_id="escalation_alert"
                    )
                    gr.Markdown(
                        "**AI Draft generated.** Please review and approve or edit before sending."
                    )
                    draft_box = gr.Textbox(
                        label="AI Draft Response",
                        lines=8,
                        interactive=False,
                        elem_id="draft_box",
                    )
                    key_info_box = gr.Textbox(
                        label="Key info for regeneration (optional)",
                        placeholder='e.g. "Confirmed new date: April 5 at 3 PM · Dr. Smith · bring health card"',
                        lines=2,
                    )
                    regen_btn = gr.Button("🔄  Regenerate Draft from Key Info", variant="secondary", size="sm")
                    with gr.Row():
                        approve_btn = gr.Button("✅  Approve Draft", variant="primary")
                        edit_btn    = gr.Button("✏️  Edit Draft", variant="secondary")

                with gr.Group(visible=False) as edit_panel:
                    edited_box = gr.Textbox(
                        label="Your edited response",
                        lines=8,
                        placeholder="Type your revised response here…",
                    )
                    confirm_edit_btn = gr.Button("📤  Confirm Edit & Send", variant="primary")

                gr.Markdown("### 📨 Final Response")
                final_box = gr.Textbox(
                    label="Client-facing final response (post-review)",
                    lines=10,
                    interactive=False,
                    elem_id="final_box",
                )
                status_display = gr.Markdown("")

        # ── Event handlers ────────────────────────────────────────────────

        # Keywords that suggest an appointment-management request (not a health Q&A).
        # Used to decide whether to prepend the accumulated patient context.
        _APPT_KW = {
            "reschedule", "cancel", "appointment", "blood work", "blood test",
            "mri", "ct scan", "ultrasound", "prep", "preparation", "postpone",
            # Procedure names also treated as appointment-related so they are not
            # accidentally accumulated into the health conversation context.
            "echocardiogram", "colonoscopy", "mammogram", "x-ray", "xray",
        }

        def on_submit(message: str, logged_in_patient: str, patient_context: str):
            """First pass: run workflow until interrupt or completion."""
            patient_context = (patient_context or "").strip()

            if not message.strip():
                return (
                    gr.update(), gr.update(),
                    "Please enter a message.",
                    gr.update(visible=False), gr.update(),
                    gr.update(visible=False), gr.update(visible=False),
                    "", "", "",
                    gr.update(value="", visible=False),   # need_info_md
                    gr.update(value="", visible=False),   # escalation_alert_md
                    patient_context,                       # patient_context_state unchanged
                )

            # Prepend accumulated health context when the message looks like a
            # health question (not an appointment-management request).
            msg_lower = message.lower()
            is_appt_msg = any(kw in msg_lower for kw in _APPT_KW)
            enriched_message = (
                message if (is_appt_msg or not patient_context)
                else f"[Patient conversation context: {patient_context}]\n{message}"
            )

            try:
                run_id, trace, draft, needs_hitl, direct_resp = _run_first_pass(
                    enriched_message, patient_name=logged_in_patient
                )
            except Exception as _exc:
                print(f"  [on_submit] Unhandled exception: {_exc}")
                print(traceback.format_exc())
                err_msg = (
                    "⚠️ **Something went wrong while processing your request.**\n\n"
                    "This may be a temporary network issue. Please try again in a moment.\n\n"
                    "If the problem persists, contact us at (902) 555-0000 or "
                    "scheduling@halifaxmedical.example.com."
                )
                return (
                    "", "", "",
                    gr.update(visible=False), "",
                    gr.update(visible=False), gr.update(visible=False),
                    "", "", "⚠️ **Error**",
                    gr.update(value=err_msg, visible=True),
                    gr.update(value="", visible=False),
                    patient_context,                       # patient_context_state unchanged
                )

            last   = _registry.get(run_id, {}).get("last", {})
            status = last.get("status", "")
            intent = last.get("intent", "")

            if status == "LOGIN_REQUIRED":
                return (
                    run_id, trace,
                    "",                              # trace_box hidden until after login
                    gr.update(visible=True),         # login_panel
                    message,                         # pending_msg_state (original message)
                    gr.update(visible=False),        # hitl_panel
                    gr.update(visible=False),        # edit_panel
                    "", "",
                    "🔐 **Login required to cancel or reschedule.**",
                    gr.update(value="", visible=False),   # need_info_md
                    gr.update(value="", visible=False),   # escalation_alert_md
                    patient_context,                       # patient_context_state unchanged
                )

            if needs_hitl and status == "ESCALATE":
                patient_msg = last.get("final_response", "")
                alert_text = (
                    "🚨 **PATIENT IN DANGER — IMMEDIATE ACTION REQUIRED**\n\n"
                    "The automated safety response has been sent to the patient. "
                    "Review the action checklist below and **Approve** to confirm that "
                    "emergency protocol has been initiated."
                )
                return (
                    run_id, trace, trace,
                    gr.update(visible=False),        # login_panel
                    "",                              # pending_msg_state
                    gr.update(visible=True),         # hitl_panel
                    gr.update(visible=False),        # edit_panel
                    draft, "",
                    "🚨 **ESCALATION — Awaiting staff acknowledgement**",
                    gr.update(value=patient_msg, visible=True),
                    gr.update(value=alert_text, visible=True),
                    patient_context,                       # patient_context_state unchanged
                )

            if needs_hitl:
                return (
                    run_id, trace, trace,
                    gr.update(visible=False),        # login_panel
                    "",                              # pending_msg_state
                    gr.update(visible=True),         # hitl_panel
                    gr.update(visible=False),        # edit_panel
                    draft, "",
                    "⏳ **Waiting for human review…**",
                    gr.update(value="", visible=False),
                    gr.update(value="", visible=False),
                    patient_context,                       # patient_context_state unchanged
                )

            emoji = {"ESCALATE": "🚨", "NEED_INFO": "❓", "READY": "✅"}.get(status, "ℹ️")

            if status == "NEED_INFO":
                return (
                    run_id, trace, trace,
                    gr.update(visible=False),
                    "",
                    gr.update(visible=False),
                    gr.update(visible=False),
                    "", "",
                    "❓ **Status: NEED_INFO**",
                    gr.update(value=direct_resp, visible=True),
                    gr.update(value="", visible=False),
                    patient_context,                       # patient_context_state unchanged
                )

            if intent == "prep_instructions":
                return (
                    run_id, trace, trace,
                    gr.update(visible=False),
                    "",
                    gr.update(visible=False),
                    gr.update(visible=False),
                    "", "",
                    "ℹ️ **Preparation Instructions**",
                    gr.update(value=direct_resp, visible=True),
                    gr.update(value="", visible=False),
                    patient_context,                       # patient_context_state unchanged
                )

            if intent == "unknown":
                # General Q&A — accumulate this message into patient context
                # (capped at 500 chars so it stays manageable across the session).
                # Only accumulate pure health messages; skip messages that reference
                # appointment procedure names so they don't bleed into subsequent
                # health Q&A responses.
                if not is_appt_msg:
                    new_context = (patient_context + " | " + message).strip(" |")
                    new_context = new_context[-500:]
                else:
                    new_context = patient_context
                return (
                    run_id, trace, trace,
                    gr.update(visible=False),
                    "",
                    gr.update(visible=False),
                    gr.update(visible=False),
                    "", "",
                    "ℹ️ **General Q&A**",
                    gr.update(value=direct_resp, visible=True),
                    gr.update(value="", visible=False),
                    new_context,                           # patient_context_state updated
                )

            return (
                run_id, trace, trace,
                gr.update(visible=False),
                "",
                gr.update(visible=False),
                gr.update(visible=False),
                "", direct_resp,
                f"{emoji} **Status: {status}**",
                gr.update(value="", visible=False),
                gr.update(value="", visible=False),
                patient_context,                           # patient_context_state unchanged
            )

        def on_login(username: str, password: str,
                     pending_msg: str, run_id: str, trace: str,
                     logged_in_patient: str):
            """Validate credentials then re-run the workflow with the patient prefix."""
            patient_name = _validate_login(username, password)

            if not patient_name:
                return (
                    logged_in_patient, run_id, trace,
                    gr.update(visible=True),   # login_panel stays open
                    gr.update(value="❌ Invalid credentials. "
                                    "Try your name without spaces (e.g. AlexMorgan) "
                                    "and password 123."),
                    gr.update(visible=False),  # logged_in_banner
                    gr.update(visible=False),  # patient_profile_panel
                    gr.update(),               # patient_profile_md
                    trace,                     # trace_box
                    gr.update(visible=False), gr.update(visible=False),
                    "", "",
                    "🔐 **Login failed — please try again.**",
                    gr.update(value="", visible=False),   # need_info_md
                    gr.update(value="", visible=False),   # escalation_alert_md
                )

            # Valid — re-run workflow with patient prefix
            run_id2, trace2, draft, needs_hitl, direct_resp = _run_first_pass(
                pending_msg, patient_name=patient_name
            )
            status  = _registry.get(run_id2, {}).get("last", {}).get("status", "")
            profile = _patient_profile(patient_name)
            banner  = f"✅ Logged in as: **{patient_name}**"

            if needs_hitl:
                return (
                    patient_name, run_id2, trace2,
                    gr.update(visible=False),                       # login_panel
                    gr.update(value=""),                            # login_error_md
                    gr.update(value=banner, visible=True),          # logged_in_banner
                    gr.update(visible=True),                        # patient_profile_panel
                    gr.update(value=profile),                       # patient_profile_md
                    trace2,                                         # trace_box
                    gr.update(visible=True), gr.update(visible=False),
                    draft, "",
                    "⏳ **Waiting for human review…**",
                    gr.update(value="", visible=False),             # need_info_md
                    gr.update(value="", visible=False),             # escalation_alert_md
                )

            emoji = {"ESCALATE": "🚨", "NEED_INFO": "❓", "READY": "✅"}.get(status, "ℹ️")

            if status == "NEED_INFO":
                # Show the NEED_INFO prompt inline above the input box
                return (
                    patient_name, run_id2, trace2,
                    gr.update(visible=False),
                    gr.update(value=""),
                    gr.update(value=banner, visible=True),
                    gr.update(visible=True),
                    gr.update(value=profile),
                    trace2,
                    gr.update(visible=False), gr.update(visible=False),
                    "", "",                                         # draft_box, final_box empty
                    f"❓ **Status: NEED_INFO**",
                    gr.update(value=direct_resp, visible=True),    # need_info_md shown
                    gr.update(value="", visible=False),            # escalation_alert_md
                )

            return (
                patient_name, run_id2, trace2,
                gr.update(visible=False),
                gr.update(value=""),
                gr.update(value=banner, visible=True),
                gr.update(visible=True),
                gr.update(value=profile),
                trace2,
                gr.update(visible=False), gr.update(visible=False),
                "", direct_resp,
                f"{emoji} **Status: {status}**",
                gr.update(value="", visible=False),                # need_info_md hidden
                gr.update(value="", visible=False),                # escalation_alert_md
            )

        def on_logout():
            """Clear all session state and return to the fresh logged-out view."""
            return (
                "",                                   # logged_in_patient_state
                "",                                   # pending_msg_state
                "",                                   # run_id_state
                "",                                   # trace_state
                gr.update(value="", visible=False),   # logged_in_banner
                gr.update(visible=False),             # patient_profile_panel
                gr.update(visible=False),             # login_panel
                gr.update(value=""),                  # login_error_md
                "",                                   # trace_box
                gr.update(visible=False),             # hitl_panel
                gr.update(visible=False),             # edit_panel
                "",                                   # draft_box
                "",                                   # final_box
                "",                                   # status_display
                gr.update(value="", visible=False),   # need_info_md
                gr.update(value="", visible=False),   # escalation_alert_md
                "",                                   # patient_context_state
            )

        def on_approve(run_id: str, trace: str, logged_in_patient: str):
            # Read status BEFORE _resume overwrites registry["last"] with finalize state
            is_escalation = _registry.get(run_id, {}).get("last", {}).get("status") == "ESCALATE"
            trace_update, final = _resume(run_id, "approve", "")
            full_trace = trace + trace_update
            _apply_to_session(run_id)
            profile = _patient_profile(logged_in_patient)
            status_msg = ("🚨 **Status: ESCALATE** — Emergency protocol acknowledged."
                          if is_escalation else
                          "✅ **Status: READY** — Draft approved.")
            # For cancel/reschedule: show the confirmed response in the patient panel
            patient_panel = (gr.update()   # escalation: keep existing patient message
                             if is_escalation else
                             gr.update(value=final, visible=True))
            return (
                full_trace, full_trace,
                gr.update(visible=False), gr.update(visible=False),
                "", final,
                status_msg,
                gr.update(value=profile),                # patient_profile_md
                gr.update(value="", visible=False),      # escalation_alert_md (clear)
                patient_panel,                           # need_info_md
            )

        def on_edit_click():
            return gr.update(visible=True)

        def on_confirm_edit(run_id: str, trace: str, edited: str, logged_in_patient: str):
            # Read status BEFORE _resume overwrites registry["last"] with finalize state
            is_escalation = _registry.get(run_id, {}).get("last", {}).get("status") == "ESCALATE"
            trace_update, final = _resume(run_id, "edit", edited)
            full_trace = trace + trace_update
            _apply_to_session(run_id)
            profile = _patient_profile(logged_in_patient)
            status_msg = ("🚨 **Status: ESCALATE** — Emergency record updated and acknowledged."
                          if is_escalation else
                          "✅ **Status: READY** — Edited response sent.")
            # For cancel/reschedule: show the edited response in the patient panel
            patient_panel = (gr.update()   # escalation: keep existing patient message
                             if is_escalation else
                             gr.update(value=final, visible=True))
            return (
                full_trace, full_trace,
                gr.update(visible=False), gr.update(visible=False),
                "", final,
                status_msg,
                gr.update(value=profile),                # patient_profile_md
                gr.update(value="", visible=False),      # escalation_alert_md (clear)
                patient_panel,                           # need_info_md
            )

        def _apply_to_session(run_id: str) -> None:
            """Persist cancel/reschedule to the session file after HITL approval."""
            from src.tools.appointment_tools import _load, _save
            entry = _registry.get(run_id, {})
            last  = entry.get("last", {})
            intent        = last.get("intent")
            action_result = last.get("action_result") or {}
            if not action_result.get("success"):
                return

            scope   = action_result.get("scope")
            apt_id  = action_result.get("appointment_id")
            item_id = action_result.get("item_id")
            data    = _load()

            if intent == "cancel":
                for apt in data["appointments"]:
                    if apt["id"] != apt_id:
                        continue
                    if scope == "single_item" and item_id:
                        apt["items"] = [it for it in apt.get("items", [])
                                        if it["item_id"] != item_id]
                        if not apt["items"]:
                            apt["status"] = "cancelled"
                    else:
                        apt["status"] = "cancelled"
                        apt["items"] = []
                    break

            elif intent == "reschedule":
                # Prefer staff-confirmed date (set by _regenerate_draft) over
                # the originally computed estimate stored in action_result.
                new_date = (
                    entry.get("confirmed_new_date")
                    or str(action_result.get("new_date", ""))
                ).strip()
                if new_date and new_date.lower() not in ("", "a date of your choice"):
                    date_part, time_part = _split_date_time(new_date)
                    for apt in data["appointments"]:
                        if apt["id"] != apt_id:
                            continue
                        if scope == "single_item" and item_id:
                            for it in apt.get("items", []):
                                if it["item_id"] == item_id:
                                    it["date"] = date_part
                                    if time_part:
                                        it["time"] = time_part
                                    break
                        else:
                            apt["date"] = date_part
                            for it in apt.get("items", []):
                                it["date"] = date_part
                                if time_part:
                                    it["time"] = time_part
                        break

            _save(data)

        # ── Wire events ───────────────────────────────────────────────────

        _submit_outputs = [
            run_id_state, trace_state, trace_box,
            login_panel, pending_msg_state,
            hitl_panel, edit_panel,
            draft_box, final_box, status_display,
            need_info_md, escalation_alert_md,
            patient_context_state,
        ]

        submit_btn.click(
            fn=on_submit,
            inputs=[msg_input, logged_in_patient_state, patient_context_state],
            outputs=_submit_outputs,
        )
        msg_input.submit(
            fn=on_submit,
            inputs=[msg_input, logged_in_patient_state, patient_context_state],
            outputs=_submit_outputs,
        )

        _login_outputs = [
            logged_in_patient_state, run_id_state, trace_state,
            login_panel, login_error_md,
            logged_in_banner, patient_profile_panel, patient_profile_md,
            trace_box,
            hitl_panel, edit_panel,
            draft_box, final_box, status_display,
            need_info_md, escalation_alert_md,
        ]

        login_btn.click(
            fn=on_login,
            inputs=[username_input, password_input,
                    pending_msg_state, run_id_state, trace_state,
                    logged_in_patient_state],
            outputs=_login_outputs,
        )
        password_input.submit(
            fn=on_login,
            inputs=[username_input, password_input,
                    pending_msg_state, run_id_state, trace_state,
                    logged_in_patient_state],
            outputs=_login_outputs,
        )

        logout_btn.click(
            fn=on_logout,
            inputs=[],
            outputs=[
                logged_in_patient_state, pending_msg_state,
                run_id_state, trace_state,
                logged_in_banner, patient_profile_panel, login_panel, login_error_md,
                trace_box, hitl_panel, edit_panel,
                draft_box, final_box, status_display,
                need_info_md, escalation_alert_md,
                patient_context_state,
            ],
        )

        _hitl_outputs = [
            trace_state, trace_box,
            hitl_panel, edit_panel,
            draft_box, final_box, status_display,
            patient_profile_md, escalation_alert_md, need_info_md,
        ]

        approve_btn.click(
            fn=on_approve,
            inputs=[run_id_state, trace_state, logged_in_patient_state],
            outputs=_hitl_outputs,
        )

        regen_btn.click(
            fn=_regenerate_draft,
            inputs=[run_id_state, key_info_box],
            outputs=[draft_box, key_info_box],
        )

        edit_btn.click(
            fn=on_edit_click,
            inputs=[],
            outputs=[edit_panel],
        )

        confirm_edit_btn.click(
            fn=on_confirm_edit,
            inputs=[run_id_state, trace_state, edited_box, logged_in_patient_state],
            outputs=_hitl_outputs,
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Starting Appointment Assistance System Web UI…")
    print("Open: http://127.0.0.1:7860\n")
    ui = build_ui()
    ui.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(primary_hue="blue"),
        css=_CSS,
    )
