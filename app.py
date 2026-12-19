"""IEEE EventOps Agent — Executive Mission Control (Streamlit UI).

Wires directly to ``IEEEEventOpsAgent`` (local Ollama ``qwen3.5:4b``) and
``tools/workspace_tools.py``. Highlights:

* IEEE Metrics Snapshot that fills in live when ``analyze_event_feedback`` returns
* Agent Execution Timeline: Plan -> Tool Call -> Tool Result -> Human Gate, with timings
* Human-in-the-loop cards where the drafted email can be edited before approval
* Branch Profile sidebar so any IEEE unit can customize every artifact (no code edits)
"""

from __future__ import annotations

import html
import inspect
import json
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from agent import IEEEEventOpsAgent
from tools.workspace_tools import (
    CREDENTIALS_PATH,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    host_label,
    load_saved_branch_profile,
    read_feedback_csv,
    resolve_project_path,
    sanitize_branch_profile,
    save_branch_profile,
    send_approved_draft,
)

DEFAULT_FEEDBACK_CSV = "data/sample_feedback.csv"
UPLOADED_FEEDBACK_CSV = "outputs/_uploaded_feedback.csv"
DEMO_LABEL = "Demo / Sandbox Mode"
LIVE_LABEL = "Live Google Workspace Mode"
FINAL_STATUSES = {
    "APPROVED_AND_SENT_SIMULATED",
    "APPROVED_AND_SENT_LIVE",
    "DISCARDED",
}

st.set_page_config(
    page_title="IEEE EventOps Agent",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _ver(text: str) -> tuple[int, int]:
    nums = []
    for part in text.split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits or 0))
    return (nums + [0, 0])[0], (nums + [0, 0])[1]


_ST_VERSION = _ver(st.__version__)


def _full(fn: Any) -> dict[str, Any]:
    """Full-width kwargs that work on both old and new Streamlit releases."""
    if _ST_VERSION >= (1, 50) and "width" in inspect.signature(fn).parameters:
        return {"width": "stretch"}
    return {"use_container_width": True}


def _esc(value: Any, limit: int | None = None) -> str:
    """HTML-escape, flatten newlines (blank lines would break markdown HTML blocks)."""
    text = " ".join(str(value if value is not None else "").split())
    if limit and len(text) > limit:
        text = text[: limit - 1] + "…"
    return html.escape(text)


def _wkey(raw: str) -> str:
    """Widget-key-safe version of an arbitrary draft id."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(raw))[:60]


def _fmt_ms(ms: Any) -> str:
    if ms is None:
        return ""
    ms = float(ms)
    if ms < 1:
        return "<1 ms"
    if ms < 1000:
        return f"{ms:.0f} ms"
    return f"{ms / 1000:.1f} s"


def _next_weekday(start: date, weekday: int) -> date:
    """Next occurrence of ``weekday`` (Mon=0) strictly after ``start``."""
    return start + timedelta(days=(weekday - start.weekday()) % 7 or 7)


def _tz_status(name: str) -> str:
    """'ok' | 'invalid' | 'unknown' (tzdata missing, e.g. fresh Windows installs)."""
    try:
        from zoneinfo import ZoneInfo

        try:
            ZoneInfo("UTC")
        except Exception:
            return "unknown"
        ZoneInfo(name)
        return "ok"
    except Exception:
        return "invalid"


def _society_phrase(society: str) -> str:
    return society if society.lower().startswith("ieee") else f"IEEE {society}"


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

_CSS = """
<style>
:root {
  --ieee-blue:#00629B; --ieee-blue-bright:#0088CE; --ieee-cyan:#38BDF8;
  --bg-main:#0A111E; --bg-card:#111C30; --bg-card-2:#0F1A2E;
  --border:#1E3454; --text:#F1F5F9; --muted:#94A3B8;
  --ok:#10B981; --warn:#F59E0B; --err:#EF4444;
}
.stApp { background: radial-gradient(circle at top right,#10233F 0%,#0A111E 55%); color:var(--text); }
.block-container { padding-top:1.1rem; max-width:1600px; }
#MainMenu, footer { visibility:hidden; }
section[data-testid="stSidebar"] { background:#0D1729; border-right:1px solid var(--border); }
.stButton > button, .stDownloadButton > button { border-radius:8px; font-weight:600; }
[data-testid="stExpander"] { border:1px solid var(--border); border-radius:10px; background:rgba(17,28,48,.55); }

.ieee-hero { background:linear-gradient(135deg,rgba(0,98,155,.30) 0%,rgba(17,28,48,.96) 70%);
  border:1px solid #1E4470; border-left:5px solid var(--ieee-blue); border-radius:12px;
  padding:1rem 1.35rem; margin-bottom:1rem; }
.ieee-title { font-size:1.7rem; font-weight:800; letter-spacing:-.02em; color:#fff; margin:0 0 .15rem 0; }
.ieee-subtitle { font-size:.92rem; color:#CBD5E1; margin:0 0 .7rem 0; }
.pill-row { display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; }
.pill { display:inline-flex; align-items:center; gap:.4rem; padding:.24rem .72rem; border-radius:999px;
  font-size:.78rem; font-weight:600; border:1px solid rgba(255,255,255,.14); background:rgba(15,23,42,.75); color:#E2E8F0; }
.pill-ok { border-color:rgba(16,185,129,.45); background:rgba(16,185,129,.14); color:#6EE7B7; }
.pill-err { border-color:rgba(239,68,68,.45); background:rgba(239,68,68,.14); color:#FCA5A5; }
.pill-blue { border-color:rgba(0,136,206,.55); background:rgba(0,98,155,.28); color:#BAE6FD; }
.pill-warn { border-color:rgba(245,158,11,.45); background:rgba(245,158,11,.14); color:#FCD34D; }

.ops-h { font-size:1.04rem; font-weight:700; color:#E2E8F0; border-bottom:2px solid var(--ieee-blue);
  padding-bottom:.35rem; margin:.2rem 0 .8rem 0; display:flex; justify-content:space-between; align-items:center; }
.count-pill { font-size:.72rem; font-weight:700; padding:.12rem .55rem; border-radius:999px;
  background:rgba(0,98,155,.35); color:#BAE6FD; border:1px solid rgba(0,136,206,.5); }
.count-pill.amber { background:rgba(245,158,11,.18); color:#FCD34D; border-color:rgba(245,158,11,.45); }

.brand { font-weight:800; font-size:1.05rem; color:#fff; margin-bottom:.1rem; }
.brand-sub { font-size:.74rem; color:var(--muted); margin-bottom:.7rem; }

.empty-card { background:var(--bg-card); border:1px dashed #2A4A75; border-radius:12px; padding:1.1rem 1.25rem; }
.empty-card h4 { margin:0 0 .5rem 0; color:#fff; font-size:1rem; }
.flow { display:flex; flex-wrap:wrap; gap:.4rem; align-items:center; margin:.4rem 0 .7rem 0; }
.flow span.step { background:rgba(0,98,155,.25); border:1px solid rgba(0,136,206,.5); color:#BAE6FD;
  border-radius:8px; padding:.22rem .6rem; font-size:.78rem; font-weight:600; }
.flow span.step.gate { background:rgba(245,158,11,.16); border-color:rgba(245,158,11,.5); color:#FCD34D; }
.flow span.arrow { color:var(--muted); }
.empty-card p { color:#CBD5E1; font-size:.86rem; margin:.2rem 0; }

/* ---- Metrics snapshot ---- */
.mc-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.6rem; margin-bottom:.8rem; }
.mc-card { background:var(--bg-card); border:1px solid var(--border); border-top:3px solid var(--ieee-blue-bright);
  border-radius:10px; padding:.65rem .8rem; }
.mc-label { font-size:.7rem; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); font-weight:700; }
.mc-value { font-size:1.55rem; font-weight:800; color:#fff; line-height:1.15; }
.mc-value small { font-size:.8rem; color:var(--muted); font-weight:600; }
.mc-sub { font-size:.74rem; color:#7DD3FC; }
.chart-card { background:var(--bg-card); border:1px solid var(--border); border-radius:10px; padding:.7rem .85rem; margin-bottom:.6rem; }
.chart-title { font-size:.78rem; font-weight:700; color:#E2E8F0; margin-bottom:.5rem; }
.split-bar { display:flex; height:26px; border-radius:7px; overflow:hidden; background:#0A111E; border:1px solid var(--border); }
.split-bar div { display:flex; align-items:center; justify-content:center; font-size:.72rem; font-weight:700; color:#fff; white-space:nowrap; }
.seg-ieee { background:linear-gradient(90deg,#00629B,#0088CE); }
.seg-guest { background:linear-gradient(90deg,#B45309,#F59E0B); color:#111827 !important; }
.legend { display:flex; gap:1rem; margin-top:.4rem; font-size:.74rem; color:#CBD5E1; }
.dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:.3rem; }
.hbar { display:grid; grid-template-columns:minmax(0,1.5fr) minmax(0,2fr) auto; gap:.5rem; align-items:center; margin:.28rem 0; font-size:.75rem; }
.hbar .name { color:#CBD5E1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.hbar .track { background:#0A111E; border:1px solid var(--border); border-radius:6px; height:12px; overflow:hidden; }
.hbar .fill { height:100%; background:linear-gradient(90deg,#00629B,#38BDF8); }
.hbar .fill.gold { background:linear-gradient(90deg,#B45309,#FBBF24); }
.hbar .val { color:#fff; font-weight:700; min-width:2.2rem; text-align:right; }

/* ---- Execution timeline ---- */
.tl-title { font-size:.95rem; font-weight:800; color:#fff; margin:.1rem 0 .5rem 0; }
.tl-summary { display:flex; flex-wrap:wrap; gap:.45rem; margin-bottom:.7rem; }
.tl { margin:.2rem 0 .4rem .5rem; }
.tl-item { position:relative; margin-left:15px; padding:0 0 .75rem 1.35rem; border-left:2px solid #1E3454; }
.tl-item:last-child { border-left-color:transparent; padding-bottom:.2rem; }
.tl-dot { position:absolute; left:-15px; top:2px; width:28px; height:28px; border-radius:50%;
  display:flex; align-items:center; justify-content:center; font-size:.9rem; background:#0F1A2E; border:2px solid #334155; }
.tl-card { background:var(--bg-card); border:1px solid var(--border); border-radius:10px; padding:.5rem .75rem; }
.tl-head { display:flex; align-items:center; gap:.5rem; }
.tl-kind { font-size:.66rem; font-weight:800; letter-spacing:.07em; padding:.1rem .45rem; border-radius:5px; }
.tl-step { font-size:.68rem; color:var(--muted); }
.tl-time { margin-left:auto; font-size:.72rem; font-weight:700; color:#E2E8F0; background:rgba(148,163,184,.14);
  border-radius:999px; padding:.08rem .55rem; white-space:nowrap; }
.tl-name { font-size:.92rem; font-weight:700; color:#fff; margin-top:.2rem; font-family:ui-monospace,Menlo,Consolas,monospace; }
.tl-sub { font-size:.78rem; color:#CBD5E1; margin-top:.15rem; line-height:1.45; }
.tl-sub code { background:rgba(148,163,184,.14); color:#BAE6FD; border-radius:4px; padding:.02rem .3rem; font-size:.72rem; }
.tl-note { font-size:.76rem; color:#94A3B8; font-style:italic; margin-top:.2rem; }
.tl-call .tl-dot { border-color:#0088CE; } .tl-call .tl-kind { background:rgba(0,136,206,.22); color:#7DD3FC; }
.tl-call .tl-card { border-left:4px solid #0088CE; }
.tl-result .tl-dot { border-color:#10B981; } .tl-result .tl-kind { background:rgba(16,185,129,.18); color:#6EE7B7; }
.tl-result .tl-card { border-left:4px solid #10B981; }
.tl-result.err .tl-dot { border-color:#EF4444; } .tl-result.err .tl-kind { background:rgba(239,68,68,.18); color:#FCA5A5; }
.tl-result.err .tl-card { border-left-color:#EF4444; }
.tl-gate .tl-dot { border-color:#F59E0B; background:rgba(245,158,11,.2); }
.tl-gate .tl-kind { background:rgba(245,158,11,.22); color:#FCD34D; }
.tl-gate .tl-card { border:1px solid rgba(245,158,11,.6); border-left:4px solid #F59E0B; background:rgba(245,158,11,.08); }
.tl-final .tl-dot { border-color:#38BDF8; } .tl-final .tl-kind { background:rgba(56,189,248,.18); color:#7DD3FC; }
.tl-final .tl-card { border-left:4px solid #38BDF8; }
.tl-ctx .tl-kind { background:rgba(148,163,184,.18); color:#CBD5E1; }
.tl-ctx .tl-card { border-left:4px solid #475569; }
.tl-running .tl-dot { animation:pulse 1.2s infinite; border-color:#38BDF8; }
.tl-running .tl-card { border-style:dashed; }
@keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(56,189,248,.55)} 70%{box-shadow:0 0 0 10px rgba(56,189,248,0)} 100%{box-shadow:0 0 0 0 rgba(56,189,248,0)} }

/* ---- Approval cards ---- */
.badge { display:inline-block; padding:.14rem .5rem; border-radius:6px; font-size:.7rem; font-weight:800; letter-spacing:.03em; }
.badge-pending { background:rgba(245,158,11,.18); color:#FCD34D; border:1px solid rgba(245,158,11,.4); }
.badge-approved { background:rgba(16,185,129,.18); color:#6EE7B7; border:1px solid rgba(16,185,129,.4); }
.badge-edited { background:rgba(56,189,248,.16); color:#7DD3FC; border:1px solid rgba(56,189,248,.4); margin-left:.4rem; }
.sent-card { background:var(--bg-card); border:1px solid #1F5B45; border-left:4px solid var(--ok); border-radius:10px;
  padding:.6rem .85rem; margin-bottom:.5rem; font-size:.84rem; color:#CBD5E1; }
</style>
"""


def _inject_ieee_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state, profile & mission prompts
# ---------------------------------------------------------------------------


def _init_session_state() -> None:
    """Initialise every key once, before any widget is created."""
    profile = load_saved_branch_profile()
    defaults: dict[str, Any] = {
        "messages": [],
        "run_request": None,  # prompt queued by a button/chat callback, consumed once
        "link_artifacts": [],
        "file_artifacts": [],
        "session_pending_approvals": [],
        "approval_decisions": {},
        "approval_errors": {},
        "drafts_to_reset": [],
        "ieee_metrics": None,
        "active_csv_path": DEFAULT_FEEDBACK_CSV,
        "conn_cache": None,
        "mode_choice": DEMO_LABEL if not CREDENTIALS_PATH.exists() else LIVE_LABEL,
        "event_title": "Agentic AI Hands-on",
        "bp_branch_name": profile["branch_name"],
        "bp_society": profile["society"],
        "bp_coordinator": profile["coordinator"],
        "bp_timezone": profile["timezone"],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    # Regenerated drafts must not inherit stale edits from an earlier draft with the same id.
    for did in st.session_state.drafts_to_reset:
        for prefix in ("edit_subject_", "edit_body_", "to_"):
            st.session_state.pop(prefix + _wkey(did), None)
    st.session_state.drafts_to_reset = []


def _current_profile() -> dict[str, str]:
    ss = st.session_state
    return sanitize_branch_profile(
        {
            "branch_name": ss.get("bp_branch_name"),
            "society": ss.get("bp_society"),
            "coordinator": ss.get("bp_coordinator"),
            "timezone": ss.get("bp_timezone"),
        }
    )


def _event_title() -> str:
    title = " ".join(str(st.session_state.get("event_title") or "").split())
    return title.replace("'", "").replace('"', "")[:100] or "Agentic AI Hands-on"


def _mission_1_prompt() -> str:
    prof = _current_profile()
    when = _next_weekday(date.today(), 1)
    return (
        f"Schedule an online {_society_phrase(prof['society'])} workshop titled "
        f"'{_event_title()}' for next Tuesday ({when:%Y-%m-%d}) at 18:00 ({prof['timezone']}) "
        "for 90 minutes, max 100 attendees. Check for conflicts, resolve any conflict using "
        "the suggested alternate slot, create the Calendar & Meet invite, generate an IEEE "
        "registration form, and draft the announcement email for human review."
    )


def _mission_2_prompt() -> str:
    return (
        f"Analyze the feedback in {st.session_state.active_csv_path} for the event "
        f"'{_event_title()}' held on {date.today():%Y-%m-%d}, compute IEEE vs Non-IEEE "
        "attendance metrics, generate a complete IEEE vTools Event Report, and draft a "
        "thank-you email for participants."
    )


# ---- callbacks (run once per click, before the rerun: immune to double-clicks) ----


def _queue(prompt: str) -> None:
    if st.session_state.run_request is None and prompt.strip():
        st.session_state.run_request = prompt.strip()


def _queue_mission(which: int) -> None:
    _queue(_mission_1_prompt() if which == 1 else _mission_2_prompt())


def _queue_chat() -> None:
    _queue(str(st.session_state.get("chat_box") or ""))


def _reset_session() -> None:
    ss = st.session_state
    for key in list(ss.keys()):
        if key.startswith(("edit_subject_", "edit_body_", "to_")):
            del ss[key]
    ss.messages = []
    ss.run_request = None
    ss.link_artifacts = []
    ss.file_artifacts = []
    ss.session_pending_approvals = []
    ss.approval_decisions = {}
    ss.approval_errors = {}
    ss.drafts_to_reset = []
    ss.ieee_metrics = None


def _save_profile_default() -> None:
    try:
        path = save_branch_profile(_current_profile())
        st.toast(f"Branch Profile saved as default ({path.name})", icon="💾")
    except OSError as exc:
        st.toast(f"Could not save profile: {exc}", icon="⚠️")


def _recheck_connection() -> None:
    st.session_state.conn_cache = None


def _get_agent() -> IEEEEventOpsAgent:
    if "agent" not in st.session_state:
        st.session_state.agent = IEEEEventOpsAgent()
    return st.session_state.agent


def _connection_status(agent: IEEEEventOpsAgent) -> tuple[bool, str]:
    """Ollama health, cached for 20 s so UI reruns don't hammer the server."""
    cache = st.session_state.conn_cache
    if cache and time.time() - cache[0] < 20:
        return cache[1], cache[2]
    ok, msg = agent.check_connection()
    st.session_state.conn_cache = (time.time(), ok, msg)
    return ok, msg


# ---------------------------------------------------------------------------
# Agent Execution Timeline
# ---------------------------------------------------------------------------

_STEP_META = {
    "context": ("🏛️", "CONTEXT", "tl-ctx"),
    "tool_call": ("🧠", "PLAN → TOOL CALL", "tl-call"),
    "tool_result": ("⚙️", "TOOL RESULT", "tl-result"),
    "approval_gate": ("🛡️", "HUMAN-IN-THE-LOOP GATE", "tl-gate"),
    "assistant_response": ("💬", "FINAL RESPONSE", "tl-final"),
}


def _args_chips(args: dict[str, Any] | None, max_items: int = 6) -> str:
    if not args:
        return "<code>no arguments</code>"
    chips = [f"<code>{_esc(k)}={_esc(v, 46)}</code>" for k, v in list(args.items())[:max_items]]
    extra = len(args) - max_items
    if extra > 0:
        chips.append(f"<code>+{extra} more</code>")
    return " ".join(chips)


def _result_line(tool: str | None, res: Any) -> tuple[str, bool]:
    """(summary html, is_error) for a tool result."""
    if isinstance(res, dict):
        if "error" in res:
            return f"❌ {_esc(res['error'], 240)}", True
        status = res.get("status")
        chip = f"<code>{_esc(status)}</code> " if status else ""
        if tool == "analyze_event_feedback":
            return (
                f"{chip}{res.get('total_attendees')} attendees · {res.get('ieee_members_count')} IEEE "
                f"({res.get('ieee_ratio_percent')}%) · avg rating {res.get('avg_overall_rating')}/5",
                False,
            )
        return f"{chip}{_esc(res.get('message') or '', 220)}", False
    return _esc(res, 220), False


def _step_html(step: dict[str, Any]) -> str:
    stype = str(step.get("type", "step"))
    icon, kind, cls = _STEP_META.get(stype, ("•", stype.upper(), "tl-ctx"))
    tool = step.get("tool_name")
    num = step.get("step_number", "")
    dur = step.get("duration_ms")
    title, sub, note, time_label = "", "", "", ""

    if stype == "context":
        a = step.get("args") or {}
        title = "Branch Profile → agent context"
        sub = (
            f"<code>{_esc(a.get('branch_name'))}</code> <code>{_esc(a.get('society'))}</code> "
            f"<code>{_esc(a.get('coordinator'))}</code> <code>{_esc(a.get('timezone'))}</code> "
            f"<code>{_esc(a.get('mode'))}</code>"
        )
    elif stype == "tool_call":
        title = _esc(tool)
        sub = _args_chips(step.get("args"))
        if step.get("note"):
            note = f'<div class="tl-note">Agent note: {_esc(step["note"], 220)}</div>'
        time_label = f"🧠 planned in {_fmt_ms(dur)}" if dur else "🧠 batched call"
    elif stype == "tool_result":
        title = _esc(tool)
        sub, is_err = _result_line(tool, step.get("result"))
        if is_err:
            cls += " err"
            kind = "TOOL ERROR"
        time_label = f"⏱ {_fmt_ms(dur)}"
    elif stype == "approval_gate":
        a = step.get("args") or {}
        title = "Draft held — nothing is sent until a human approves"
        sub = (
            f"<code>auto_sent=False</code> <code>{_esc(a.get('subject'), 60)}</code> "
            f"→ {_esc(a.get('recipient_group'), 60)}"
        )
        time_label = "⏸ awaiting human"
    elif stype == "assistant_response":
        failed = bool((step.get("args") or {}).get("error"))
        title = "Agent could not finish" if failed else "Mission summary written"
        sub = "See the response below the timeline." if not failed else _esc(step.get("result"), 200)
        time_label = f"✍️ {_fmt_ms(dur)}" if dur else ""
    else:
        title = _esc(stype)

    time_html = f'<span class="tl-time">{time_label}</span>' if time_label else ""
    return (
        f'<div class="tl-item {cls}"><div class="tl-dot">{icon}</div><div class="tl-card">'
        f'<div class="tl-head"><span class="tl-kind">{kind}</span><span class="tl-step">#{num}</span>{time_html}</div>'
        f'<div class="tl-name">{title}</div><div class="tl-sub">{sub}</div>{note}</div></div>'
    )


def _timeline_html(trace: list[dict[str, Any]], running: bool = False) -> str:
    items = "".join(_step_html(s) for s in trace)
    if running:
        items += (
            '<div class="tl-item tl-running"><div class="tl-dot">🧠</div><div class="tl-card">'
            '<div class="tl-name">Agent planning next step…</div>'
            '<div class="tl-sub">Local qwen3.5 inference on your machine — no cloud call.</div></div></div>'
        )
    return f'<div class="tl">{items}</div>'


def _timeline_summary_html(trace: list[dict[str, Any]]) -> str:
    total = sum(float(s.get("duration_ms") or 0) for s in trace)
    calls = sum(1 for s in trace if s.get("type") == "tool_call")
    gates = sum(1 for s in trace if s.get("type") == "approval_gate")
    errors = sum(
        1 for s in trace if s.get("type") == "tool_result" and isinstance(s.get("result"), dict) and "error" in s["result"]
    )
    pills = [
        f'<span class="pill pill-blue">⏱ {_fmt_ms(total)} total</span>',
        f'<span class="pill pill-blue">🔧 {calls} tool calls</span>',
        f'<span class="pill pill-warn">🛡️ {gates} human gate{"s" if gates != 1 else ""}</span>',
    ]
    if errors:
        pills.append(f'<span class="pill pill-err">⚠️ {errors} recovered error{"s" if errors != 1 else ""}</span>')
    return f'<div class="tl-summary">{"".join(pills)}</div>'


def _render_timeline_block(trace: list[dict[str, Any]], *, collapsible: bool) -> None:
    """Persisted (post-run) timeline. Older messages collapse into an expander."""
    if not trace:
        return
    total = sum(float(s.get("duration_ms") or 0) for s in trace)
    label = f"⏱ Agent Execution Timeline · {len(trace)} steps · {_fmt_ms(total)}"

    def body() -> None:
        st.markdown(_timeline_summary_html(trace) + _timeline_html(trace), unsafe_allow_html=True)
        st.json(trace, expanded=False)

    if collapsible:
        with st.expander(label, expanded=False):
            body()
    else:
        st.markdown('<div class="tl-title">⏱ Agent Execution Timeline</div>', unsafe_allow_html=True)
        body()


# ---------------------------------------------------------------------------
# IEEE Metrics Snapshot
# ---------------------------------------------------------------------------


def _hbar(name: str, value: float, max_value: float, label: str, gold: bool = False) -> str:
    pct = 0 if max_value <= 0 else max(2, min(100, value / max_value * 100))
    return (
        f'<div class="hbar"><div class="name" title="{_esc(name)}">{_esc(name)}</div>'
        f'<div class="track"><div class="fill{" gold" if gold else ""}" style="width:{pct:.0f}%"></div></div>'
        f'<div class="val">{_esc(label)}</div></div>'
    )


def _metrics_html(m: dict[str, Any] | None) -> str:
    head = '<div class="ops-h"><span>📈 IEEE Metrics Snapshot</span>'
    if not m:
        return (
            head + "</div>"
            '<div class="empty-card"><p>No analysis yet. Run <b>Mission 2</b> (or ask the agent to analyze feedback) — '
            "this panel fills in live the moment <code>analyze_event_feedback</code> returns.</p></div>"
        )

    total = int(m.get("total_attendees") or 0)
    ieee = int(m.get("ieee_members_count") or 0)
    guests = int(m.get("non_ieee_guests_count") or 0)
    pct = float(m.get("ieee_ratio_percent") or 0)
    overall = float(m.get("avg_overall_rating") or 0)
    useful = float(m.get("avg_usefulness_rating") or 0)
    chapters = dict(m.get("chapters_represented") or {})
    src = _esc(m.get("csv_path", ""))

    def stat(label: str, value: str, sub: str = "") -> str:
        return (
            f'<div class="mc-card"><div class="mc-label">{label}</div>'
            f'<div class="mc-value">{value}</div><div class="mc-sub">{sub}</div></div>'
        )

    cards = (
        '<div class="mc-grid">'
        + stat("Attendees", f"{total}", f"{len(chapters)} chapters/groups")
        + stat("IEEE Members", f"{ieee}", f"{pct:.1f}% of attendees")
        + stat("Avg Overall", f"{overall:.2f} <small>/ 5</small>" if overall else "—", "event rating")
        + stat("Avg Usefulness", f"{useful:.2f} <small>/ 5</small>" if useful else "—", "session rating")
        + "</div>"
    )

    gpct = 100 - pct if total else 0
    split = (
        '<div class="chart-card"><div class="chart-title">IEEE Members vs Non-IEEE Guests</div>'
        '<div class="split-bar">'
        f'<div class="seg-ieee" style="width:{pct:.1f}%">{ieee if pct >= 12 else ""}</div>'
        f'<div class="seg-guest" style="width:{gpct:.1f}%">{guests if gpct >= 12 else ""}</div></div>'
        '<div class="legend">'
        f'<span><span class="dot" style="background:#0088CE"></span>IEEE Members · {ieee} ({pct:.1f}%)</span>'
        f'<span><span class="dot" style="background:#F59E0B"></span>Non-IEEE Guests · {guests} ({gpct:.1f}%)</span>'
        "</div></div>"
    )

    ratings = (
        '<div class="chart-card"><div class="chart-title">Average Ratings</div>'
        + _hbar("Overall", overall, 5, f"{overall:.2f}")
        + _hbar("Usefulness", useful, 5, f"{useful:.2f}", gold=True)
        + "</div>"
    )

    ordered = sorted(chapters.items(), key=lambda kv: kv[1], reverse=True)
    shown, rest = ordered[:8], ordered[8:]
    top = max((v for _, v in ordered), default=0)
    bars = "".join(_hbar(k, v, top, str(v)) for k, v in shown)
    if rest:
        bars += _hbar(f"+{len(rest)} more", sum(v for _, v in rest), top, str(sum(v for _, v in rest)), gold=True)
    chapter_card = (
        '<div class="chart-card"><div class="chart-title">Chapters Represented</div>'
        + (bars or '<div class="mc-sub">No chapter column in this CSV.</div>')
        + "</div>"
    )

    return (
        head + f'<span class="count-pill">source: {src}</span></div>' + cards + split + ratings + chapter_card
    )


# ---------------------------------------------------------------------------
# Human-in-the-Loop approvals (editable drafts)
# ---------------------------------------------------------------------------


def _inside_project(path: Path) -> bool:
    try:
        path.resolve().relative_to(PROJECT_ROOT)
        return True
    except (ValueError, OSError):
        return False


def _collect_drafts() -> list[dict[str, Any]]:
    """Drafts created in THIS session, enriched with the full body from their JSON file."""
    by_id: dict[str, dict[str, Any]] = {}
    for item in st.session_state.session_pending_approvals:
        did = str(item.get("draft_id") or item.get("subject") or "")
        if not did:
            continue
        data = dict(item)
        rel = item.get("draft_file_path")
        if rel:
            fp = resolve_project_path(str(rel))
            if fp.exists() and _inside_project(fp):
                try:
                    data.update(json.loads(fp.read_text(encoding="utf-8")))
                    data["_file_path"] = str(fp)
                except (OSError, json.JSONDecodeError):
                    pass
        data["draft_id"] = did
        data.setdefault("body", data.get("body_preview", ""))
        by_id[did] = data
    return list(by_id.values())


def _persist_draft(draft: dict[str, Any], updates: dict[str, Any]) -> None:
    raw = draft.get("_file_path") or draft.get("draft_file_path")
    if not raw:
        return
    target = resolve_project_path(str(raw))
    if not (target.exists() and _inside_project(target)):
        return
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        payload.update(updates)
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except (OSError, json.JSONDecodeError):
        pass


def _on_approve(did: str, demo_effective: bool) -> None:
    ss = st.session_state
    if ss.approval_decisions.get(did) in FINAL_STATUSES:
        return  # duplicate click
    draft = next((d for d in _collect_drafts() if d["draft_id"] == did), None)
    if draft is None:
        return
    k = _wkey(did)
    orig_subject = str(draft.get("subject", ""))
    orig_body = str(draft.get("body", ""))
    subject = str(ss.get(f"edit_subject_{k}", orig_subject)).strip() or orig_subject
    body = str(ss.get(f"edit_body_{k}", orig_body)).strip() or orig_body
    recipient = str(draft.get("recipient_group", ""))
    edited = (subject != orig_subject) or (body != orig_body.strip())
    simulated = demo_effective or draft.get("mode") == "DEMO" or did.startswith("demo_draft_")

    if simulated:
        status = "APPROVED_AND_SENT_SIMULATED"
    else:
        try:
            send_approved_draft(did, recipient, subject, body)
            status = "APPROVED_AND_SENT_LIVE"
        except Exception as exc:  # network/OAuth errors must not crash the UI
            ss.approval_errors[did] = f"Live Gmail send failed — {type(exc).__name__}: {exc}"
            return

    ss.approval_errors.pop(did, None)
    ss.approval_decisions[did] = status
    _persist_draft(
        draft,
        {
            "status": status,
            "subject": subject,
            "body": body,
            "human_edited": edited,
            "approved_by": _current_profile()["coordinator"],
            "reviewed_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    st.toast(("Approved with your edits: " if edited else "Approved: ") + subject[:60], icon="✅")


def _on_discard(did: str) -> None:
    ss = st.session_state
    if ss.approval_decisions.get(did) in FINAL_STATUSES:
        return
    draft = next((d for d in _collect_drafts() if d["draft_id"] == did), None)
    ss.approval_decisions[did] = "DISCARDED"
    if draft:
        _persist_draft(
            draft,
            {"status": "DISCARDED", "reviewed_at": datetime.now().isoformat(timespec="seconds")},
        )
    st.toast("Draft discarded", icon="🗑️")


def _render_approvals(demo_effective: bool) -> None:
    ss = st.session_state
    pending, done = [], []
    for d in _collect_drafts():
        did = d["draft_id"]
        status = ss.approval_decisions.get(did) or d.get("status")
        if status == "DISCARDED":
            continue
        if status in FINAL_STATUSES:
            d["_status"] = status
            done.append(d)
        else:
            pending.append(d)

    badge = f'<span class="count-pill amber">{len(pending)} pending</span>' if pending else ""
    st.markdown(
        f'<div class="ops-h"><span>🛡️ Human-in-the-Loop Approval</span>{badge}</div>',
        unsafe_allow_html=True,
    )
    if not pending and not done:
        st.caption("No drafts yet. The agent can only create drafts — a human must click Approve before anything is sent.")

    for d in pending:
        did = d["draft_id"]
        k = _wkey(did)
        with st.container(border=True):
            etype = _esc(str(d.get("email_type", "email")).upper())
            orig_subject, orig_body = str(d.get("subject", "")), str(d.get("body", ""))
            st.markdown(
                f'<span class="badge badge-pending">⏳ PENDING_HUMAN_APPROVAL · {etype}</span>',
                unsafe_allow_html=True,
            )
            st.text_input("To", value=str(d.get("recipient_group", "")), disabled=True, key=f"to_{k}")
            subject = st.text_input("Subject (editable)", value=orig_subject, key=f"edit_subject_{k}")
            body = st.text_area("Body (editable)", value=orig_body, height=230, key=f"edit_body_{k}")
            if subject.strip() != orig_subject or body.strip() != orig_body.strip():
                st.caption("✏️ You edited this draft — your version is what gets approved.")
            err = ss.approval_errors.get(did)
            if err:
                st.error(err)
            c1, c2 = st.columns(2)
            with c1:
                st.button(
                    "✅ Approve & Send (Simulated)" if demo_effective else "✅ Approve & Send (Live)",
                    key=f"approve_{k}",
                    type="primary",
                    on_click=_on_approve,
                    args=(did, demo_effective),
                    **_full(st.button),
                )
            with c2:
                st.button("🗑️ Discard", key=f"discard_{k}", on_click=_on_discard, args=(did,), **_full(st.button))

    for d in done:
        edited = '<span class="badge badge-edited">✏️ HUMAN-EDITED</span>' if d.get("human_edited") else ""
        st.markdown(
            f'<div class="sent-card"><span class="badge badge-approved">✅ {_esc(d["_status"])}</span>{edited}'
            f'<div style="margin-top:.35rem"><b>{_esc(d.get("subject"), 90)}</b> → {_esc(d.get("recipient_group"), 60)}</div></div>',
            unsafe_allow_html=True,
        )
        with st.expander("View final email", expanded=False):
            st.text(str(d.get("body", "")))


# ---------------------------------------------------------------------------
# Generated artifacts
# ---------------------------------------------------------------------------

_FILE_KINDS = {
    "ics_file_path": ("📅", "Calendar Invite (.ics)", "text/calendar"),
    "schema_file_path": ("📋", "Registration Form Schema", "application/json"),
    "file_path": ("📝", "IEEE vTools Report", "text/markdown"),
}


def _render_artifacts(demo_effective: bool) -> None:
    ss = st.session_state
    st.markdown('<div class="ops-h"><span>📦 Generated Artifacts</span></div>', unsafe_allow_html=True)

    if ss.link_artifacts:
        with st.expander(f"🔗 Workspace Links ({len(ss.link_artifacts)})", expanded=True):
            for item in ss.link_artifacts:
                label = str(item.get("label", "link")).replace("_", " ").title()
                url = str(item.get("value", ""))
                st.markdown(f"- **{label}:** [{url}]({url})")
            if demo_effective:
                st.caption("Demo Mode links are simulated placeholders; switch to Live Mode for real Google resources.")

    shown = 0
    for idx, item in enumerate(ss.file_artifacts):
        icon, kind, mime = _FILE_KINDS.get(item.get("label"), ("📄", "File", "text/plain"))
        path = resolve_project_path(str(item.get("value", "")))
        if not (path.exists() and _inside_project(path)):
            continue
        raw = path.read_bytes()  # bytes: keeps CRLF intact for .ics downloads on Windows
        text = raw.decode("utf-8", errors="replace")
        with st.expander(f"{icon} {kind}: `{path.name}`", expanded=(shown == 0)):
            if path.suffix.lower() == ".md":
                st.markdown(text)
            elif path.suffix.lower() == ".json":
                try:
                    st.json(json.loads(text))
                except json.JSONDecodeError:
                    st.code(text, language="json")
            else:
                st.code(text, language="text")
            st.download_button(
                f"⬇️ Download {path.name}",
                data=raw,
                file_name=path.name,
                mime=mime,
                key=f"dl_{idx}_{_wkey(path.name)}",
                **_full(st.download_button),
            )
        shown += 1

    if not ss.link_artifacts and shown == 0:
        st.caption("Calendar invites (.ics), registration form schemas and vTools reports from this session appear here.")


# ---------------------------------------------------------------------------
# Agent turn
# ---------------------------------------------------------------------------


def _ingest_result(result: dict[str, Any]) -> None:
    ss = st.session_state
    for art in result.get("artifacts", []):
        if art.get("kind") == "link" and art not in ss.link_artifacts:
            ss.link_artifacts.append(art)
        elif art.get("kind") == "file" and art.get("label") != "draft_file_path":
            if all(a.get("value") != art.get("value") for a in ss.file_artifacts):
                ss.file_artifacts.append(art)
    for draft in result.get("pending_approvals", []):
        did = str(draft.get("draft_id") or draft.get("subject") or "")
        if not did:
            continue
        ss.session_pending_approvals = [
            d for d in ss.session_pending_approvals if str(d.get("draft_id")) != did
        ]
        ss.session_pending_approvals.append(draft)
        ss.approval_decisions.pop(did, None)  # a regenerated draft is pending again
        ss.approval_errors.pop(did, None)
        ss.drafts_to_reset.append(did)


def _execute_agent_turn(prompt: str, demo_effective: bool, col_chat: Any, metrics_slot: Any) -> None:
    """Run the agent with a live timeline; commit user+assistant messages atomically."""
    agent = _get_agent()
    profile = _current_profile()
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    live_steps: list[dict[str, Any]] = []

    with col_chat:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            st.markdown('<div class="tl-title">⏱ Agent Execution Timeline · live</div>', unsafe_allow_html=True)
            tl_slot = st.empty()
            tl_slot.markdown(_timeline_html([], running=True), unsafe_allow_html=True)

            def on_step(step: dict[str, Any]) -> None:
                live_steps.append(step)
                tl_slot.markdown(
                    _timeline_html(live_steps, running=step.get("type") != "assistant_response"),
                    unsafe_allow_html=True,
                )
                res = step.get("result")
                if (
                    step.get("type") == "tool_result"
                    and step.get("tool_name") == "analyze_event_feedback"
                    and isinstance(res, dict)
                    and "error" not in res
                    and "total_attendees" in res
                ):
                    st.session_state.ieee_metrics = res
                    metrics_slot.markdown(_metrics_html(res), unsafe_allow_html=True)

            try:
                result = agent.run(
                    user_prompt=prompt,
                    chat_history=history,
                    demo_mode=demo_effective,
                    on_step=on_step,
                    branch_profile=profile,
                )
            except Exception as exc:  # last-resort guard: never leave the UI hanging
                msg = f"Unexpected error while running the agent: {type(exc).__name__}: {exc}"
                result = {
                    "final_response": msg,
                    "trace": live_steps,
                    "artifacts": [],
                    "pending_approvals": [],
                    "model_used": agent.model,
                }

            trace = result.get("trace", [])
            tl_slot.markdown(
                _timeline_summary_html(trace) + _timeline_html(trace, running=False),
                unsafe_allow_html=True,
            )
            final_text = result.get("final_response") or "Completed tool execution."
            st.markdown(final_text)

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_text,
            "trace": trace,
            "model_used": result.get("model_used", agent.model),
        }
    )
    _ingest_result(result)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _csv_sidebar() -> None:
    """Feedback CSV uploader with validation; falls back to the bundled sample."""
    uploaded = st.file_uploader(
        "Upload IEEE Event Feedback CSV",
        type=["csv"],
        key="csv_upload",
        help="Needs an `Is_IEEE_Member` column; rating/comment/chapter columns are optional.",
    )
    st.session_state.active_csv_path = DEFAULT_FEEDBACK_CSV
    if uploaded is not None:
        target = PROJECT_ROOT / UPLOADED_FEEDBACK_CSV
        try:
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            data = uploaded.getvalue()
            if not target.exists() or target.read_bytes() != data:
                target.write_bytes(data)
            read_feedback_csv(UPLOADED_FEEDBACK_CSV)  # validate columns/encoding
            st.session_state.active_csv_path = UPLOADED_FEEDBACK_CSV
            st.success(f"Loaded `{uploaded.name}`")
        except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            st.error(f"Can't use this CSV: {exc} — falling back to the sample data.")
    else:
        st.caption(f"Using default: `{DEFAULT_FEEDBACK_CSV}`")

    try:
        preview = read_feedback_csv(st.session_state.active_csv_path)
        st.caption(f"Preview · {len(preview)} rows")
        st.dataframe(preview, height=200, **_full(st.dataframe))
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")


def main() -> None:
    _inject_ieee_theme()
    _init_session_state()
    ss = st.session_state

    request = ss.run_request
    busy = request is not None

    agent = _get_agent()
    conn_ok, conn_msg = _connection_status(agent)

    # ------------------------------ Sidebar ------------------------------
    with st.sidebar:
        st.markdown(
            '<div class="brand">⚡ IEEE EventOps Agent</div>'
            '<div class="brand-sub">Mission Control · local-first agentic AI</div>',
            unsafe_allow_html=True,
        )
        st.markdown("##### 🎯 One-Click Missions")
        st.text_input("Event title (used by missions)", key="event_title", max_chars=100, disabled=busy)
        st.button(
            "🚀 Mission 1: Launch IEEE Workshop",
            type="primary",
            disabled=busy,
            on_click=_queue_mission,
            args=(1,),
            key="btn_m1",
            **_full(st.button),
        )
        st.button(
            "📊 Mission 2: Post-Event vTools Report",
            disabled=busy,
            on_click=_queue_mission,
            args=(2,),
            key="btn_m2",
            **_full(st.button),
        )

        st.divider()
        mode_choice = st.radio(
            "Workspace Execution Mode",
            options=[DEMO_LABEL, LIVE_LABEL],
            key="mode_choice",
            disabled=busy,
            help="Demo mode runs fully offline and writes real files to outputs/. Live mode uses Google OAuth (credentials.json).",
        )
        wants_live = mode_choice == LIVE_LABEL
        demo_effective = (not wants_live) or (not CREDENTIALS_PATH.exists())
        if wants_live and not CREDENTIALS_PATH.exists():
            st.warning("`credentials.json` not found — running in Sandbox Mode until OAuth credentials are added.")

        with st.expander("🏛️ Branch Profile", expanded=True):
            st.text_input("Student Branch Name", key="bp_branch_name", max_chars=80, disabled=busy)
            st.text_input("Chapter / Society", key="bp_society", max_chars=80, disabled=busy)
            st.text_input("ExCom Coordinator Name", key="bp_coordinator", max_chars=80, disabled=busy)
            st.text_input("Timezone (IANA)", key="bp_timezone", max_chars=60, disabled=busy, help="e.g. Asia/Kolkata, America/New_York, Europe/London")
            tz_state = _tz_status(_current_profile()["timezone"])
            if tz_state == "invalid":
                st.warning("Unknown timezone name — use an IANA name like `Europe/London`.")
            elif tz_state == "unknown":
                st.caption("Tip: `pip install tzdata` enables timezone validation on Windows.")
            st.button("💾 Save as default", on_click=_save_profile_default, disabled=busy, key="btn_save_profile", **_full(st.button))
            st.caption("Injected into the agent's context and enforced in every invite, form, report and email.")

        with st.expander("📂 Event Feedback CSV", expanded=False):
            _csv_sidebar()

        st.divider()
        st.button("🔄 Reset Session", on_click=_reset_session, disabled=busy, key="btn_reset", **_full(st.button))
        if not conn_ok:
            st.error(conn_msg)
            st.button("↻ Re-check Ollama", on_click=_recheck_connection, key="btn_recheck", **_full(st.button))

    profile = _current_profile()

    # ------------------------------- Hero --------------------------------
    conn_cls = "pill-ok" if conn_ok else "pill-err"
    conn_text = "Ollama Connected" if conn_ok else "Ollama Offline / Model Missing"
    mode_cls, mode_text = ("pill-blue", "🛡️ Sandbox Mode") if demo_effective else ("pill-ok", "☁️ Live Google Workspace")
    st.markdown(
        '<div class="ieee-hero">'
        '<div class="ieee-title">⚡ IEEE EventOps Agent</div>'
        '<div class="ieee-subtitle">Autonomous, privacy-first event operations for IEEE Student Branches &amp; Chapters '
        "· Track 1: Event Intelligence</div>"
        '<div class="pill-row">'
        f'<span class="pill {conn_cls}">● {conn_text}</span>'
        f'<span class="pill pill-blue">🧠 {_esc(agent.model)}</span>'
        '<span class="pill pill-blue">🔒 Local inference · no cloud LLM</span>'
        f'<span class="pill {mode_cls}">{mode_text}</span>'
        f'<span class="pill pill-blue">🏛️ {_esc(host_label(profile), 70)}</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    if not conn_ok:
        st.warning(conn_msg)

    # --------------------------- Main columns ----------------------------
    col_chat, col_ops = st.columns([0.58, 0.42], gap="large")

    with col_ops:
        metrics_slot = st.empty()
        metrics_slot.markdown(_metrics_html(ss.ieee_metrics), unsafe_allow_html=True)
        _render_approvals(demo_effective)
        st.divider()
        _render_artifacts(demo_effective)

    with col_chat:
        st.markdown('<div class="ops-h"><span>💬 Autonomous Mission Console</span></div>', unsafe_allow_html=True)
        if not ss.messages and not busy:
            st.markdown(
                '<div class="empty-card"><h4>How the agent works</h4>'
                '<div class="flow"><span class="step">🧠 Plan</span><span class="arrow">→</span>'
                '<span class="step">🔧 Call tool</span><span class="arrow">→</span>'
                '<span class="step">⚙️ Read result</span><span class="arrow">→</span>'
                '<span class="step">🔁 Re-plan</span><span class="arrow">→</span>'
                '<span class="step gate">🛡️ Human approves</span><span class="arrow">→</span>'
                '<span class="step">📄 Report</span></div>'
                "<p><b>Mission 1</b> — conflict-check the calendar, auto-resolve, create the Meet invite, registration form and announcement draft.</p>"
                "<p><b>Mission 2</b> — analyze feedback, build IEEE vs Non-IEEE metrics, write the vTools report and a thank-you draft.</p>"
                "<p>Or type any IEEE event-ops request below. Every email stops at a human gate.</p></div>",
                unsafe_allow_html=True,
            )

        last_assistant = max((i for i, m in enumerate(ss.messages) if m["role"] == "assistant"), default=-1)
        for i, msg in enumerate(ss.messages):
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    _render_timeline_block(msg.get("trace", []), collapsible=(i != last_assistant))
                st.markdown(msg["content"])

    st.chat_input(
        "Ask IEEE EventOps Agent to schedule an event, analyze feedback, or draft vTools reports…",
        key="chat_box",
        on_submit=_queue_chat,
        disabled=busy,
    )

    if busy:
        ss.run_request = None  # consume first: a crash can never loop
        _execute_agent_turn(str(request), demo_effective, col_chat, metrics_slot)
        st.rerun()


if __name__ == "__main__":
    main()
