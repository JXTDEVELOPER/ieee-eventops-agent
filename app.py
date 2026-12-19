"""IEEE EventOps Agent — Executive Mission Control Streamlit UI.

Wires directly to ``IEEEEventOpsAgent`` (local Ollama ``qwen3.5:4b``) and
``tools/workspace_tools.py`` to run pre-event scheduling and post-event
vTools intelligence workflows with live tool tracing, artifact previews,
and human-in-the-loop email approvals.
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from agent import IEEEEventOpsAgent
from tools.workspace_tools import CREDENTIALS_PATH, OUTPUTS_DIR, PROJECT_ROOT

DEFAULT_FEEDBACK_CSV = PROJECT_ROOT / "data" / "sample_feedback.csv"

MISSION_1_PROMPT = (
    "Schedule an online IEEE Computer Society workshop titled 'Agentic AI Hands-on' "
    "for next Tuesday at 18:00 IST for 90 minutes, max 100 attendees. Check for conflicts, "
    "resolve any conflict using the suggested slot, create the Calendar & Meet invite, "
    "generate an IEEE registration form, and draft the outreach email."
)

MISSION_2_TEMPLATE = (
    "Analyze the feedback in {csv_path}, compute IEEE vs Non-IEEE attendance metrics, "
    "generate a complete IEEE vTools Event Report, and draft a thank-you email for participants."
)


st.set_page_config(
    page_title="IEEE EventOps Agent",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_ieee_theme() -> None:
    """Apply an executive IEEE Blue (#00629B) dark Mission Control theme."""
    st.markdown(
        """
        <style>
        :root {
            --ieee-blue: #00629B;
            --ieee-blue-bright: #0088CE;
            --ieee-cyan: #38BDF8;
            --bg-main: #0A111E;
            --bg-card: #111C30;
            --border-subtle: #1E3454;
            --text-primary: #F1F5F9;
            --text-muted: #94A3B8;
        }
        .stApp {
            background: radial-gradient(circle at top right, #10233F 0%, #0A111E 55%);
            color: var(--text-primary);
        }
        section[data-testid="stSidebar"] {
            background-color: #0D1729;
            border-right: 1px solid var(--border-subtle);
        }
        .ieee-hero {
            background: linear-gradient(135deg, rgba(0, 98, 155, 0.28) 0%, rgba(17, 28, 48, 0.95) 70%);
            border: 1px solid #1E4470;
            border-left: 5px solid #00629B;
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1rem;
        }
        .ieee-title {
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            margin: 0 0 0.25rem 0;
        }
        .ieee-subtitle {
            font-size: 0.95rem;
            color: #CBD5E1;
            margin: 0 0 0.75rem 0;
        }
        .status-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            align-items: center;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 600;
            border: 1px solid rgba(255,255,255,0.14);
            background: rgba(15, 23, 42, 0.75);
            color: #E2E8F0;
        }
        .pill-ok {
            border-color: rgba(16, 185, 129, 0.45);
            background: rgba(16, 185, 129, 0.14);
            color: #6EE7B7;
        }
        .pill-err {
            border-color: rgba(239, 68, 68, 0.45);
            background: rgba(239, 68, 68, 0.14);
            color: #FCA5A5;
        }
        .pill-blue {
            border-color: rgba(0, 136, 206, 0.55);
            background: rgba(0, 98, 155, 0.28);
            color: #BAE6FD;
        }
        .ops-section-header {
            font-size: 1.08rem;
            font-weight: 700;
            color: #E2E8F0;
            border-bottom: 2px solid #00629B;
            padding-bottom: 0.35rem;
            margin-bottom: 0.8rem;
        }
        .approval-card {
            background: #111C30;
            border: 1px solid #213B61;
            border-left: 4px solid #F59E0B;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.75rem;
        }
        .approval-card-approved {
            border-left-color: #10B981;
        }
        .badge-pending {
            display: inline-block;
            padding: 0.15rem 0.5rem;
            border-radius: 6px;
            font-size: 0.72rem;
            font-weight: 700;
            background: rgba(245, 158, 11, 0.18);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.4);
        }
        .badge-approved {
            display: inline-block;
            padding: 0.15rem 0.5rem;
            border-radius: 6px;
            font-size: 0.72rem;
            font-weight: 700;
            background: rgba(16, 185, 129, 0.18);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.4);
        }
        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys safely."""
    defaults: dict[str, Any] = {
        "messages": [],
        "pending_prompt": None,
        "link_artifacts": [],
        "session_pending_approvals": [],
        "approval_decisions": {},
        "active_csv_path": "data/sample_feedback.csv",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _get_agent() -> IEEEEventOpsAgent:
    """Return a cached IEEEEventOpsAgent instance in session state."""
    if "agent" not in st.session_state:
        st.session_state.agent = IEEEEventOpsAgent()
    return st.session_state.agent


def _render_trace_steps(trace: list[dict[str, Any]]) -> None:
    """Render an expandable tool execution trace inside an assistant message."""
    if not trace:
        return
    with st.expander(f"Inspect Agent Tool Trace ({len(trace)} steps)", expanded=False):
        for step in trace:
            step_num = step.get("step_number", "?")
            step_type = step.get("type", "step")
            tool_name = step.get("tool_name")
            ts = step.get("timestamp", "")
            if step_type == "tool_call":
                st.markdown(
                    f"**Step {step_num} — `TOOL_CALL` `{tool_name}`** · `{ts}`"
                )
                st.json(step.get("args") or {})
            elif step_type == "tool_result":
                st.markdown(
                    f"**Step {step_num} — `TOOL_RESULT` `{tool_name}`** · `{ts}`"
                )
                st.json(step.get("result") or {})
            else:
                model_name = (step.get("args") or {}).get("model", "")
                st.markdown(
                    f"**Step {step_num} — `ASSISTANT_RESPONSE`** ({model_name}) · `{ts}`"
                )


def _load_email_drafts_from_outputs() -> list[dict[str, Any]]:
    """Discover email draft JSON files in ``outputs/`` and merge with session approvals."""
    drafts_by_id: dict[str, dict[str, Any]] = {}

    if OUTPUTS_DIR.exists():
        for path in sorted(
            OUTPUTS_DIR.glob("email_draft_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            draft_id = str(data.get("draft_id") or path.name)
            data["_file_path"] = str(path)
            data["draft_id"] = draft_id
            drafts_by_id[draft_id] = data

    for item in st.session_state.session_pending_approvals:
        draft_id = str(item.get("draft_id") or item.get("subject") or "")
        if not draft_id or draft_id in drafts_by_id:
            continue
        drafts_by_id[draft_id] = dict(item)

    return list(drafts_by_id.values())


def _handle_approval_action(draft: dict[str, Any], action: str, demo_mode: bool) -> None:
    """Apply an Approve or Discard decision to a draft and persist to JSON if present."""
    draft_id = str(draft.get("draft_id") or draft.get("subject"))
    file_path_raw = draft.get("_file_path") or draft.get("draft_file_path")

    if action == "approve":
        if demo_mode:
            new_status = "APPROVED_AND_SENT_SIMULATED"
        else:
            new_status = "APPROVED_FOR_GMAIL_SEND"
            # In Live Mode, attempt sending the Gmail draft if it is a real Gmail draft ID.
            if draft_id and not draft_id.startswith("demo_draft_"):
                try:
                    from tools.workspace_tools import _build_google_service

                    gmail = _build_google_service("gmail", "v1")
                    gmail.users().drafts().send(
                        userId="me", body={"id": draft_id}
                    ).execute()
                    new_status = "APPROVED_AND_SENT_LIVE"
                except Exception as exc:
                    st.error(f"Live Gmail send failed: {exc}")
                    return

        st.session_state.approval_decisions[draft_id] = new_status
        st.toast(f"Email approved: {draft.get('subject', 'Draft')}", icon="✅")
    else:
        new_status = "DISCARDED"
        st.session_state.approval_decisions[draft_id] = new_status
        st.toast(f"Draft discarded: {draft.get('subject', 'Draft')}", icon="🗑️")

    if file_path_raw:
        target = Path(file_path_raw)
        if not target.is_absolute():
            target = PROJECT_ROOT / target
        if target.exists():
            try:
                payload = json.loads(target.read_text(encoding="utf-8"))
                payload["status"] = new_status
                payload["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
                target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except (OSError, json.JSONDecodeError):
                pass


def _discover_output_artifacts() -> list[Path]:
    """Return generated .md, .ics, and registration form .json artifacts from ``outputs/``."""
    if not OUTPUTS_DIR.exists():
        return []
    artifacts: list[Path] = []
    for path in sorted(OUTPUTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_file():
            continue
        if path.name == ".gitkeep" or path.name.startswith("email_draft_"):
            continue
        if path.suffix.lower() in {".md", ".ics", ".json"}:
            artifacts.append(path)
    return artifacts


def _execute_agent_turn(prompt: str, demo_mode: bool, col_chat: Any) -> None:
    """Run the autonomous agent inside ``col_chat`` with live ``st.status`` streaming."""
    agent = _get_agent()
    prior_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    st.session_state.messages.append({"role": "user", "content": prompt})

    with col_chat:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.status(
                "Agent planning & executing tools locally via Ollama...",
                expanded=True,
            ) as status_box:
                def on_step(step: dict[str, Any]) -> None:
                    stype = step.get("type")
                    tname = step.get("tool_name")
                    snum = step.get("step_number")
                    if stype == "tool_call":
                        st.markdown(f"**Step {snum} · `TOOL_CALL`** → `{tname}`")
                        st.json(step.get("args") or {})
                    elif stype == "tool_result":
                        st.markdown(f"**Step {snum} · `TOOL_RESULT`** ← `{tname}`")
                        res = step.get("result") or {}
                        if isinstance(res, dict) and "error" in res:
                            st.error(res["error"])
                        else:
                            st.json(res)

                result = agent.run(
                    user_prompt=prompt,
                    chat_history=prior_history,
                    demo_mode=demo_mode,
                    on_step=on_step,
                )

                final_text = result.get("final_response") or (
                    "Completed tool execution."
                )
                is_error = "error" in final_text.lower() and not result.get("artifacts") and len(result.get("trace", [])) <= 1
                status_box.update(
                    label=(
                        f"Completed via {result.get('model_used', agent.model)}"
                        if not is_error
                        else "Agent encountered an issue"
                    ),
                    state="error" if is_error else "complete",
                    expanded=False,
                )

            st.markdown(final_text)
            _render_trace_steps(result.get("trace", []))

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_text,
            "trace": result.get("trace", []),
            "model_used": result.get("model_used", agent.model),
        }
    )

    for art in result.get("artifacts", []):
        if art.get("kind") == "link" and art not in st.session_state.link_artifacts:
            st.session_state.link_artifacts.append(art)

    for draft in result.get("pending_approvals", []):
        st.session_state.session_pending_approvals.append(draft)


def main() -> None:
    _inject_ieee_theme()
    _init_session_state()

    agent = _get_agent()
    conn_ok, conn_msg = agent.check_connection()

    # ------------------------------------------------------------------
    # Sidebar: Mode Toggle, CSV Uploader, Mission Triggers, Reset
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### ⚙️ Mission Control")

        default_demo = not CREDENTIALS_PATH.exists()
        mode_choice = st.radio(
            "Workspace Execution Mode",
            options=["Demo / Sandbox Mode", "Live Google Workspace Mode"],
            index=0 if default_demo else 1,
            help=(
                "Demo / Sandbox Mode executes locally and saves real files in outputs/. "
                "Live Mode uses Google OAuth via credentials.json."
            ),
        )
        demo_mode = mode_choice == "Demo / Sandbox Mode"
        if not demo_mode and not CREDENTIALS_PATH.exists():
            st.warning(
                "`credentials.json` not found in project root. "
                "Tools will fall back to Demo Mode until OAuth credentials are added."
            )

        st.divider()
        st.markdown("### 📂 Event Feedback CSV")
        uploaded_file = st.file_uploader(
            "Upload IEEE Event Feedback CSV",
            type=["csv"],
            help="Defaults to data/sample_feedback.csv when no file is uploaded.",
        )

        if uploaded_file is not None:
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            uploaded_path = OUTPUTS_DIR / "_uploaded_feedback.csv"
            uploaded_path.write_bytes(uploaded_file.getvalue())
            st.session_state.active_csv_path = "outputs/_uploaded_feedback.csv"
            st.success(f"Loaded `{uploaded_file.name}`")
        else:
            st.session_state.active_csv_path = "data/sample_feedback.csv"
            st.caption("Using default: `data/sample_feedback.csv`")

        active_csv_abs = PROJECT_ROOT / st.session_state.active_csv_path
        if active_csv_abs.exists():
            try:
                preview_df = pd.read_csv(active_csv_abs)
                with st.expander(f"Preview CSV ({len(preview_df)} rows)", expanded=False):
                    st.dataframe(preview_df, use_container_width=True, height=220)
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

        st.divider()
        st.markdown("### 🎯 One-Click Missions")
        if st.button("🚀 Mission 1: Launch IEEE Workshop", use_container_width=True, type="primary"):
            st.session_state.pending_prompt = MISSION_1_PROMPT

        if st.button("📊 Mission 2: Post-Event vTools Report", use_container_width=True):
            st.session_state.pending_prompt = MISSION_2_TEMPLATE.format(
                csv_path=st.session_state.active_csv_path
            )

        st.divider()
        if st.button("🔄 Reset Session", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.session_state.link_artifacts = []
            st.session_state.session_pending_approvals = []
            st.session_state.approval_decisions = {}
            st.rerun()

        if not conn_ok:
            st.error(conn_msg)

    # ------------------------------------------------------------------
    # Header & Live Status Banner
    # ------------------------------------------------------------------
    mode_label = "Sandbox Mode" if demo_mode else "Live Google Workspace Mode"
    conn_pill_cls = "pill-ok" if conn_ok else "pill-err"
    conn_pill_text = "Ollama Connected" if conn_ok else "Ollama Offline / Model Missing"

    st.markdown(
        f"""
        <div class="ieee-hero">
            <div class="ieee-title">⚡ IEEE EventOps Agent</div>
            <div class="ieee-subtitle">
                100% Local, Privacy-First Autonomous Agent for IEEE Student Branches &amp; Chapters (Track 1: Event Intelligence)
            </div>
            <div class="status-pill-row">
                <span class="status-pill {conn_pill_cls}">● {conn_pill_text}</span>
                <span class="status-pill pill-blue">🧠 Model: {html.escape(agent.model)}</span>
                <span class="status-pill pill-blue">🛡️ {html.escape(mode_label)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not conn_ok:
        st.warning(conn_msg)

    # ------------------------------------------------------------------
    # Main Area: 60% Chat & Execution / 40% Approvals & Artifacts
    # ------------------------------------------------------------------
    col_chat, col_ops = st.columns([0.6, 0.4], gap="large")

    with col_chat:
        st.markdown(
            '<div class="ops-section-header">💬 Autonomous Mission Console</div>',
            unsafe_allow_html=True,
        )

        if not st.session_state.messages and not st.session_state.pending_prompt:
            st.info(
                "Launch a one-click mission from the sidebar or enter a custom "
                "IEEE pre-event / post-event command below."
            )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    _render_trace_steps(msg.get("trace", []))

        user_chat_input = st.chat_input(
            "Ask IEEE EventOps Agent to schedule an event, analyze feedback, or draft vTools reports..."
        )

    prompt_to_run = st.session_state.pending_prompt or user_chat_input
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if prompt_to_run:
        _execute_agent_turn(prompt_to_run, demo_mode=demo_mode, col_chat=col_chat)
        st.rerun()

    with col_ops:
        # ---- Human-in-the-Loop Approvals ----
        st.markdown(
            '<div class="ops-section-header">🛡️ Human-in-the-Loop Approvals</div>',
            unsafe_allow_html=True,
        )

        all_drafts = _load_email_drafts_from_outputs()
        active_drafts = []
        reviewed_drafts = []
        for d in all_drafts:
            did = str(d.get("draft_id") or d.get("subject"))
            decision = st.session_state.approval_decisions.get(did) or d.get("status")
            if decision == "DISCARDED":
                continue
            if decision in {
                "APPROVED_AND_SENT_SIMULATED",
                "APPROVED_AND_SENT_LIVE",
                "APPROVED_FOR_GMAIL_SEND",
            }:
                d["_effective_status"] = decision
                reviewed_drafts.append(d)
            else:
                d["_effective_status"] = "PENDING_HUMAN_APPROVAL"
                active_drafts.append(d)

        if not active_drafts and not reviewed_drafts:
            st.caption(
                "No email drafts awaiting approval. The agent never auto-sends emails without your sign-off."
            )

        for idx, draft in enumerate(active_drafts):
            did = str(draft.get("draft_id") or f"draft_{idx}")
            recipient = html.escape(str(draft.get("recipient_group", "N/A")))
            subject = html.escape(str(draft.get("subject", "(No Subject)")))
            body = draft.get("body") or draft.get("body_preview") or ""
            email_type = html.escape(str(draft.get("email_type", "email")).upper())

            st.markdown(
                f"""
                <div class="approval-card">
                    <span class="badge-pending">⏳ PENDING_HUMAN_APPROVAL · {email_type}</span>
                    <div style="margin-top:0.45rem; font-size:0.86rem; color:#CBD5E1;">
                        <strong>To:</strong> {recipient}<br/>
                        <strong>Subject:</strong> {subject}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("Read Full Draft Body", expanded=False):
                st.text(body)

            btn_col1, btn_col2 = st.columns(2)
            action_label = (
                "✅ Approve & Send (Simulated)"
                if demo_mode
                else "✅ Approve & Send (Live)"
            )
            with btn_col1:
                if st.button(
                    action_label,
                    key=f"approve_{did}_{idx}",
                    use_container_width=True,
                    type="primary",
                ):
                    _handle_approval_action(draft, "approve", demo_mode)
                    st.rerun()
            with btn_col2:
                if st.button(
                    "🗑️ Discard",
                    key=f"discard_{did}_{idx}",
                    use_container_width=True,
                ):
                    _handle_approval_action(draft, "discard", demo_mode)
                    st.rerun()

        for idx, draft in enumerate(reviewed_drafts):
            subject = html.escape(str(draft.get("subject", "(No Subject)")))
            status_txt = html.escape(str(draft.get("_effective_status", "APPROVED")))
            recipient_esc = html.escape(str(draft.get("recipient_group", "")))
            st.markdown(
                f"""
                <div class="approval-card approval-card-approved">
                    <span class="badge-approved">✅ {status_txt}</span>
                    <div style="margin-top:0.35rem; font-size:0.85rem; color:#CBD5E1;">
                        <strong>{subject}</strong> → {recipient_esc}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        # ---- Generated Artifacts ----
        st.markdown(
            '<div class="ops-section-header">📦 Generated Artifacts</div>',
            unsafe_allow_html=True,
        )

        if st.session_state.link_artifacts:
            with st.expander(
                f"🔗 Workspace Links ({len(st.session_state.link_artifacts)})",
                expanded=True,
            ):
                for link_item in st.session_state.link_artifacts:
                    label = link_item.get("label", "link").replace("_", " ").title()
                    url = link_item.get("value", "")
                    st.markdown(f"- **{label}:** [{url}]({url})")

        artifact_files = _discover_output_artifacts()
        if not artifact_files and not st.session_state.link_artifacts:
            st.caption(
                "Generated `.ics` invites, registration form schemas, and IEEE vTools Markdown reports will appear here."
            )

        for idx, file_path in enumerate(artifact_files):
            suffix = file_path.suffix.lower()
            try:
                content = file_path.read_text(encoding="utf-8")
            except OSError:
                continue

            if suffix == ".md":
                icon = "📝"
                mime = "text/markdown"
                kind_label = "IEEE vTools Report"
            elif suffix == ".ics":
                icon = "📅"
                mime = "text/calendar"
                kind_label = "Calendar Invite (.ics)"
            else:
                icon = "📋"
                mime = "application/json"
                kind_label = "Registration Form Schema"

            with st.expander(f"{icon} {kind_label}: `{file_path.name}`", expanded=(idx == 0)):
                if suffix == ".md":
                    st.markdown(content)
                elif suffix == ".json":
                    try:
                        st.json(json.loads(content))
                    except json.JSONDecodeError:
                        st.code(content, language="json")
                else:
                    st.code(content, language="text")

                st.download_button(
                    label=f"⬇️ Download {file_path.name}",
                    data=content,
                    file_name=file_path.name,
                    mime=mime,
                    key=f"dl_{file_path.name}_{idx}",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
