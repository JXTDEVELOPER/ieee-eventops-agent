# ⚡ IEEE EventOps Agent

**An autonomous, 100%-local AI agent that runs the paperwork of an IEEE Student Branch event — from calendar to vTools report — with a human approving every email.**
Track 1 · Event Intelligence — Agentic AI for IEEE

![local](https://img.shields.io/badge/LLM-100%25%20local%20(Ollama%20qwen3.5%3A4b)-00629B) ![no keys](https://img.shields.io/badge/cloud%20API%20keys-none-success) ![mode](https://img.shields.io/badge/runs%20offline-Demo%20Mode-informational)

---

## What it does

| Mission | The agent autonomously… |
|---|---|
| 🚀 **Pre-event** | checks calendar conflicts → picks a free slot when blocked → creates the Calendar + Meet invite → builds the IEEE registration form → drafts the announcement email |
| 📊 **Post-event** | analyzes the feedback CSV → computes IEEE-member vs guest metrics → writes a copy-paste-ready **IEEE vTools** report → drafts the thank-you email |

## The agentic workflow (real tool-calling, not a script)

```mermaid
flowchart LR
  A[Mission / chat prompt] --> B[🧠 Plan with local qwen3.5:4b]
  B --> C[🔧 Tool call]
  C --> D[⚙️ Tool result]
  D -->|re-plan on result: conflict? error? more work?| B
  D --> E{Email draft?}
  E -->|yes| F[🛡️ HUMAN GATE: edit + approve]
  F --> G[✅ Sent / simulated]
  B -->|all tools done| H[📄 Final summary]
```

* **Closed loop:** the model sees each tool result and decides the next step (e.g. resolves a detected calendar conflict by itself).
* **6 typed tools:** `check_calendar_conflicts` · `create_ieee_calendar_meet_event` · `create_ieee_registration_form` · `analyze_event_feedback` · `generate_vtools_event_report` · `draft_ieee_email`.
* **Self-recovery:** empty replies are nudged, tool errors are fed back to the model, bad argument types (`"90"` vs `90`) are coerced.
* **Deterministic guardrails around a small model:** the Branch Profile is injected into the prompt *and* enforced inside the tools, so even a wrong host name from the LLM can't reach an invite.
* **Execution Timeline in the UI** shows every step with timings: `PLAN → TOOL CALL` · `TOOL RESULT` · `HUMAN-IN-THE-LOOP GATE`.

## 🔒 Privacy advantage

* All inference runs on **your machine** through Ollama. Attendee names, emails, ratings and comments are **never sent to a cloud AI**.
* No API keys, no external database, no telemetry.
* **Demo Mode** is fully offline. **Live Mode** only talks to *your own* Google Workspace (Calendar, Forms, Docs, Gmail drafts) via OAuth.
* The agent **cannot send email**: it only creates drafts. A person must click *Approve & Send*.

## 🚀 3-step adoption guide for any IEEE unit

1. **Install** — `ollama pull qwen3.5:4b`, then `pip install -r requirements.txt`
2. **Set your Branch Profile** — in the sidebar enter *Branch name · Chapter/Society · ExCom coordinator · timezone* (click **Save as default**), or edit `.env`. Every invite, form, report and email is generated for *your* unit — no code edits.
3. **Run** — `streamlit run app.py` and press **Mission 1** or **Mission 2**. Upload your own Google-Forms feedback CSV (only an `Is_IEEE_Member` column is required). Add `credentials.json` + switch to *Live* when you want real Google resources.

## Quick start

```bash
git clone <this-repo> && cd IEEE-EVENTOPS-AGENT
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
ollama pull qwen3.5:4b          # make sure the Ollama app/service is running
copy .env.example .env          # optional (macOS/Linux: cp)
streamlit run app.py
```

## 2-minute demo script

1. Sidebar → **Branch Profile**: type any branch name → watch it appear in the header.
2. Click **🚀 Mission 1** → timeline shows the conflict detected, auto-resolved, invite/form/email created, then the **amber human gate**.
3. In the **Human-in-the-Loop** card, edit the subject/body → **Approve & Send** → audit trail saved (`human_edited`, `approved_by`).
4. Click **📊 Mission 2** → the **IEEE Metrics Snapshot** fills in live (members vs guests, ratings, chapters) → open the vTools report and `.ics` / form artifacts.

## Live Google Workspace mode (optional)

Create an OAuth *Desktop* client in Google Cloud (enable Calendar, Forms, Docs, Gmail APIs), save it as `credentials.json` in the project root, choose **Live Google Workspace Mode**. The first run opens a browser for consent (`token.json` is created locally). Both files are git-ignored.

## Project layout

```
app.py                  Streamlit Mission Control (metrics, timeline, approvals, branch profile)
agent.py                Ollama tool-calling loop (retry/continuation, timing trace, human-gate events)
tools/workspace_tools.py  6 tools + Branch Profile + Demo/Live implementations
data/sample_feedback.csv  Sample IEEE workshop feedback
outputs/                Generated .ics, form schemas, vTools reports, email drafts
```

## Troubleshooting

* **“Ollama Offline / Model Missing”** → start Ollama, run `ollama pull qwen3.5:4b`, press *Re-check Ollama*.
* **First request is slow** → the model loads once; it then stays warm (`keep_alive=30m`).
* **Timezone warning on Windows** → `pip install tzdata`.
