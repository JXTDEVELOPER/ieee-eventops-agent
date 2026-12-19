# ⚡ IEEE EventOps Agent

**100% Local, Privacy-First Autonomous Operations Agent for IEEE Student Branches & Technical Chapters — Built for *Agentic AI for IEEE* (IEEE CS Kerala Chapter · IEEE YESS 2026, Track 1: Event Intelligence).**

---

## 🎯 The IEEE Problem

Student Branch officers and chapter volunteers spend hours context-switching across disconnected tools for every single workshop or technical talk:
- Checking **Google Calendar** manually for ExCom or chapter schedule conflicts
- Spinning up **Google Meet** links and **Google Forms** with IEEE Member ID & Society fields
- Exporting **Sheets/CSV** feedback after the event to tally **IEEE vs. Non-IEEE** attendance ratios
- Writing **IEEE vTools Event Reports** from scratch and drafting follow-up / thank-you emails in **Gmail**

---

## 🤖 Agentic Solution & Privacy Advantage

**IEEE EventOps Agent** replaces that manual busywork with an autonomous multi-step tool-calling agent (not a static chatbot) that plans, executes, and verifies end-to-end event workflows:

- **Pre-Event Autonomy:** Checks calendar availability first (`check_calendar_conflicts`), automatically resolves conflicts using the suggested free slot (e.g., avoiding weekday `18:00` ExCom Sync collisions), creates the Calendar + Meet invite (`create_ieee_calendar_meet_event`), builds an IEEE-ready registration form (`create_ieee_registration_form`), and drafts the outreach email.
- **Post-Event Intelligence:** Analyzes feedback CSVs with `pandas` (`analyze_event_feedback`) to compute exact IEEE vs. Non-IEEE ratios, chapter breakdowns, and average ratings, synthesizes takeaways and recommendations, and writes a copy-paste-ready **IEEE vTools Event Report** (`generate_vtools_event_report`).
- **Human-in-the-Loop Safety Gate:** `draft_ieee_email` always creates drafts in `PENDING_HUMAN_APPROVAL` status—the agent **never auto-sends emails** without explicit officer sign-off in the Mission Control UI.
- **100% Local & Privacy-First (`Ollama` + `qwen3.5:4b`):** Runs completely offline on local hardware via Ollama. Student Branches incur **zero LLM API costs**, and sensitive attendee PII (IEEE Member IDs, emails, feedback comments) **never leaves the branch's machine**.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U["IEEE Officer / User"] --> UI["Streamlit Mission Control (app.py)"]
    UI --> AG["Local Ollama Agent Loop (agent.py · qwen3.5:4b)"]
    AG --> WT["Workspace Tools (tools/workspace_tools.py)"]
    WT --> CAL["Calendar & Meet (.ics / Google Calendar)"]
    WT --> FRM["IEEE Registration Form (.json / Google Forms)"]
    WT --> REP["IEEE vTools Report (.md / Google Docs)"]
    WT --> HITL["Email Draft Gate (PENDING_HUMAN_APPROVAL)"]
    HITL -->|"Officer Approves or Discards"| UI
```

---

## 🛠️ Tech Stack & Credits

- **Local LLM & Agent SDK:** [Ollama](https://ollama.com/) (`qwen3.5:4b`) via the official `ollama` Python SDK
- **Frontend Mission Control:** [Streamlit](https://streamlit.io/) (`app.py`) with live `st.status` tool-trace streaming
- **Data & Analytics:** `pandas` for deterministic IEEE vTools metrics computation
- **Workspace Integrations:** `google-api-python-client`, `google-auth-oauthlib`, `google-auth-httplib2` (with full local **Demo / Sandbox Mode** fallback)
- **Built for:** *Agentic AI for IEEE* Hackathon — **IEEE Computer Society Kerala Chapter (IEEE YESS 2026)**

---

## 🚀 Quickstart Setup

### 1. Install Ollama & Pull `qwen3.5:4b`
Download and start [Ollama](https://ollama.com/download), then pull the local model:
```bash
ollama pull qwen3.5:4b
```

### 2. Clone, Create Virtual Environment & Install Dependencies
```bash
git clone https://github.com/JXTDEVELOPER/ieee-eventops-agent.git
cd ieee-eventops-agent
python -m venv .venv
```

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 3. Launch Streamlit Mission Control
```bash
streamlit run app.py
```
On Windows without activating the venv:
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

#### Switching to Live Google Workspace Mode (Optional)
By default, the app runs in **Demo / Sandbox Mode** (`DEMO_MODE=true`), generating real downloadable `.ics`, `.json`, and `.md` artifacts in `outputs/` with zero OAuth setup. To connect your real Google Calendar, Forms, Docs, and Gmail:
1. Place your Google Cloud OAuth 2.0 Desktop client file as `credentials.json` in the project root.
2. Set `DEMO_MODE=false` in `.env` (or toggle **Live Google Workspace Mode** in the Streamlit sidebar) and complete the local OAuth sign-in (`token.json` will be cached locally and excluded by `.gitignore`).

---

## 📄 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
