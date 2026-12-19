"""IEEE EventOps Agent — 100% Local Ollama Multi-Step Autonomous Agent.

Uses the official ``ollama`` Python SDK with a manual multi-turn tool-calling
loop to orchestrate IEEE Student Branch pre-event and post-event workflows
while capturing a structured execution trace, generated artifacts, and
human-in-the-loop approval gates.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from ollama import Client, ResponseError

from tools.workspace_tools import (
    TOOLS_REGISTRY,
    host_label,
    reset_branch_profile,
    sanitize_branch_profile,
    set_branch_profile,
)

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
MAX_AGENT_STEPS = 8

IEEE_SYSTEM_INSTRUCTION = """You are IEEE EventOps Agent, an autonomous operations assistant for IEEE Student Branches and Technical Chapters.

Operating Rules:
1. Plan silently, then invoke the required tools in logical sequence. Do NOT emit intermediate narration like "Now I'll..." between tool calls—call the next tool directly until every requested action is finished.
2. Never fabricate metrics, file paths, URLs, or tool results—only report exact values returned by tools.
3. Never auto-send emails. Always create drafts with PENDING_HUMAN_APPROVAL.

Workflow A — Pre-Event Planning:
- ALWAYS call `check_calendar_conflicts` first for the requested date, time, and duration.
- If a conflict exists, resolve it by selecting the suggested free alternate slot.
- Call `create_ieee_calendar_meet_event` to schedule the Calendar event and Google Meet link.
- Call `create_ieee_registration_form` (`include_ieee_fields=True`) to create the registration form.
- Call `draft_ieee_email` (`email_type="announcement"`) to draft an announcement email for human review.

Workflow B — Post-Event Intelligence & Reporting:
- ALWAYS call `analyze_event_feedback` first on the feedback CSV path.
- Inspect the returned quantitative metrics and qualitative comments.
- Call `generate_vtools_event_report` with a clear executive summary, key takeaways, exact metrics summary, and actionable recommendations.
- Call `draft_ieee_email` (`email_type="thank_you"`) to draft a thank-you email for attendees/speakers.

Keep your final answer crisp and structured, listing all key metrics, generated files/links, and pending email approvals.
"""


def _build_branch_context(profile: dict[str, str], demo_mode: bool) -> str:
    """Render the Branch Profile + today's date as a grounding block for the model.

    Small local models do not know today's date or who they work for, so these
    facts are injected explicitly (and enforced again inside the tools).
    """
    now = datetime.now()
    return (
        "\n\nBranch Profile (authoritative — use these exact values, never invent others):\n"
        f"- Student Branch: {profile['branch_name']}\n"
        f"- Chapter/Society: {profile['society']}\n"
        f"- ExCom Coordinator: {profile['coordinator']}\n"
        f"- Timezone: {profile['timezone']}\n"
        f"- Use host_chapter=\"{host_label(profile)}\" in every tool call that takes it.\n"
        f"- Today is {now.strftime('%A, %Y-%m-%d')}; resolve relative dates such as "
        "\"next Tuesday\" from this date and pass them to tools as YYYY-MM-DD.\n"
        f"- Workspace mode: {'Demo/Sandbox' if demo_mode else 'Live Google Workspace'}.\n"
        "- Write emails in the voice of the ExCom Coordinator for this branch."
    )


def _now_iso() -> str:
    """Return the current local timestamp formatted as ISO-8601 seconds."""
    return datetime.now().isoformat(timespec="seconds")


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Normalize Ollama tool-call arguments whether provided as dict or JSON string."""
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw": text}
    return {}


def _extract_artifacts_from_result(
    tool_name: str, result: dict[str, Any]
) -> list[dict[str, Any]]:
    """Extract generated file paths and URLs from a tool execution result."""
    artifacts: list[dict[str, Any]] = []
    if not isinstance(result, dict):
        return artifacts

    file_keys = ("ics_file_path", "schema_file_path", "file_path", "draft_file_path")
    url_keys = (
        "meet_link",
        "calendar_link",
        "form_url",
        "responses_sheet_url",
        "google_doc_url",
    )

    for key in file_keys:
        val = result.get(key)
        if val:
            artifacts.append(
                {
                    "kind": "file",
                    "label": key,
                    "value": str(val),
                    "tool": tool_name,
                }
            )

    for key in url_keys:
        val = result.get(key)
        if val:
            artifacts.append(
                {
                    "kind": "link",
                    "label": key,
                    "value": str(val),
                    "tool": tool_name,
                }
            )

    return artifacts


def _build_initial_messages(
    user_prompt: str,
    chat_history: list[Any] | None,
    extra_system_context: str = "",
) -> list[dict[str, Any]]:
    """Construct the initial Ollama messages list with system prompt and history."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": IEEE_SYSTEM_INSTRUCTION + extra_system_context}
    ]

    if chat_history:
        for item in chat_history:
            if not isinstance(item, dict):
                continue
            raw_role = str(item.get("role", "user")).strip().lower()
            role = "assistant" if raw_role in {"assistant", "model"} else "user"
            content = str(item.get("content", "")).strip()
            if content:
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": user_prompt})
    return messages


class IEEEEventOpsAgent:
    """Multi-step autonomous local Ollama agent for IEEE Student Branch EventOps."""

    def __init__(
        self,
        host: str | None = None,
        model: str | None = None,
        max_steps: int = MAX_AGENT_STEPS,
        on_step: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        self.host = (
            host or os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
        ).strip() or DEFAULT_OLLAMA_HOST
        self.model = (
            model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        ).strip() or DEFAULT_OLLAMA_MODEL
        self.max_steps = max_steps
        self.default_on_step = on_step
        self.client = Client(host=self.host, timeout=300.0)
        self._supports_think: bool = True

    def check_connection(self) -> tuple[bool, str]:
        """Verify that the local Ollama server is reachable and the target model is pulled."""
        try:
            listing = self.client.list()
        except Exception as exc:
            return (
                False,
                f"Cannot reach Ollama server at {self.host} ({type(exc).__name__}: {exc}). "
                "Make sure Ollama is running (`ollama serve` or launch the Ollama app).",
            )

        raw_models = getattr(listing, "models", None)
        if raw_models is None and isinstance(listing, dict):
            raw_models = listing.get("models", [])
        raw_models = raw_models or []

        available_names: list[str] = []
        for entry in raw_models:
            name = getattr(entry, "model", None) or getattr(entry, "name", None)
            if name is None and isinstance(entry, dict):
                name = entry.get("model") or entry.get("name")
            if name:
                available_names.append(str(name))

        target = self.model
        target_candidates = {target}
        if ":" not in target:
            target_candidates.add(f"{target}:latest")

        if any(m in target_candidates for m in available_names):
            return (
                True,
                f"Connected to Ollama at {self.host}; model '{self.model}' is ready.",
            )

        installed_preview = ", ".join(available_names[:10]) if available_names else "none"
        return (
            False,
            f"Connected to Ollama at {self.host}, but model '{self.model}' is not pulled. "
            f"Run `ollama pull {self.model}`. Installed models: {installed_preview}.",
        )

    def _chat(
        self,
        messages: list[Any],
        tools: list[Callable[..., Any]] | None = None,
    ) -> Any:
        """Invoke ``self.client.chat`` with ``think=False`` and clean fallback."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "options": {"num_ctx": 8192, "temperature": 0.2},
            "keep_alive": "30m",
        }
        if tools is not None:
            kwargs["tools"] = tools

        if self._supports_think:
            try:
                return self.client.chat(**kwargs, think=False)
            except TypeError:
                self._supports_think = False
            except ResponseError as exc:
                if "think" in str(exc).lower():
                    self._supports_think = False
                else:
                    raise

        return self.client.chat(**kwargs)

    def run(
        self,
        user_prompt: str,
        chat_history: list[Any] | None = None,
        demo_mode: bool = True,
        on_step: Callable[[dict[str, Any]], None] | None = None,
        branch_profile: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Execute the manual multi-turn tool-calling loop for a user request.

        Args:
            user_prompt: Natural-language task or query from the user.
            chat_history: Optional list of prior ``{"role": ..., "content": ...}`` turns.
            demo_mode: Whether workspace tools run in Demo Mode (True) or Live
                Google Workspace OAuth Mode (False).
            on_step: Optional callback invoked with each trace step dict in real time.
            branch_profile: Optional ``{branch_name, society, coordinator, timezone}``
                injected into the model context and enforced inside the tools.

        Returns:
            Dictionary containing ``final_response``, ``trace``, ``artifacts``,
            ``pending_approvals``, and ``model_used``.
        """
        step_callback = on_step or self.default_on_step

        trace: list[dict[str, Any]] = []
        artifacts: list[dict[str, Any]] = []
        pending_approvals: list[dict[str, Any]] = []
        step_counter = 0

        pending_llm_ms = 0.0  # model latency not yet attributed to an emitted step

        def emit_step(
            step_type: str,
            tool_name: str | None = None,
            args: dict[str, Any] | None = None,
            result: Any = None,
            duration_ms: float | None = None,
            note: str | None = None,
        ) -> dict[str, Any]:
            nonlocal step_counter
            step_counter += 1
            entry = {
                "step_number": step_counter,
                "type": step_type,
                "tool_name": tool_name,
                "args": args,
                "result": result,
                "timestamp": _now_iso(),
                "duration_ms": round(duration_ms, 1) if duration_ms is not None else None,
            }
            if note:
                entry["note"] = note
            trace.append(entry)
            if step_callback is not None:
                step_callback(entry)
            return entry

        profile = sanitize_branch_profile(branch_profile)
        messages = _build_initial_messages(
            user_prompt,
            chat_history,
            extra_system_context=_build_branch_context(profile, demo_mode),
        )
        tools_list = list(TOOLS_REGISTRY.values())
        profile_token = set_branch_profile(profile)

        prev_demo_env = os.environ.get("DEMO_MODE")
        os.environ["DEMO_MODE"] = "true" if demo_mode else "false"
        final_response = ""
        nudged_mid_workflow = False
        empty_retries = 0

        try:
            emit_step(
                step_type="context",
                args={
                    "branch_name": profile["branch_name"],
                    "society": profile["society"],
                    "coordinator": profile["coordinator"],
                    "timezone": profile["timezone"],
                    "mode": "DEMO" if demo_mode else "LIVE",
                    "model": self.model,
                },
                result="Branch Profile injected into agent context",
                duration_ms=0,
            )
            for _turn in range(self.max_steps):
                _t0 = time.perf_counter()
                response = self._chat(messages=messages, tools=tools_list)
                pending_llm_ms += (time.perf_counter() - _t0) * 1000.0
                msg = response.message

                tool_calls = list(getattr(msg, "tool_calls", None) or [])
                if not tool_calls:
                    candidate_text = (getattr(msg, "content", None) or "").strip()
                    if not candidate_text and empty_retries < 2 and _turn < self.max_steps - 1:
                        # Do not append empty assistant turns to messages; nudge model to continue.
                        empty_retries += 1
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Continue now: execute any remaining requested tool calls "
                                    "(such as `draft_ieee_email`) or provide the complete final summary."
                                ),
                            }
                        )
                        continue

                    has_prior_tools = any(s["type"] == "tool_call" for s in trace)
                    if (
                        has_prior_tools
                        and not nudged_mid_workflow
                        and len(candidate_text) < 200
                        and _turn < self.max_steps - 1
                    ):
                        nudged_mid_workflow = True
                        messages.append(msg)
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Do not stop yet—execute any remaining required tool calls "
                                    "(such as `draft_ieee_email` if requested), and then provide "
                                    "the complete final summary with all metrics, file paths, and pending approvals."
                                ),
                            }
                        )
                        continue

                    if candidate_text:
                        messages.append(msg)
                    final_response = candidate_text
                    emit_step(
                        step_type="assistant_response",
                        tool_name=None,
                        args={"model": self.model},
                        result=final_response,
                        duration_ms=pending_llm_ms,
                    )
                    pending_llm_ms = 0.0
                    break

                messages.append(msg)
                plan_note = (getattr(msg, "content", None) or "").strip()[:400] or None

                for tc_index, tc in enumerate(tool_calls):
                    fn_name = tc.function.name
                    tool_args = _parse_tool_arguments(tc.function.arguments)

                    # Model "planning" latency is attributed to the first call of a turn.
                    emit_step(
                        step_type="tool_call",
                        tool_name=fn_name,
                        args=tool_args,
                        result=None,
                        duration_ms=pending_llm_ms if tc_index == 0 else 0.0,
                        note=plan_note if tc_index == 0 else None,
                    )
                    pending_llm_ms = 0.0
                    _tool_t0 = time.perf_counter()

                    tool_fn = TOOLS_REGISTRY.get(fn_name)
                    if tool_fn is None:
                        tool_result: dict[str, Any] = {
                            "error": (
                                f"Unknown tool '{fn_name}'. "
                                f"Available tools: {list(TOOLS_REGISTRY.keys())}"
                            )
                        }
                    else:
                        try:
                            tool_result = tool_fn(**tool_args)
                        except Exception as exc:
                            tool_result = {
                                "error": f"Tool '{fn_name}' failed: {type(exc).__name__}: {exc}"
                            }

                    emit_step(
                        step_type="tool_result",
                        tool_name=fn_name,
                        args=tool_args,
                        result=tool_result,
                        duration_ms=(time.perf_counter() - _tool_t0) * 1000.0,
                    )

                    artifacts.extend(
                        _extract_artifacts_from_result(fn_name, tool_result)
                    )
                    if (
                        isinstance(tool_result, dict)
                        and tool_result.get("status") == "PENDING_HUMAN_APPROVAL"
                    ):
                        pending_approvals.append(tool_result)
                        emit_step(
                            step_type="approval_gate",
                            tool_name=fn_name,
                            args={
                                "draft_id": tool_result.get("draft_id"),
                                "recipient_group": tool_result.get("recipient_group"),
                                "subject": tool_result.get("subject"),
                            },
                            result={"status": "AWAITING_HUMAN_APPROVAL", "auto_sent": False},
                            duration_ms=0,
                        )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": fn_name,
                            "content": json.dumps(tool_result),
                        }
                    )
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Maximum tool iterations reached. Summarize everything "
                            "completed so far clearly, including all files and pending approvals."
                        ),
                    }
                )
                _t0 = time.perf_counter()
                summary_resp = self._chat(messages=messages, tools=None)
                pending_llm_ms += (time.perf_counter() - _t0) * 1000.0
                final_response = (
                    getattr(summary_resp.message, "content", None) or ""
                ).strip()
                emit_step(
                    step_type="assistant_response",
                    tool_name=None,
                    args={"model": self.model, "note": "max_steps_reached"},
                    result=final_response,
                    duration_ms=pending_llm_ms,
                )

        except ResponseError as exc:
            err_msg = (
                f"Ollama ResponseError (status {getattr(exc, 'status_code', 'unknown')}): "
                f"{getattr(exc, 'error', str(exc))}. "
                f"Verify that model '{self.model}' is pulled (`ollama pull {self.model}`) "
                "and supports tool calling."
            )
            final_response = err_msg
            emit_step(
                step_type="assistant_response",
                tool_name=None,
                args={"model": self.model, "error": True},
                result=err_msg,
            )
        except (ConnectionError, OSError) as exc:
            err_msg = (
                f"Could not connect to Ollama at {self.host} ({type(exc).__name__}: {exc}). "
                "Start the Ollama server (`ollama serve`) and try again."
            )
            final_response = err_msg
            emit_step(
                step_type="assistant_response",
                tool_name=None,
                args={"model": self.model, "error": True},
                result=err_msg,
            )
        except Exception as exc:
            err_msg = (
                f"Unexpected Ollama agent error ({type(exc).__name__}): {exc}. "
                f"Check that Ollama is running at {self.host} and '{self.model}' is available."
            )
            final_response = err_msg
            emit_step(
                step_type="assistant_response",
                tool_name=None,
                args={"model": self.model, "error": True},
                result=err_msg,
            )
        finally:
            reset_branch_profile(profile_token)
            if prev_demo_env is None:
                os.environ.pop("DEMO_MODE", None)
            else:
                os.environ["DEMO_MODE"] = prev_demo_env

        return {
            "final_response": final_response,
            "trace": trace,
            "artifacts": artifacts,
            "pending_approvals": pending_approvals,
            "model_used": self.model,
        }


if __name__ == "__main__":
    test_prompt = (
        "Analyze the feedback in data/sample_feedback.csv and generate our "
        "IEEE vTools report and thank-you email draft."
    )

    def _print_step(step: dict[str, Any]) -> None:
        print(
            f"[Step {step['step_number']}] {step['type'].upper()} "
            f"| tool={step['tool_name']} | time={step['timestamp']} "
            f"| {step.get('duration_ms')} ms"
        )
        if step["type"] == "tool_call":
            print("  args:", json.dumps(step["args"], indent=2))
        elif step["type"] == "tool_result":
            preview = json.dumps(step["result"])
            if len(preview) > 260:
                preview = preview[:260] + "..."
            print("  result:", preview)

    agent = IEEEEventOpsAgent()
    ok, status_msg = agent.check_connection()
    print("Connection Check:", ok, "-", status_msg)

    output = agent.run(
        user_prompt=test_prompt,
        chat_history=[],
        demo_mode=True,
        on_step=_print_step,
    )
    print("\n=== MODEL USED ===")
    print(output["model_used"])
    print("\n=== FINAL RESPONSE ===")
    print(output["final_response"])
    print("\n=== ARTIFACTS ===")
    print(json.dumps(output["artifacts"], indent=2))
    print("\n=== PENDING APPROVALS ===")
    print(json.dumps(output["pending_approvals"], indent=2))
