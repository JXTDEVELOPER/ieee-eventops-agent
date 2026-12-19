"""IEEE EventOps Agent — Google Workspace & Demo Sandbox Tools.

Provides 6 strongly-typed tool functions for automating IEEE Student Branch
event operations across both Live Mode (Google Calendar, Forms, Docs, Gmail
via OAuth 2.0) and Demo/Sandbox Mode (full local execution writing real
downloadable artifacts into ``outputs/``).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from dotenv import load_dotenv

# Resolve project root reliably regardless of caller working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CREDENTIALS_PATH = PROJECT_ROOT / "credentials.json"
TOKEN_PATH = PROJECT_ROOT / "token.json"

load_dotenv(PROJECT_ROOT / ".env")


def _compute_demo_mode() -> bool:
    """Determine whether tools should run in Demo/Sandbox Mode.

    Defaults to True when ``credentials.json`` is missing or when ``DEMO_MODE``
    is unset/truthy. Live Mode requires ``DEMO_MODE=false`` and a valid
    ``credentials.json`` file.
    """
    if not CREDENTIALS_PATH.exists():
        return True
    env_val = os.getenv("DEMO_MODE")
    if env_val is None:
        return True
    return env_val.strip().lower() not in {"false", "0", "no", "off"}


DEMO_MODE: bool = _compute_demo_mode()
DEFAULT_TIMEZONE: str = os.getenv("EVENT_TIMEZONE", "Asia/Kolkata")

GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/forms.body",
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/gmail.compose",
]


def is_demo_mode() -> bool:
    """Return the active execution mode (True = Demo Mode, False = Live Mode)."""
    if not CREDENTIALS_PATH.exists():
        return True
    env_val = os.getenv("DEMO_MODE")
    if env_val is None:
        return DEMO_MODE
    return env_val.strip().lower() not in {"false", "0", "no", "off"}


def _slugify(text: str, max_length: int = 48) -> str:
    """Convert arbitrary text into a filesystem-safe lowercase slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (cleaned[:max_length].strip("_")) or "ieee_event"


def _short_token(seed: str, length: int = 10) -> str:
    """Generate a deterministic short alphanumeric token for simulated IDs/URLs."""
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:length]


def _parse_date_time(date_str: str, start_time: str) -> datetime:
    """Parse ``YYYY-MM-DD`` and ``HH:MM`` (or 12-hour ``H:MM AM/PM``) into a naive datetime."""
    date_part = datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
    time_clean = start_time.strip().upper()
    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p"):
        try:
            time_part = datetime.strptime(time_clean, fmt).time()
            return datetime.combine(date_part, time_part)
        except ValueError:
            continue
    raise ValueError(
        f"Invalid start_time '{start_time}'. Expected 24-hour 'HH:MM' (e.g., '14:00')."
    )


def _ensure_outputs_dir() -> Path:
    """Ensure the ``outputs/`` directory exists and return its Path."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUTS_DIR


def _resolve_project_path(raw_path: str) -> Path:
    """Resolve a path relative to project root when not already absolute."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def _get_google_credentials() -> Any:
    """Authenticate and return Google OAuth 2.0 user credentials for Live Mode."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    if not CREDENTIALS_PATH.exists():
        raise FileNotFoundError(
            f"Live Mode requires '{CREDENTIALS_PATH}', which was not found."
        )

    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), GOOGLE_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_PATH), GOOGLE_SCOPES
            )
            creds = flow.run_local_server(port=0)
        TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")

    return creds


def _build_google_service(api_name: str, version: str) -> Any:
    """Build an authenticated Google API client service."""
    from googleapiclient.discovery import build

    creds = _get_google_credentials()
    return build(api_name, version, credentials=creds)


# ---------------------------------------------------------------------------
# Tool 1: Calendar Conflict Checker
# ---------------------------------------------------------------------------


def check_calendar_conflicts(
    date_str: str,
    start_time: str,
    duration_minutes: int,
) -> dict[str, Any]:
    """Check whether the requested IEEE event time slot has any calendar conflicts.

    Args:
        date_str: Event date in ``YYYY-MM-DD`` format (e.g., ``"2026-12-22"``).
        start_time: Event start time in 24-hour ``HH:MM`` format (e.g., ``"18:00"``).
        duration_minutes: Planned duration of the event in minutes (e.g., ``90``).

    Returns:
        Structured dictionary with availability status, requested slot details,
        any detected conflicts, and an alternate slot suggestion if busy.
    """
    if duration_minutes <= 0:
        raise ValueError("duration_minutes must be a positive integer.")

    start_dt = _parse_date_time(date_str, start_time)
    end_dt = start_dt + timedelta(minutes=duration_minutes)
    normalized_start = start_dt.strftime("%H:%M")
    normalized_end = end_dt.strftime("%H:%M")

    requested_slot = {
        "date": start_dt.strftime("%Y-%m-%d"),
        "day_of_week": start_dt.strftime("%A"),
        "start_time": normalized_start,
        "end_time": normalized_end,
        "duration_minutes": duration_minutes,
        "timezone": DEFAULT_TIMEZONE,
    }

    if is_demo_mode():
        is_weekday = start_dt.weekday() < 5
        if is_weekday and normalized_start == "18:00":
            alt_start = start_dt + timedelta(hours=1)
            alt_end = alt_start + timedelta(minutes=duration_minutes)
            return {
                "mode": "DEMO",
                "status": "CONFLICT_DETECTED",
                "available": False,
                "requested_slot": requested_slot,
                "conflicts": [
                    {
                        "title": "ExCom Sync",
                        "date": start_dt.strftime("%Y-%m-%d"),
                        "start_time": "18:00",
                        "end_time": "19:00",
                        "calendar": "IEEE Student Branch Executive Committee",
                    }
                ],
                "suggested_alternate_slot": {
                    "date": alt_start.strftime("%Y-%m-%d"),
                    "day_of_week": alt_start.strftime("%A"),
                    "start_time": alt_start.strftime("%H:%M"),
                    "end_time": alt_end.strftime("%H:%M"),
                    "duration_minutes": duration_minutes,
                    "timezone": DEFAULT_TIMEZONE,
                },
                "message": (
                    "Conflict detected with 'ExCom Sync' (18:00-19:00 on a weekday). "
                    f"Suggested alternate slot: {alt_start.strftime('%Y-%m-%d')} "
                    f"{alt_start.strftime('%H:%M')}-{alt_end.strftime('%H:%M')}."
                ),
            }

        return {
            "mode": "DEMO",
            "status": "AVAILABLE",
            "available": True,
            "requested_slot": requested_slot,
            "conflicts": [],
            "suggested_alternate_slot": None,
            "message": (
                f"Slot {requested_slot['date']} {normalized_start}-{normalized_end} "
                "is available with no calendar conflicts."
            ),
        }

    # Live Mode: Query Google Calendar API
    service = _build_google_service("calendar", "v3")
    tz_offset = "+05:30" if DEFAULT_TIMEZONE == "Asia/Kolkata" else "Z"
    time_min = f"{start_dt.strftime('%Y-%m-%dT%H:%M:%S')}{tz_offset}"
    time_max = f"{end_dt.strftime('%Y-%m-%dT%H:%M:%S')}{tz_offset}"

    events_result = (
        service.events()
        .list(
            calendarId=os.getenv("GOOGLE_CALENDAR_ID", "primary"),
            timeMin=time_min,
            timeMax=time_max,
            singleEvents=True,
            orderBy="startTime",
        )
        .execute()
    )
    items = events_result.get("items", [])

    conflicts = [
        {
            "title": ev.get("summary", "Busy Event"),
            "start": ev.get("start", {}).get("dateTime") or ev.get("start", {}).get("date"),
            "end": ev.get("end", {}).get("dateTime") or ev.get("end", {}).get("date"),
            "event_id": ev.get("id"),
        }
        for ev in items
    ]

    if conflicts:
        alt_start = start_dt + timedelta(hours=1)
        alt_end = alt_start + timedelta(minutes=duration_minutes)
        return {
            "mode": "LIVE",
            "status": "CONFLICT_DETECTED",
            "available": False,
            "requested_slot": requested_slot,
            "conflicts": conflicts,
            "suggested_alternate_slot": {
                "date": alt_start.strftime("%Y-%m-%d"),
                "day_of_week": alt_start.strftime("%A"),
                "start_time": alt_start.strftime("%H:%M"),
                "end_time": alt_end.strftime("%H:%M"),
                "duration_minutes": duration_minutes,
                "timezone": DEFAULT_TIMEZONE,
            },
            "message": (
                f"Found {len(conflicts)} conflicting event(s). "
                f"Suggested alternate slot: {alt_start.strftime('%Y-%m-%d')} "
                f"{alt_start.strftime('%H:%M')}-{alt_end.strftime('%H:%M')}."
            ),
        }

    return {
        "mode": "LIVE",
        "status": "AVAILABLE",
        "available": True,
        "requested_slot": requested_slot,
        "conflicts": [],
        "suggested_alternate_slot": None,
        "message": (
            f"Slot {requested_slot['date']} {normalized_start}-{normalized_end} "
            "is available on Google Calendar."
        ),
    }


# ---------------------------------------------------------------------------
# Tool 2: Create Google Calendar + Meet Event (with .ics in Demo Mode)
# ---------------------------------------------------------------------------


def _escape_ics_text(value: str) -> str:
    """Escape special characters for RFC 5545 iCalendar text fields."""
    return (
        value.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def create_ieee_calendar_meet_event(
    title: str,
    date_str: str,
    start_time: str,
    duration_minutes: int,
    description: str,
    host_chapter: str,
) -> dict[str, Any]:
    """Create an IEEE Google Calendar event with an attached Google Meet link.

    In Demo Mode, writes a valid downloadable ``.ics`` calendar invite to
    ``outputs/`` and returns simulated Calendar and Meet URLs.

    Args:
        title: Title of the IEEE event (e.g., ``"Hands-on Agentic AI Workshop"``).
        date_str: Event date in ``YYYY-MM-DD`` format.
        start_time: Start time in 24-hour ``HH:MM`` format.
        duration_minutes: Event duration in minutes.
        description: Full event description and agenda.
        host_chapter: Organizing IEEE Student Branch or Society chapter name.

    Returns:
        Structured dictionary containing event metadata, Meet link, Calendar
        link, and ``ics_file_path`` (when generated).
    """
    if duration_minutes <= 0:
        raise ValueError("duration_minutes must be a positive integer.")

    start_dt = _parse_date_time(date_str, start_time)
    end_dt = start_dt + timedelta(minutes=duration_minutes)
    slug = _slugify(title)

    if is_demo_mode():
        _ensure_outputs_dir()
        token = _short_token(f"{title}-{date_str}-{start_time}-{host_chapter}", 12)
        meet_code = f"{token[:3]}-{token[3:7]}-{token[7:10]}"
        meet_link = f"https://meet.google.com/{meet_code}"
        calendar_link = f"https://calendar.google.com/calendar/event?eid=demo_{token}"

        ics_filename = f"ieee_event_{slug}_{start_dt.strftime('%Y%m%d')}.ics"
        ics_path = OUTPUTS_DIR / ics_filename

        full_description = (
            f"Host Chapter: {host_chapter}\n"
            f"Google Meet: {meet_link}\n\n"
            f"{description}"
        )
        dtstamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        dtstart = start_dt.strftime("%Y%m%dT%H%M%S")
        dtend = end_dt.strftime("%Y%m%dT%H%M%S")

        ics_content = "\r\n".join(
            [
                "BEGIN:VCALENDAR",
                "VERSION:2.0",
                "PRODID:-//IEEE EventOps Agent//Student Branch Automation//EN",
                "CALSCALE:GREGORIAN",
                "METHOD:PUBLISH",
                "BEGIN:VEVENT",
                f"UID:ieee-eventops-{token}@ieee.org",
                f"DTSTAMP:{dtstamp}",
                f"DTSTART:{dtstart}",
                f"DTEND:{dtend}",
                f"SUMMARY:{_escape_ics_text(title)}",
                f"DESCRIPTION:{_escape_ics_text(full_description)}",
                f"LOCATION:{_escape_ics_text(meet_link)}",
                f"ORGANIZER;CN={_escape_ics_text(host_chapter)}:mailto:eventops@ieee-demo.org",
                "STATUS:CONFIRMED",
                "END:VEVENT",
                "END:VCALENDAR",
                "",
            ]
        )
        ics_path.write_text(ics_content, encoding="utf-8")

        return {
            "mode": "DEMO",
            "status": "CREATED",
            "event_id": f"demo_evt_{token}",
            "title": title,
            "host_chapter": host_chapter,
            "date": start_dt.strftime("%Y-%m-%d"),
            "start_time": start_dt.strftime("%H:%M"),
            "end_time": end_dt.strftime("%H:%M"),
            "duration_minutes": duration_minutes,
            "timezone": DEFAULT_TIMEZONE,
            "meet_link": meet_link,
            "calendar_link": calendar_link,
            "ics_file_path": str(ics_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "message": f"Created Demo Calendar event '{title}' and saved invite to outputs/{ics_filename}.",
        }

    # Live Mode: Google Calendar API with Google Meet conference
    service = _build_google_service("calendar", "v3")
    request_id = _short_token(f"{title}-{date_str}-{start_time}", 16)
    event_body = {
        "summary": title,
        "description": f"Hosted by: {host_chapter}\n\n{description}",
        "start": {
            "dateTime": start_dt.strftime("%Y-%m-%dT%H:%M:%S"),
            "timeZone": DEFAULT_TIMEZONE,
        },
        "end": {
            "dateTime": end_dt.strftime("%Y-%m-%dT%H:%M:%S"),
            "timeZone": DEFAULT_TIMEZONE,
        },
        "conferenceData": {
            "createRequest": {
                "requestId": request_id,
                "conferenceSolutionKey": {"type": "hangoutsMeet"},
            }
        },
    }

    created = (
        service.events()
        .insert(
            calendarId=os.getenv("GOOGLE_CALENDAR_ID", "primary"),
            body=event_body,
            conferenceDataVersion=1,
        )
        .execute()
    )

    meet_link = created.get("hangoutLink") or ""
    if not meet_link:
        entry_points = created.get("conferenceData", {}).get("entryPoints", [])
        for ep in entry_points:
            if ep.get("entryPointType") == "video":
                meet_link = ep.get("uri", "")
                break

    return {
        "mode": "LIVE",
        "status": "CREATED",
        "event_id": created.get("id"),
        "title": title,
        "host_chapter": host_chapter,
        "date": start_dt.strftime("%Y-%m-%d"),
        "start_time": start_dt.strftime("%H:%M"),
        "end_time": end_dt.strftime("%H:%M"),
        "duration_minutes": duration_minutes,
        "timezone": DEFAULT_TIMEZONE,
        "meet_link": meet_link,
        "calendar_link": created.get("htmlLink"),
        "ics_file_path": None,
        "message": f"Created live Google Calendar event '{title}' with Google Meet.",
    }


# ---------------------------------------------------------------------------
# Tool 3: Create IEEE Registration Form
# ---------------------------------------------------------------------------


def create_ieee_registration_form(
    event_title: str,
    host_chapter: str,
    max_capacity: int,
    include_ieee_fields: bool = True,
) -> dict[str, Any]:
    """Create a pre-configured IEEE event registration Google Form.

    Includes standard IEEE registration fields: Full Name, Email,
    College/Organization, IEEE Membership Status (Yes/No), IEEE Member ID
    (optional), Chapter/Society, and Dietary/Accessibility or Topic
    Expectations.

    Args:
        event_title: Title of the event for registration.
        host_chapter: Hosting IEEE Student Branch or Society chapter.
        max_capacity: Maximum registration capacity for the event.
        include_ieee_fields: Whether to include IEEE membership, Member ID,
            and Chapter/Society questions (defaults to True).

    Returns:
        Structured dictionary with form metadata, field definitions, Form URL,
        linked Responses Sheet URL, and ``schema_file_path`` (in Demo Mode).
    """
    if max_capacity <= 0:
        raise ValueError("max_capacity must be a positive integer.")

    questions: list[dict[str, Any]] = [
        {"title": "Full Name", "type": "SHORT_TEXT", "required": True},
        {"title": "Email", "type": "SHORT_TEXT", "required": True},
        {"title": "College/Organization", "type": "SHORT_TEXT", "required": True},
    ]

    if include_ieee_fields:
        questions.extend(
            [
                {
                    "title": "IEEE Membership Status",
                    "type": "MULTIPLE_CHOICE",
                    "options": ["Yes", "No"],
                    "required": True,
                },
                {
                    "title": "IEEE Member ID (optional)",
                    "type": "SHORT_TEXT",
                    "required": False,
                },
                {
                    "title": "Chapter/Society",
                    "type": "SHORT_TEXT",
                    "required": False,
                },
            ]
        )

    questions.append(
        {
            "title": "Dietary/Accessibility Needs or Topic Expectations",
            "type": "PARAGRAPH_TEXT",
            "required": False,
        }
    )

    if is_demo_mode():
        _ensure_outputs_dir()
        slug = _slugify(event_title)
        token = _short_token(f"{event_title}-{host_chapter}-{max_capacity}", 12)
        form_id = f"demo_form_{token}"
        form_url = f"https://docs.google.com/forms/d/e/1FAIpQLSd_{token}/viewform"
        sheet_url = f"https://docs.google.com/spreadsheets/d/demo_sheet_{token}/edit"

        schema_filename = f"registration_form_{slug}.json"
        schema_path = OUTPUTS_DIR / schema_filename

        form_payload = {
            "form_id": form_id,
            "title": f"{event_title} — Registration",
            "description": (
                f"Official registration form hosted by {host_chapter}. "
                f"Maximum capacity: {max_capacity} participants."
            ),
            "host_chapter": host_chapter,
            "max_capacity": max_capacity,
            "include_ieee_fields": include_ieee_fields,
            "form_url": form_url,
            "responses_sheet_url": sheet_url,
            "questions": questions,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        schema_path.write_text(json.dumps(form_payload, indent=2), encoding="utf-8")

        return {
            "mode": "DEMO",
            "status": "CREATED",
            "form_id": form_id,
            "event_title": event_title,
            "host_chapter": host_chapter,
            "max_capacity": max_capacity,
            "include_ieee_fields": include_ieee_fields,
            "fields_count": len(questions),
            "fields": [q["title"] for q in questions],
            "form_url": form_url,
            "responses_sheet_url": sheet_url,
            "schema_file_path": str(schema_path.relative_to(PROJECT_ROOT)).replace(
                "\\", "/"
            ),
            "message": (
                f"Created IEEE registration form schema with {len(questions)} fields "
                f"at outputs/{schema_filename}."
            ),
        }

    # Live Mode: Google Forms API
    service = _build_google_service("forms", "v1")
    form_info = {
        "info": {
            "title": f"{event_title} — Registration",
            "documentTitle": f"{event_title} Registration ({host_chapter})",
        }
    }
    created_form = service.forms().create(body=form_info).execute()
    form_id = created_form["formId"]

    requests_batch: list[dict[str, Any]] = [
        {
            "updateFormInfo": {
                "info": {
                    "description": (
                        f"Hosted by {host_chapter}. Maximum capacity: {max_capacity} seats."
                    )
                },
                "updateMask": "description",
            }
        }
    ]

    for idx, q in enumerate(questions):
        if q["type"] == "MULTIPLE_CHOICE":
            question_def: dict[str, Any] = {
                "required": q["required"],
                "choiceQuestion": {
                    "type": "RADIO",
                    "options": [{"value": opt} for opt in q["options"]],
                },
            }
        else:
            question_def = {
                "required": q["required"],
                "textQuestion": {"paragraph": q["type"] == "PARAGRAPH_TEXT"},
            }

        requests_batch.append(
            {
                "createItem": {
                    "item": {
                        "title": q["title"],
                        "questionItem": {"question": question_def},
                    },
                    "location": {"index": idx},
                }
            }
        )

    service.forms().batchUpdate(
        formId=form_id, body={"requests": requests_batch}
    ).execute()

    refreshed = service.forms().get(formId=form_id).execute()
    return {
        "mode": "LIVE",
        "status": "CREATED",
        "form_id": form_id,
        "event_title": event_title,
        "host_chapter": host_chapter,
        "max_capacity": max_capacity,
        "include_ieee_fields": include_ieee_fields,
        "fields_count": len(questions),
        "fields": [q["title"] for q in questions],
        "form_url": refreshed.get("responderUri"),
        "responses_sheet_url": None,
        "schema_file_path": None,
        "message": f"Created live Google Form '{event_title} — Registration'.",
    }


# ---------------------------------------------------------------------------
# Tool 4: Analyze Post-Event Feedback CSV
# ---------------------------------------------------------------------------


def analyze_event_feedback(
    csv_path: str = "data/sample_feedback.csv",
) -> dict[str, Any]:
    """Analyze post-event feedback CSV and compute IEEE vTools metrics.

    Reads the feedback CSV using pandas and calculates attendance totals,
    IEEE member vs non-IEEE guest counts and percentages, average overall and
    usefulness ratings, chapter representation counts, and qualitative
    feedback lists.

    Args:
        csv_path: Path to the feedback CSV file (defaults to
            ``"data/sample_feedback.csv"``).

    Returns:
        Structured dictionary with exact quantitative vTools metrics and
        qualitative highlights and improvement suggestions.
    """
    resolved_path = _resolve_project_path(csv_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Feedback CSV not found at '{resolved_path}'.")

    df = pd.read_csv(resolved_path)
    total_attendees = int(len(df))

    if total_attendees == 0:
        return {
            "csv_path": str(resolved_path),
            "total_attendees": 0,
            "ieee_members_count": 0,
            "non_ieee_guests_count": 0,
            "ieee_ratio_percent": 0.0,
            "avg_overall_rating": 0.0,
            "avg_usefulness_rating": 0.0,
            "chapters_represented": {},
            "qualitative_highlights": [],
            "improvement_suggestions": [],
        }

    member_series = (
        df["Is_IEEE_Member"].fillna("").astype(str).str.strip().str.lower()
    )
    ieee_mask = member_series.isin({"yes", "true", "1", "y", "member"})
    ieee_members_count = int(ieee_mask.sum())
    non_ieee_guests_count = int(total_attendees - ieee_members_count)
    ieee_ratio_percent = round((ieee_members_count / total_attendees) * 100.0, 2)

    overall_scores = pd.to_numeric(df["Overall_Rating_1_to_5"], errors="coerce")
    usefulness_scores = pd.to_numeric(df["Session_Usefulness_1_to_5"], errors="coerce")

    avg_overall_rating = (
        round(float(overall_scores.mean()), 2) if not overall_scores.dropna().empty else 0.0
    )
    avg_usefulness_rating = (
        round(float(usefulness_scores.mean()), 2)
        if not usefulness_scores.dropna().empty
        else 0.0
    )

    chapters_series = (
        df["Branch_or_Chapter"]
        .fillna("Unspecified")
        .astype(str)
        .str.strip()
        .replace("", "Unspecified")
    )
    chapters_represented = {
        str(k): int(v) for k, v in chapters_series.value_counts().to_dict().items()
    }

    qualitative_highlights = [
        str(item).strip()
        for item in df["What_Worked_Well"].dropna().tolist()
        if str(item).strip()
    ]
    improvement_suggestions = [
        str(item).strip()
        for item in df["Suggestions_for_Improvement"].dropna().tolist()
        if str(item).strip()
    ]

    return {
        "csv_path": csv_path,
        "total_attendees": total_attendees,
        "ieee_members_count": ieee_members_count,
        "non_ieee_guests_count": non_ieee_guests_count,
        "ieee_ratio_percent": ieee_ratio_percent,
        "avg_overall_rating": avg_overall_rating,
        "avg_usefulness_rating": avg_usefulness_rating,
        "chapters_represented": chapters_represented,
        "qualitative_highlights": qualitative_highlights,
        "improvement_suggestions": improvement_suggestions,
    }


# ---------------------------------------------------------------------------
# Tool 5: Generate IEEE vTools Event Report
# ---------------------------------------------------------------------------


def generate_vtools_event_report(
    event_title: str,
    host_chapter: str,
    event_date: str,
    metrics_summary: str,
    executive_summary: str,
    key_takeaways: str,
    recommendations: str,
) -> dict[str, Any]:
    """Generate a copy-paste-ready IEEE vTools Event Report in Markdown.

    Saves the report to ``outputs/vtools_report_<slug>.md`` and, in Live Mode,
    also creates a formatted Google Doc via the Google Docs API.

    Args:
        event_title: Official title of the IEEE event.
        host_chapter: Organizing IEEE Student Branch or Society chapter.
        event_date: Date of the event (e.g., ``"2026-12-19"``).
        metrics_summary: Quantitative attendance and rating metrics summary
            (IEEE vs Non-IEEE counts, ratios, average ratings, chapters).
        executive_summary: High-level narrative overview of the event outcomes.
        key_takeaways: Synthesized participant feedback highlights and themes.
        recommendations: Concrete action items and improvements for the next event.

    Returns:
        Structured dictionary with report file path, preview text, status,
        and Google Doc URL (in Live Mode).
    """
    _ensure_outputs_dir()
    slug = _slugify(event_title)
    report_filename = f"vtools_report_{slug}.md"
    report_path = OUTPUTS_DIR / report_filename

    report_markdown = f"""# IEEE vTools Event Report — {event_title}

## Event Metadata
- **Event Title:** {event_title}
- **Host Chapter / Student Branch:** {host_chapter}
- **Event Date:** {event_date}
- **Report Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Attendance Breakdown (IEEE vs Non-IEEE)
{metrics_summary.strip()}

## Executive Summary
{executive_summary.strip()}

## Participant Feedback Analysis
{key_takeaways.strip()}

## Action Items for Next Event
{recommendations.strip()}
"""

    report_path.write_text(report_markdown, encoding="utf-8")
    rel_path = str(report_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    preview = report_markdown[:800] + ("..." if len(report_markdown) > 800 else "")

    if is_demo_mode():
        return {
            "mode": "DEMO",
            "status": "GENERATED",
            "event_title": event_title,
            "host_chapter": host_chapter,
            "event_date": event_date,
            "file_path": rel_path,
            "google_doc_url": None,
            "preview": preview,
            "message": f"Generated IEEE vTools Event Report at {rel_path}.",
        }

    # Live Mode: Create a Google Doc with the report contents
    docs_service = _build_google_service("docs", "v1")
    doc = (
        docs_service.documents()
        .create(body={"title": f"IEEE vTools Report - {event_title} ({event_date})"})
        .execute()
    )
    doc_id = doc["documentId"]
    docs_service.documents().batchUpdate(
        documentId=doc_id,
        body={
            "requests": [
                {
                    "insertText": {
                        "location": {"index": 1},
                        "text": report_markdown,
                    }
                }
            ]
        },
    ).execute()

    doc_url = f"https://docs.google.com/document/d/{doc_id}/edit"
    return {
        "mode": "LIVE",
        "status": "GENERATED",
        "event_title": event_title,
        "host_chapter": host_chapter,
        "event_date": event_date,
        "file_path": rel_path,
        "google_doc_url": doc_url,
        "preview": preview,
        "message": f"Generated IEEE vTools Report at {rel_path} and Google Doc {doc_url}.",
    }


# ---------------------------------------------------------------------------
# Tool 6: Draft IEEE Email (Human-in-the-Loop Safety Gate)
# ---------------------------------------------------------------------------


def draft_ieee_email(
    recipient_group: str,
    subject: str,
    body: str,
    email_type: str = "announcement",
) -> dict[str, Any]:
    """Create an email draft for human review without ever auto-sending.

    In Live Mode, saves a Gmail draft via the Gmail API. In Demo Mode, writes
    a formatted draft JSON file to ``outputs/``. Always returns
    ``status="PENDING_HUMAN_APPROVAL"``.

    Args:
        recipient_group: Target audience description or email list
            (e.g., ``"Workshop Attendees (18 participants)"``).
        subject: Email subject line.
        body: Full email body text.
        email_type: Category of email, such as ``"announcement"``,
            ``"thank_you"``, or ``"follow_up"``.

    Returns:
        Structured dictionary with draft details and
        ``"status": "PENDING_HUMAN_APPROVAL"``.
    """
    _ensure_outputs_dir()
    slug = _slugify(f"{email_type}_{subject}")
    token = _short_token(f"{recipient_group}-{subject}-{email_type}", 10)

    if is_demo_mode():
        draft_filename = f"email_draft_{slug}.json"
        draft_path = OUTPUTS_DIR / draft_filename
        draft_payload = {
            "draft_id": f"demo_draft_{token}",
            "status": "PENDING_HUMAN_APPROVAL",
            "auto_sent": False,
            "email_type": email_type,
            "recipient_group": recipient_group,
            "subject": subject,
            "body": body,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        draft_path.write_text(json.dumps(draft_payload, indent=2), encoding="utf-8")
        rel_path = str(draft_path.relative_to(PROJECT_ROOT)).replace("\\", "/")

        return {
            "mode": "DEMO",
            "status": "PENDING_HUMAN_APPROVAL",
            "auto_sent": False,
            "draft_id": draft_payload["draft_id"],
            "email_type": email_type,
            "recipient_group": recipient_group,
            "subject": subject,
            "body_preview": body[:300] + ("..." if len(body) > 300 else ""),
            "draft_file_path": rel_path,
            "message": (
                f"Email draft saved to {rel_path}. "
                "Status is PENDING_HUMAN_APPROVAL — not sent."
            ),
        }

    # Live Mode: Create Gmail Draft (never sends automatically)
    gmail_service = _build_google_service("gmail", "v1")
    mime_msg = EmailMessage()
    mime_msg["Subject"] = subject
    if "@" in recipient_group:
        mime_msg["To"] = recipient_group
    mime_msg.set_content(f"[Target Group: {recipient_group}]\n\n{body}")

    encoded_message = base64.urlsafe_b64encode(mime_msg.as_bytes()).decode("utf-8")
    created_draft = (
        gmail_service.users()
        .drafts()
        .create(userId="me", body={"message": {"raw": encoded_message}})
        .execute()
    )

    return {
        "mode": "LIVE",
        "status": "PENDING_HUMAN_APPROVAL",
        "auto_sent": False,
        "draft_id": created_draft.get("id"),
        "email_type": email_type,
        "recipient_group": recipient_group,
        "subject": subject,
        "body_preview": body[:300] + ("..." if len(body) > 300 else ""),
        "draft_file_path": None,
        "message": (
            "Created Gmail draft (ID: "
            f"{created_draft.get('id')}). Status is PENDING_HUMAN_APPROVAL — not sent."
        ),
    }


TOOLS_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "check_calendar_conflicts": check_calendar_conflicts,
    "create_ieee_calendar_meet_event": create_ieee_calendar_meet_event,
    "create_ieee_registration_form": create_ieee_registration_form,
    "analyze_event_feedback": analyze_event_feedback,
    "generate_vtools_event_report": generate_vtools_event_report,
    "draft_ieee_email": draft_ieee_email,
}


if __name__ == "__main__":
    print(f"Active Mode: {'DEMO' if is_demo_mode() else 'LIVE'}")
    print("Registered Tools:", ", ".join(TOOLS_REGISTRY.keys()))
    print("\n--- Running analyze_event_feedback() ---")
    feedback_metrics = analyze_event_feedback()
    print(json.dumps(feedback_metrics, indent=2))
