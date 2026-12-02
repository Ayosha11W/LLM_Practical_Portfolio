import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from langchain_core.tools import tool


# Google Calendar permissions
SCOPES = [
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/calendar.readonly"
]

TIMEZONE = ZoneInfo("Asia/Colombo")


# 1. Google Authentication
def get_calendar_service():

    creds = None

    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file(
            "token.json", SCOPES
        )

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())

    if not creds or not creds.valid:

        flow = InstalledAppFlow.from_client_secrets_file(
            "credentials.json", SCOPES
        )

        creds = flow.run_local_server(port=0)

    with open("token.json", "w") as token:
        token.write(creds.to_json())

    service = build(
        "calendar",
        "v3",
        credentials=creds
    )

    return service


# 2. Create Calendar Event Tool
@tool
def create_calendar_event(
    title: str,
    date: str,
    start_time: str,
    end_time: str,
    description: str = ""
) -> str:
    """
    Create a new Google Calendar event.

    Date format: YYYY-MM-DD
    Time format: HH:MM (24-hour format)
    """

    try:

        start = datetime.strptime(
            f"{date} {start_time}",
            "%Y-%m-%d %H:%M"
        ).replace(tzinfo=TIMEZONE)

        end = datetime.strptime(
            f"{date} {end_time}",
            "%Y-%m-%d %H:%M"
        ).replace(tzinfo=TIMEZONE)

        if end <= start:
            return "End time must be after start time."

        service = get_calendar_service()

        event = {
            "summary": title,
            "description": description,
            "start": {
                "dateTime": start.isoformat(),
                "timeZone": "Asia/Colombo"
            },
            "end": {
                "dateTime": end.isoformat(),
                "timeZone": "Asia/Colombo"
            }
        }

        created_event = service.events().insert(
            calendarId="primary",
            body=event
        ).execute()

        return (
            "Event created successfully: "
            + created_event.get("htmlLink", "")
        )

    except Exception as e:
        return f"Calendar event creation failed: {e}"


# 3. Check Today's Schedule Tool
@tool
def check_today_schedule() -> str:
    """Retrieve today's events from Google Calendar."""

    try:

        service = get_calendar_service()

        now = datetime.now(TIMEZONE)

        start_of_day = now.replace(
            hour=0, minute=0, second=0, microsecond=0
        )

        end_of_day = start_of_day + timedelta(days=1)

        events_result = service.events().list(
            calendarId="primary",
            timeMin=start_of_day.isoformat(),
            timeMax=end_of_day.isoformat(),
            maxResults=50,
            singleEvents=True,
            orderBy="startTime"
        ).execute()

        events = events_result.get("items", [])

        if not events:
            return "There are no events scheduled for today."

        schedule = []

        for event in events:

            start = event["start"].get(
                "dateTime",
                event["start"].get("date")
            )

            schedule.append(
                f"Event: {event.get('summary', 'No title')}\n"
                f"Start: {start}"
            )

        return "\n\n".join(schedule)

    except Exception as e:
        return f"Calendar schedule retrieval failed: {e}"
