from calendar_tools import get_calendar_service

service = get_calendar_service()

print("Google Calendar authentication successful!")

calendar = service.calendars().get(
    calendarId="primary"
).execute()

print("Connected calendar:", calendar["summary"])
