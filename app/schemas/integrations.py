from datetime import datetime, date
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

class ExtractedScheduleItem(BaseModel):
    item_type: str = Field(..., description="COMMITMENT, ROUTINE, or TASK")
    title: str = Field(..., min_length=1, max_length=255)
    day_of_week: Optional[str] = Field(None, description="e.g. Monday, Tuesday")
    start_time: Optional[str] = Field(None, description="HH:MM format, e.g. 10:00")
    end_time: Optional[str] = Field(None, description="HH:MM format, e.g. 11:30")
    estimated_duration: int = Field(60, gt=0, le=1440, description="Duration in minutes")
    location_or_link: Optional[str] = None
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    needs_clarification: bool = False
    clarification_prompt: Optional[str] = None

class MultimodalIntakeRequest(BaseModel):
    image_base64: Optional[str] = None
    raw_text: Optional[str] = None
    document_type: str = Field("timetable", description="timetable, syllabus, calendar_screenshot, todo_list")
    target_date: Optional[date] = None

class MultimodalIntakeResponse(BaseModel):
    document_type: str
    total_items_extracted: int
    high_confidence_count: int
    low_confidence_count: int
    extracted_items: List[ExtractedScheduleItem]
    review_message: str

class MultimodalCommitRequest(BaseModel):
    items: List[ExtractedScheduleItem]
    activate_as_routines: bool = True
    create_commitments: bool = True

class MultimodalCommitResponse(BaseModel):
    routines_created: int
    commitments_created: int
    tasks_created: int
    message: str

class CalendarConnectionRequest(BaseModel):
    provider: str = Field("google_calendar", description="google_calendar, apple_ical, outlook")
    account_email: str
    sync_mode: str = Field("import_only", description="import_only or two_way")
    calendar_id: str = "primary"

class CalendarConnectionResponse(BaseModel):
    id: str
    provider: str
    account_email: str
    sync_enabled: bool
    sync_mode: str
    last_synced_at: Optional[datetime] = None

class ExternalEventPayload(BaseModel):
    external_id: str
    title: str
    start_at: datetime
    end_at: datetime
    description: Optional[str] = None

class CalendarSyncTriggerRequest(BaseModel):
    connection_id: Optional[str] = None
    direction: Optional[str] = None # import, export, bidirectional
    mock_external_events: Optional[List[ExternalEventPayload]] = None

class CalendarSyncResponse(BaseModel):
    imported_commitments_count: int
    exported_blocks_count: int
    displaced_blocks_count: int
    conflict_detected: bool
    adaptation_action_id: Optional[str] = None
    sync_token: str
    message: str
