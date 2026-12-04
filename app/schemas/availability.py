from datetime import datetime, date
from typing import List, Optional
from pydantic import BaseModel, Field

class TimeInterval(BaseModel):
    start_at: datetime
    end_at: datetime
    duration_minutes: int
    is_usable_work: bool = True
    buffer_type: Optional[str] = None  # None, "TRANSITION", "DAILY_RECOVERY", "SLEEP"

class DayCapacity(BaseModel):
    target_date: date
    raw_free_minutes: int
    reserved_buffer_minutes: int
    usable_work_minutes: int
    occupied_task_minutes: int = 0
    remaining_usable_minutes: int = 0
    occupied_task_count: int = 0
    sleep_minutes: int
    committed_minutes: int
    free_intervals: List[TimeInterval]
    explainable_summary: str

class AvailabilityResponse(BaseModel):
    start_date: date
    end_date: date
    days: List[DayCapacity]
    total_raw_free_minutes: int
    total_reserved_buffer_minutes: int
    total_usable_work_minutes: int
