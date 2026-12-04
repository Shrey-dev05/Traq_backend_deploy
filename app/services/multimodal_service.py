import re
import uuid
import base64
from datetime import datetime, date, time, timedelta, timezone
from typing import List, Dict, Any, Optional
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.user import User
from app.models.routine import RoutineItem
from app.models.commitment import Commitment
from app.models.task import Task
from app.schemas.integrations import (
    ExtractedScheduleItem,
    MultimodalIntakeResponse,
    MultimodalCommitResponse,
)

class MultimodalIntakeService:
    """
    Multimodal Timetable & Schedule Intake Engine.
    Processes timetable images, syllabus text, and schedule screenshots.
    Outputs structured candidate items with confidence scoring and human-in-the-loop review.
    """

    DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    def parse_text_or_ocr(self, text: str, doc_type: str = "timetable") -> List[ExtractedScheduleItem]:
        """
        Extracts schedule candidate items from text lines / OCR dumps.
        Handles patterns like:
        - "CS101 Algorithms - Mon, Wed, Fri 10:00 AM - 11:30 AM Room 402"
        - "Physics Lab: Tuesday 2:00 PM - 5:00 PM"
        - "Team Standup at 9:30 AM every weekday"
        - "Project presentation Friday at 3 PM for 2 hours"
        """
        lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
        items: List[ExtractedScheduleItem] = []

        for line in lines:
            extracted = self._parse_single_line(line, doc_type)
            if extracted:
                items.extend(extracted)

        # Fallback if line-by-line parsing yielded nothing
        if not items and text.strip():
            items.append(ExtractedScheduleItem(
                item_type="TASK",
                title=text.strip()[:80],
                day_of_week="Monday",
                start_time="09:00",
                end_time="10:00",
                estimated_duration=60,
                confidence_score=0.5,
                needs_clarification=True,
                clarification_prompt="Could not unambiguously extract times and days. Please review start/end times."
            ))

        return items

    def _parse_single_line(self, line: str, doc_type: str) -> List[ExtractedScheduleItem]:
        results = []
        lower = line.lower()

        # 1. Detect Days of week
        matched_days = []
        # Check abbreviations MWF, TTh
        if re.search(r"\b(mwf|m/w/f)\b", lower):
            matched_days = ["Monday", "Wednesday", "Friday"]
        elif re.search(r"\b(tth|t/th)\b", lower):
            matched_days = ["Tuesday", "Thursday"]
        elif re.search(r"\bweekdays\b", lower):
            matched_days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
        else:
            for day in self.DAYS:
                if re.search(rf"\b{day[:3]}(?:day)?(?:s)?\b", lower, flags=re.IGNORECASE):
                    matched_days.append(day)

        # 2. Detect Time Range (e.g. 10:00 AM - 11:30 AM, 14:00-15:30, 2pm - 4pm)
        time_range_m = re.search(
            r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s*(?:-|to)\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)",
            lower
        )

        start_time_str = "09:00"
        end_time_str = "10:00"
        duration_mins = 60
        confidence = 0.9

        if time_range_m:
            raw_s, raw_e = time_range_m.group(1), time_range_m.group(2)
            sh, sm = self._normalize_time(raw_s)
            eh, em = self._normalize_time(raw_e)
            start_time_str = f"{sh:02d}:{sm:02d}"
            end_time_str = f"{eh:02d}:{em:02d}"
            duration_mins = (eh * 60 + em) - (sh * 60 + sm)
            if duration_mins <= 0:
                duration_mins = 60
        else:
            # Single time (e.g. at 3:00 PM)
            single_m = re.search(r"(?:at|from)\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", lower)
            if single_m:
                sh, sm = self._normalize_time(single_m.group(1))
                start_time_str = f"{sh:02d}:{sm:02d}"
                eh = (sh + 1) % 24
                end_time_str = f"{eh:02d}:{sm:02d}"
                confidence = 0.75
            else:
                confidence = 0.55

        # 3. Clean Title
        # Remove time expressions and day names from title
        clean_title = re.sub(
            r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s*(?:-|to)\s*\d{1,2}(?::\d{2})?\s*(?:am|pm)?)|(at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)",
            "",
            line,
            flags=re.IGNORECASE
        )
        for day in self.DAYS:
            clean_title = re.sub(rf"\b{day[:3]}(?:day)?(?:s)?\b", "", clean_title, flags=re.IGNORECASE)
        clean_title = re.sub(r"\b(mwf|tth|weekdays|room\s*\d+|am|pm)\b", "", clean_title, flags=re.IGNORECASE)
        clean_title = clean_title.strip(" -:;,")
        if not clean_title or len(clean_title) < 3:
            clean_title = line[:50]

        # Classification: Routine vs Commitment vs Task
        if doc_type in ["timetable", "syllabus"] or len(matched_days) > 1:
            item_type = "ROUTINE"
        elif any(w in lower for w in ["meeting", "appointment", "doctor", "dentist", "flight"]):
            item_type = "COMMITMENT"
        else:
            item_type = "ROUTINE" if matched_days else "TASK"

        needs_clarification = confidence < 0.8
        clarification = "Verify time & days before confirming" if needs_clarification else None

        days_to_add = matched_days if matched_days else ["Monday"]
        for d in days_to_add:
            results.append(ExtractedScheduleItem(
                item_type=item_type,
                title=clean_title,
                day_of_week=d,
                start_time=start_time_str,
                end_time=end_time_str,
                estimated_duration=duration_mins,
                confidence_score=confidence,
                needs_clarification=needs_clarification,
                clarification_prompt=clarification
            ))

        return results

    def _normalize_time(self, raw: str) -> tuple[int, int]:
        raw = raw.strip().lower()
        m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", raw)
        if not m:
            return 9, 0
        h = int(m.group(1))
        mins = int(m.group(2) or 0)
        meridiem = m.group(3)
        if meridiem == "pm" and h < 12:
            h += 12
        elif meridiem == "am" and h == 12:
            h = 0
        return h, mins

    async def process_intake(
        self,
        request_text: Optional[str],
        image_base64: Optional[str],
        doc_type: str = "timetable"
    ) -> MultimodalIntakeResponse:
        text_content = (request_text or "").strip()
        if not text_content:
            if image_base64:
                raise ValueError(
                    "Image-only OCR extraction is not configured. Please paste the schedule or syllabus text so TraQ can extract it accurately."
                )
            raise ValueError("Provide schedule or syllabus text to extract items.")

        items = self.parse_text_or_ocr(text_content, doc_type)
        high_conf = sum(1 for i in items if i.confidence_score >= 0.8)
        low_conf = len(items) - high_conf

        return MultimodalIntakeResponse(
            document_type=doc_type,
            total_items_extracted=len(items),
            high_confidence_count=high_conf,
            low_confidence_count=low_conf,
            extracted_items=items,
            review_message=f"Extracted {len(items)} items ({high_conf} confident, {low_conf} need review)."
        )

    async def commit_extracted_items(
        self,
        db: AsyncSession,
        user: User,
        items: List[ExtractedScheduleItem],
        activate_as_routines: bool = True,
        create_commitments: bool = True
    ) -> MultimodalCommitResponse:
        routines_count = 0
        commitments_count = 0
        tasks_count = 0

        # Group routine items by title and start/end time to collect days_of_week
        routine_groups: Dict[str, Dict[str, Any]] = {}

        def _parse_hhmm(raw: Optional[str], fallback: str) -> tuple[int, int]:
            val = (raw or fallback).strip()
            parts = val.split(":")
            if len(parts) != 2:
                raise ValueError(f"Invalid HH:MM time: {val}")
            h, m = int(parts[0]), int(parts[1])
            if not (0 <= h <= 23 and 0 <= m <= 59):
                raise ValueError(f"Out-of-range HH:MM time: {val}")
            return h, m

        for item in items:
            if item.item_type == "ROUTINE" and activate_as_routines:
                sh, sm = _parse_hhmm(item.start_time, "09:00")
                eh, em = _parse_hhmm(item.end_time, "10:00")
                st_norm = f"{sh:02d}:{sm:02d}"
                et_norm = f"{eh:02d}:{em:02d}"
                if st_norm == et_norm:
                    raise ValueError(f"Routine start_time and end_time cannot be equal ({st_norm})")
                key = f"{item.title}_{st_norm}_{et_norm}"
                if key not in routine_groups:
                    routine_groups[key] = {
                        "title": item.title,
                        "start_time": st_norm,
                        "end_time": et_norm,
                        "days": []
                    }
                if item.day_of_week and item.day_of_week not in routine_groups[key]["days"]:
                    routine_groups[key]["days"].append(item.day_of_week)

            elif item.item_type == "COMMITMENT" and create_commitments:
                # Create a fixed commitment for the upcoming instance of that day
                t_date = self._next_date_for_day(item.day_of_week or "Monday")
                sh, sm = _parse_hhmm(item.start_time, "09:00")
                eh, em = _parse_hhmm(item.end_time, "10:00")
                start_dt = datetime.combine(t_date, time(sh, sm), tzinfo=timezone.utc)
                end_dt = datetime.combine(t_date, time(eh, em), tzinfo=timezone.utc)
                if end_dt <= start_dt:
                    end_dt += timedelta(days=1)

                comm = Commitment(
                    user_id=user.id,
                    title=item.title,
                    start_at=start_dt,
                    end_at=end_dt,
                    commitment_type="FIXED_APPOINTMENT",
                    source="multimodal_ocr"
                )
                db.add(comm)
                commitments_count += 1

            elif item.item_type == "TASK":
                task = Task(
                    user_id=user.id,
                    title=item.title,
                    estimated_duration=item.estimated_duration,
                    remaining_effort=item.estimated_duration,
                    min_session_duration=30,
                    cognitive_load="medium",
                    priority="P2",
                    status="inbox"
                )
                db.add(task)
                tasks_count += 1

        # Persist routines
        day_map = {
            "Sunday": 0, "Monday": 1, "Tuesday": 2, "Wednesday": 3,
            "Thursday": 4, "Friday": 5, "Saturday": 6
        }
        for g in routine_groups.values():
            target_days = g["days"] if g["days"] else [None]
            for day_name in target_days:
                mapped_day = None if day_name is None else day_map.get(day_name, 1)
                r = RoutineItem(
                    user_id=user.id,
                    name=g["title"],
                    day_of_week=mapped_day,
                    start_time=g["start_time"],
                    end_time=g["end_time"],
                    flexibility="FIXED",
                    is_protected=True
                )
                db.add(r)
                routines_count += 1

        await db.commit()

        return MultimodalCommitResponse(
            routines_created=routines_count,
            commitments_created=commitments_count,
            tasks_created=tasks_count,
            message=f"Committed {routines_count} recurring routines, {commitments_count} commitments, and {tasks_count} tasks."
        )

    def _next_date_for_day(self, day_name: str) -> date:
        today = date.today()
        day_idx = {
            "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
            "Friday": 4, "Saturday": 5, "Sunday": 6
        }.get(day_name, 0)
        days_ahead = day_idx - today.weekday()
        if days_ahead <= 0:
            days_ahead += 7
        return today + timedelta(days=days_ahead)

multimodal_service = MultimodalIntakeService()
