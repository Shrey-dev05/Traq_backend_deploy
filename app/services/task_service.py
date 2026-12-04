import re
from datetime import datetime, timedelta, timezone
from typing import List, Optional
from app.schemas.task import (
    TaskExtractedAttributes,
    TaskCategory,
    TaskPriority,
    CognitiveLoad,
    PreferredWindow,
    SubtaskItem,
    TaskBreakdownResponse,
)
from app.models.task import Task

class TaskService:
    """
    Core Task Service:
    - Normalizes and routes all task intake (manual, text, voice)
    - Extracts structured attributes while keeping unknowns explicit
    - Generates intelligent subtask breakdowns for large/heavy tasks
    """

    def extract_task_attributes(
        self,
        text: str,
        ref_dt: Optional[datetime] = None
    ) -> TaskExtractedAttributes:
        clean = text.strip()
        lower = clean.lower()
        now = ref_dt or datetime.now(timezone.utc)
        unknown_fields: List[str] = []

        # 1. Extract Duration
        dur_mins = 60 # Default baseline
        dur_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", lower)
        min_match = re.search(r"(\d+)\s*(?:minutes?|mins?|m)\b", lower)
        if dur_match:
            dur_mins = int(float(dur_match.group(1)) * 60)
        elif min_match:
            dur_mins = int(min_match.group(1))
        else:
            unknown_fields.append("estimated_duration")

        # 2. Extract Priority
        priority = TaskPriority.P3
        if re.search(r"\b(urgent|critical|asap|p1|emergency)\b", lower):
            priority = TaskPriority.P1
        elif re.search(r"\b(important|high priority|p2)\b", lower):
            priority = TaskPriority.P2
        elif re.search(r"\b(low priority|whenever|p4|someday)\b", lower):
            priority = TaskPriority.P4

        # 3. Extract Category
        category = TaskCategory.WORK
        if re.search(r"\b(study|homework|exam|lecture|assignment|course)\b", lower):
            category = TaskCategory.STUDY
        elif re.search(r"\b(gym|workout|run|doctor|dentist|health|meds)\b", lower):
            category = TaskCategory.HEALTH
        elif re.search(r"\b(clean|cleaning|laundry|groceries|shopping|dishes|cook)\b", lower):
            category = TaskCategory.CHORE
        elif re.search(r"\b(design|draw|write|article|blog|video|art|podcast)\b", lower):
            category = TaskCategory.CREATIVE
        elif re.search(r"\b(family|friend|call mom|birthday|personal)\b", lower):
            category = TaskCategory.PERSONAL

        # 4. Extract Cognitive Load
        cog_load = CognitiveLoad.MEDIUM
        if re.search(r"\b(deep work|complex|hard|focus|strategy|architecture|coding|math)\b", lower):
            cog_load = CognitiveLoad.DEEP_WORK
        elif re.search(r"\b(light|easy|quick|admin|email|reply)\b", lower):
            cog_load = CognitiveLoad.LIGHT
        elif re.search(r"\b(meditation|walk|nap|rest|unwind)\b", lower):
            cog_load = CognitiveLoad.RESTORATIVE

        # 5. Extract Preferred Window
        window = PreferredWindow.ANY
        if re.search(r"\b(morning|early)\b", lower):
            window = PreferredWindow.MORNING
        elif re.search(r"\b(afternoon|midday)\b", lower):
            window = PreferredWindow.AFTERNOON
        elif re.search(r"\b(evening|night)\b", lower):
            window = PreferredWindow.EVENING

        # 6. Extract Deadline
        deadline: Optional[datetime] = None
        deadline_match = re.search(r"(?:due|deadline|by|before)\s+([a-zA-Z0-9:\s]+?)(?:,|$|\.|\n)", lower)
        if deadline_match:
            d_str = deadline_match.group(1).strip()
            # Simple day matching
            target_offset = None
            if "tomorrow" in d_str:
                target_offset = 1
            elif "friday" in d_str:
                target_offset = (4 - now.weekday()) % 7 or 7
            elif "thursday" in d_str:
                target_offset = (3 - now.weekday()) % 7 or 7
            elif "monday" in d_str:
                target_offset = (0 - now.weekday()) % 7 or 7

            if target_offset is not None:
                deadline_date = (now + timedelta(days=target_offset)).date()
                deadline = datetime.combine(deadline_date, datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=17) # default 5 PM
            else:
                unknown_fields.append("deadline")
        else:
            unknown_fields.append("deadline")

        # 7. Extract Title (clean extraneous trigger words)
        title = clean
        # Remove common preamble prefixes
        title = re.sub(r"^(i need to|i have to|please|add task|task:?)\s*", "", title, flags=re.IGNORECASE)
        # Truncate at deadline clause or duration clause for clean title
        title_end_match = re.search(r"(?:,|,\s*which|\s*due|\s*by|\s*deadline|\s*takes|\s*will take)", title, flags=re.IGNORECASE)
        if title_end_match:
            title = title[:title_end_match.start()].strip()

        if len(title) > 100:
            title = title[:97] + "..."

        return TaskExtractedAttributes(
            title=title or clean,
            category=category,
            priority=priority,
            cognitive_load=cog_load,
            estimated_duration=dur_mins,
            deadline=deadline,
            preferred_window=window,
            confidence=0.95 if not unknown_fields else 0.8,
            unknown_fields=unknown_fields
        )

    def suggest_subtask_breakdown(self, task: Task) -> TaskBreakdownResponse:
        """
        Suggests logical sequential breakdown for tasks >= 90 mins.
        Requires explicit user approval before activating.
        """
        dur = task.estimated_duration
        subtasks: List[SubtaskItem] = []

        if dur >= 180:
            # 3+ hours -> 3 sessions
            part = dur // 3
            subtasks = [
                SubtaskItem(
                    title=f"Phase 1: Research & Outline — {task.title}",
                    duration_minutes=part,
                    cognitive_load=CognitiveLoad.DEEP_WORK,
                    preferred_window=PreferredWindow.MORNING
                ),
                SubtaskItem(
                    title=f"Phase 2: Core Execution — {task.title}",
                    duration_minutes=part,
                    cognitive_load=CognitiveLoad.DEEP_WORK,
                    preferred_window=PreferredWindow.MORNING,
                    prerequisite_index=0
                ),
                SubtaskItem(
                    title=f"Phase 3: Final Polish & Review — {task.title}",
                    duration_minutes=dur - (part * 2),
                    cognitive_load=CognitiveLoad.MEDIUM,
                    preferred_window=PreferredWindow.AFTERNOON,
                    prerequisite_index=1
                ),
            ]
            reasoning = f"A {dur}-minute task causes cognitive fatigue if scheduled continuously. Dividing into 3 structured milestones."
        elif dur >= 90:
            # 1.5 to 3 hours -> 2 sessions
            part = dur // 2
            subtasks = [
                SubtaskItem(
                    title=f"Part 1: Draft & Setup — {task.title}",
                    duration_minutes=part,
                    cognitive_load=CognitiveLoad.DEEP_WORK,
                    preferred_window=PreferredWindow.MORNING
                ),
                SubtaskItem(
                    title=f"Part 2: Completion & Verify — {task.title}",
                    duration_minutes=dur - part,
                    cognitive_load=CognitiveLoad.MEDIUM,
                    preferred_window=PreferredWindow.AFTERNOON,
                    prerequisite_index=0
                ),
            ]
            reasoning = f"Splitting {dur}-minute task into 2 manageable sessions to maintain focus quality."
        else:
            subtasks = [
                SubtaskItem(
                    title=task.title,
                    duration_minutes=dur,
                    cognitive_load=CognitiveLoad(task.cognitive_load),
                    preferred_window=PreferredWindow(task.preferred_window)
                )
            ]
            reasoning = "Task duration is already optimal for a single work session."

        return TaskBreakdownResponse(
            parent_task_id=task.id,
            parent_title=task.title,
            parent_duration=dur,
            suggested_subtasks=subtasks,
            reasoning=reasoning,
            requires_user_approval=True
        )

task_service = TaskService()
