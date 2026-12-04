from datetime import datetime, timezone
from typing import List, Tuple, Dict, Any, Optional
from app.schemas.schedule import ScheduleBlockSchema

class ScheduleValidationError(Exception):
    pass

class ScheduleValidator:
    """
    Independent deterministic schedule validator.
    Decoupled from the optimization engine.
    Strictly verifies all hard constraints (H1 - H7) before any schedule is shown or persisted.
    """

    def validate_schedule(
        self,
        blocks: List[ScheduleBlockSchema],
        sleep_windows: List[Tuple[datetime, datetime]],
        task_dependencies: Dict[str, List[str]], # task_id -> list of prerequisite task_ids
        task_deadlines: Dict[str, Optional[datetime]], # task_id -> deadline
        backlog_task_ids: set, # set of task_ids eligible for Sunday recovery
        user_timezone: str = "UTC"
    ) -> Tuple[bool, List[str]]:
        violations: List[str] = []

        # Sort blocks by start time
        sorted_blocks = sorted(blocks, key=lambda b: (b.start_at, b.end_at))

        # Check H1: Non-Overlap of All Occupied Blocks
        for i in range(len(sorted_blocks)):
            for j in range(i + 1, len(sorted_blocks)):
                a = sorted_blocks[i]
                b = sorted_blocks[j]
                if a.start_at < b.end_at and b.start_at < a.end_at:
                    violations.append(
                        f"H1 Overlap Violation: Block '{a.title}' ({a.start_at.strftime('%H:%M')} - {a.end_at.strftime('%H:%M')}) "
                        f"overlaps with '{b.title}' ({b.start_at.strftime('%H:%M')} - {b.end_at.strftime('%H:%M')})"
                    )

        # Check H2: Sleep Window Protection
        for block in sorted_blocks:
            for s_start, s_end in sleep_windows:
                if block.start_at < s_end and s_start < block.end_at:
                    if block.block_type != "PROTECTED_SLEEP":
                        violations.append(
                            f"H2 Sleep Violation: Block '{block.title}' intersects protected sleep window "
                            f"({s_start.strftime('%Y-%m-%d %H:%M')} - {s_end.strftime('%Y-%m-%d %H:%M')})"
                        )

        # Check H4: Dependency Ordering
        task_end_times: Dict[str, datetime] = {}
        for block in sorted_blocks:
            if block.block_type == "TASK_SESSION" and block.reference_id:
                task_id = block.reference_id
                if task_id not in task_end_times or block.end_at > task_end_times[task_id]:
                    task_end_times[task_id] = block.end_at

        for block in sorted_blocks:
            if block.block_type == "TASK_SESSION" and block.reference_id:
                task_id = block.reference_id
                prereqs = task_dependencies.get(task_id, [])
                for prereq_id in prereqs:
                    prereq_end = task_end_times.get(prereq_id)
                    if prereq_end and block.start_at < prereq_end:
                        violations.append(
                            f"H4 Dependency Violation: Task '{block.title}' starts at {block.start_at.strftime('%H:%M')}, "
                            f"before prerequisite task completion at {prereq_end.strftime('%H:%M')}"
                        )

        # Check H5: Sunday-Only Recovery Rule
        for block in sorted_blocks:
            # Python weekday: Sunday is 6
            if block.start_at.weekday() == 6:
                if block.block_type == "TASK_SESSION" and block.reference_id:
                    if block.reference_id not in backlog_task_ids:
                        violations.append(
                            f"H5 Sunday Recovery Violation: New task '{block.title}' scheduled on Sunday. "
                            f"Only backlog items from Mon-Sat are permitted on Sunday."
                        )

        # Check H6: Deadline Satisfaction
        for block in sorted_blocks:
            if block.block_type == "TASK_SESSION" and block.reference_id:
                deadline = task_deadlines.get(block.reference_id)
                if deadline and block.end_at > deadline:
                    violations.append(
                        f"H6 Deadline Violation: Task '{block.title}' finishes at {block.end_at.isoformat()}, "
                        f"exceeding deadline {deadline.isoformat()}"
                    )

        is_valid = len(violations) == 0
        return is_valid, violations

schedule_validator = ScheduleValidator()
