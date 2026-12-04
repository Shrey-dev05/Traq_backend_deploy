from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
import re
from typing import Dict, List, Optional, Set, Tuple


@dataclass(frozen=True)
class FreeSlot:
    """Discrete available time window produced by AvailabilityEngine."""

    slot_index: int
    target_date: date
    start_at: datetime
    end_at: datetime
    duration_minutes: int
    is_sunday: bool
    time_of_day: str  # "morning", "afternoon", "evening"


@dataclass(frozen=True)
class SchedulingTaskSpec:
    """Validated task attributes passed to the deterministic OR-Tools CP-SAT solver."""

    task_id: str
    title: str
    duration_minutes: int
    priority: str
    cognitive_load: str
    preferred_window: str
    splittable: bool
    min_session_duration: int
    deadline: Optional[datetime] = None
    dependencies: List[str] = field(default_factory=list)
    is_sunday_eligible: bool = False
    existing_start_at: Optional[datetime] = None
    requested_start_min: Optional[int] = None
    requested_end_min: Optional[int] = None
    time_mode: str = "duration_only"  # fixed, fixed_start, window, deadline, preference_only, duration_only
    is_locked: bool = False
    window_start_min: Optional[int] = None
    window_end_min: Optional[int] = None
    created_order_ts: float = 0.0


def _clock_token_to_minutes(tok: str) -> Optional[int]:
    cleaned = re.sub(r"\b([ap])\.?\s*m\.?\b", r"\1m", (tok or "").strip().lower()).replace(".", ":")
    m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", cleaned)
    if not m:
        return None
    h = int(m.group(1))
    mi = int(m.group(2) or "0")
    ap = m.group(3)
    if mi > 59 or h > 23:
        return None
    if ap == "pm" and h < 12:
        h += 12
    elif ap == "am" and h == 12:
        h = 0
    return h * 60 + mi


def extract_requested_time_window(description: Optional[str]) -> Optional[Tuple[int, int]]:
    """
    Parse stored requested time window such as 'Time: 01:00 PM - 03:00 PM'
    into (start_minutes_from_midnight, end_minutes_from_midnight).
    """
    if not description:
        return None
    norm_desc = re.sub(r"\b([ap])\.\s*m\.?", r"\1m", description, flags=re.IGNORECASE)
    m = re.search(
        r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s*(?:-|to|–|—|\band\b)\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm))",
        norm_desc,
        flags=re.IGNORECASE,
    )
    if not m:
        m = re.search(
            r"(?:Time:\s*)?(\d{1,2}:\d{2})\s*(?:-|to|–|—)\s*(\d{1,2}:\d{2})",
            norm_desc,
            flags=re.IGNORECASE,
        )
    if not m:
        return None
    s_raw, e_raw = m.group(1).strip(), m.group(2).strip()
    if ("am" in e_raw.lower() or "pm" in e_raw.lower()) and not re.search(r"am|pm", s_raw, re.I):
        suffix = "pm" if "pm" in e_raw.lower() else "am"
        s_num = int(re.match(r"^\d{1,2}", s_raw).group(0))
        e_num = int(re.match(r"^\d{1,2}", e_raw).group(0))
        if s_num < 12 and s_num > e_num and suffix == "pm":
            s_raw = f"{s_raw} am"
        else:
            s_raw = f"{s_raw} {suffix}"
    s_min = _clock_token_to_minutes(s_raw)
    e_min = _clock_token_to_minutes(e_raw)
    if s_min is None or e_min is None:
        return None
    if e_min == s_min:
        return None
    if e_min < s_min:
        # Handle explicit AM/PM overnight ranges cleanly (e.g. "11pm to 1am", "22:00 - 01:00")
        has_explicit_ap = bool(re.search(r"am|pm", s_raw, re.I) and re.search(r"am|pm", e_raw, re.I))
        if not has_explicit_ap and e_min + 12 * 60 > s_min and e_min + 12 * 60 <= 1440:
            e_min += 12 * 60
        elif e_min + 1440 - s_min <= 12 * 60:
            e_min += 1440
        else:
            return None
    return (s_min, min(1440 + 12 * 60, e_min))


def extract_task_time_intent(
    description: Optional[str],
    title: Optional[str] = None,
) -> Tuple[str, Optional[int], Optional[int]]:
    """
    Distinguish fixed time commitments (`fixed`) from allowed scheduling windows (`window`).
    Returns (mode, start_min, end_min) where mode is 'fixed', 'window', or 'none'.
    """
    combined = " ".join(p.strip() for p in (description or "", title or "") if p and p.strip())
    if not combined:
        return ("none", None, None)

    rng = extract_requested_time_window(description)
    if rng is None and title:
        rng = extract_requested_time_window(title)
    if rng is None:
        return ("none", None, None)

    is_flexible_window = bool(
        re.search(
            r"(?:\bwindow\s*:|\b(?:any\s*time\s+between|anytime\s+between|any\s*time\s+in|within\s+\d|sometime\s+between|between\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s*(?:and|to)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s+for\s+\d)\b)",
            combined,
            flags=re.IGNORECASE,
        )
    )
    return ("window" if is_flexible_window else "fixed", rng[0], rng[1])


@dataclass(frozen=True)
class HardConstraintConfig:
    transition_buffer_minutes: int = 15
    solver_time_limit_seconds: float = 3.0
    sunday_only_backlog: bool = True


def classify_time_of_day(dt: datetime) -> str:
    if dt.hour < 12:
        return "morning"
    if dt.hour < 17:
        return "afternoon"
    return "evening"


def build_sleep_windows(
    start_date: date,
    end_date: date,
    sleep_start_str: str,
    sleep_end_str: str,
    tzinfo,
) -> List[Tuple[datetime, datetime]]:
    windows: List[Tuple[datetime, datetime]] = []
    wake_min = _clock_token_to_minutes(sleep_end_str)
    sleep_min = _clock_token_to_minutes(sleep_start_str)
    if wake_min is None:
        wake_min = 7 * 60
    if sleep_min is None:
        sleep_min = 23 * 60
    eh, em = divmod(wake_min, 60)
    sh, sm = divmod(sleep_min, 60)
    cur_d = start_date
    while cur_d <= end_date:
        d_start = datetime.combine(cur_d, time.min, tzinfo=tzinfo)
        if sleep_min > wake_min:
            windows.append((d_start, d_start + timedelta(hours=eh, minutes=em)))
            windows.append((d_start + timedelta(hours=sh, minutes=sm), d_start + timedelta(days=1)))
        elif wake_min > sleep_min:
            windows.append((d_start + timedelta(hours=sh, minutes=sm), d_start + timedelta(hours=eh, minutes=em)))
        cur_d += timedelta(days=1)
    return windows


def is_task_sunday_eligible(
    task_id: str,
    status: str,
    postponement_count: int,
    backlog_ids: Set[str],
    deadline: Optional[datetime],
    created_date: Optional[date],
    sunday_date: date,
) -> bool:
    """
    Sunday Recovery Policy:
    Sunday is reserved strictly for incomplete, partially completed, postponed,
    or carried-over Mon-Sat backlog tasks. Newly created optional inbox tasks
    are never allocated to Sunday.
    """
    if task_id in backlog_ids:
        return True
    if status == "partially_completed" or postponement_count > 0:
        return True
    if deadline is not None and deadline.date() < sunday_date:
        return True
    if created_date is not None and created_date < sunday_date and created_date.weekday() != 6 and status in {"scheduled", "partially_completed"}:
        return True
    return False
