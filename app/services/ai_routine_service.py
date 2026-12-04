import re
from typing import List, Tuple, Optional
from datetime import datetime
from app.schemas.routine import (
    RoutineItemExtracted,
    RoutineExtractionResponse,
    RoutineType,
    RoutineCategory,
)

class AIRoutineExtractor:
    """
    AI-powered natural language routine extraction engine.
    Parses natural speech/text descriptions of daily habits, commitments, and schedules.
    Categorizes routines into Fixed, Flexible, Recurring Chore, and Approximate items,
    identifying ambiguities and generating targeted follow-up questions.
    """

    WEEKDAY_MAP = {
        "monday": 1, "mon": 1,
        "tuesday": 2, "tue": 2, "tues": 2,
        "wednesday": 3, "wed": 3,
        "thursday": 4, "thu": 4, "thur": 4, "thurs": 4,
        "friday": 5, "fri": 5,
        "saturday": 6, "sat": 6,
        "sunday": 0, "sun": 0,
    }

    def extract_routines(self, text: str, timezone: str = "UTC") -> RoutineExtractionResponse:
        cleaned_text = text.strip()
        lower_text = cleaned_text.lower()
        items: List[RoutineItemExtracted] = []
        follow_ups: List[str] = []
        uncertainty_detected = False

        # 1. Extract Sleep / Wake cycle
        wake_item, sleep_item, sleep_uncertainty = self._extract_wake_sleep(lower_text)
        if wake_item:
            items.append(wake_item)
        if sleep_item:
            items.append(sleep_item)
        if sleep_uncertainty:
            uncertainty_detected = True

        # Check if sleep or wake was completely unmentioned
        has_sleep_mention = any(w in lower_text for w in ["sleep", "bed", "night"])
        has_wake_mention = any(w in lower_text for w in ["wake", "get up", "morning"])
        if not has_sleep_mention or not sleep_item:
            follow_ups.append("What time do you usually go to sleep at night?")
        if not has_wake_mention or not wake_item:
            follow_ups.append("What time do you typically wake up in the morning?")

        # 2. Extract Work / College / Shifts
        work_items, work_uncertainty = self._extract_work_study(lower_text)
        items.extend(work_items)
        if work_uncertainty:
            uncertainty_detected = True
            follow_ups.append("Could you clarify your exact work or class start and end times?")

        # 3. Extract Meals (Breakfast, Lunch, Dinner)
        meal_items = self._extract_meals(lower_text)
        items.extend(meal_items)

        # 4. Extract Fitness / Gym
        fitness_items = self._extract_fitness(lower_text)
        items.extend(fitness_items)

        # 5. Extract Chores / Errands
        chore_items = self._extract_chores(lower_text)
        items.extend(chore_items)

        # 6. Extract Commute
        commute_items = self._extract_commute(lower_text)
        items.extend(commute_items)

        # 7. Check for ambiguous statements ("sometimes", "maybe", "around whenever")
        if re.search(r"\b(sometimes|occasionally|maybe|depends on the day|whenever)\b", lower_text):
            uncertainty_detected = True
            follow_ups.append("Some activities vary day-to-day. Would you like to set flexible time windows for them?")

        summary = f"Extracted {len(items)} routine blocks across the week."
        if follow_ups:
            summary += f" {len(follow_ups)} clarification(s) suggested before activation."

        return RoutineExtractionResponse(
            transcript=cleaned_text,
            extracted_items=items,
            follow_up_questions=follow_ups,
            uncertainty_detected=uncertainty_detected,
            requires_user_confirmation=True,
            summary=summary,
        )

    def _parse_time_str(self, time_str: str, default_pm_heuristic: bool = True) -> Optional[str]:
        """Converts strings like '7:00 AM', '7am', '14:30', '7' to 'HH:MM' 24-hr format."""
        time_str = time_str.strip().lower()
        match = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", time_str)
        if not match:
            return None
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        meridiem = match.group(3)

        if meridiem == "pm" and hour < 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
        elif default_pm_heuristic and not meridiem and hour < 6: # Heuristic: '2 to 5' in afternoon context
            hour += 12

        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return f"{hour:02d}:{minute:02d}"
        return None

    def _calc_duration(self, start_hhmm: str, end_hhmm: str) -> int:
        sh, sm = map(int, start_hhmm.split(":"))
        eh, em = map(int, end_hhmm.split(":"))
        start_mins = sh * 60 + sm
        end_mins = eh * 60 + em
        if end_mins < start_mins:
            end_mins += 24 * 60  # Crosses midnight
        return end_mins - start_mins

    def _extract_wake_sleep(self, text: str) -> Tuple[Optional[RoutineItemExtracted], Optional[RoutineItemExtracted], bool]:
        wake_item = None
        sleep_item = None
        uncertainty = False

        # Wake match: e.g. "wake up around 7:00 am", "wake at 6:30"
        wake_match = re.search(r"wake(?:\s+up)?\s*(?:around|at|by)?\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", text)
        if wake_match:
            is_approx = "around" in wake_match.group(0) or "usually" in text
            t_str = self._parse_time_str(wake_match.group(1), default_pm_heuristic=False)
            if t_str:
                wake_item = RoutineItemExtracted(
                    name="Morning Wake Routine",
                    category=RoutineCategory.WAKE_SLEEP,
                    routine_type=RoutineType.APPROXIMATE if is_approx else RoutineType.FIXED,
                    days_of_week=[], # all days
                    start_time=t_str,
                    end_time=self._add_minutes(t_str, 30),
                    duration_minutes=30,
                    is_protected=True,
                    confidence=0.85 if is_approx else 1.0,
                    uncertainty_note="Approximate wake window" if is_approx else None
                )

        # Sleep match: e.g. "sleep by 11:00 pm", "go to bed around 11pm"
        sleep_match = re.search(r"(?:sleep|bed|turn in)\s*(?:by|around|at)?\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", text)
        if sleep_match:
            is_approx = "around" in sleep_match.group(0)
            t_str = self._parse_time_str(sleep_match.group(1), default_pm_heuristic=False)
            if t_str:
                wake_time = wake_item.start_time if wake_item else "07:00"
                dur = self._calc_duration(t_str, wake_time)
                sleep_item = RoutineItemExtracted(
                    name="Night Sleep Window",
                    category=RoutineCategory.WAKE_SLEEP,
                    routine_type=RoutineType.FIXED,
                    days_of_week=[],
                    start_time=t_str,
                    end_time=wake_time,
                    duration_minutes=dur,
                    is_protected=True,
                    confidence=0.9 if is_approx else 1.0,
                    uncertainty_note="Target sleep duration"
                )

        return wake_item, sleep_item, uncertainty

    def _extract_work_study(self, text: str) -> Tuple[List[RoutineItemExtracted], bool]:
        items = []
        uncertainty = False

        # Work match: "work from 9:00 am to 5:00 pm", "work 9 to 5", "classes from 10am to 1pm"
        work_match = re.search(r"(?:work|college|shift|class|classes|job)\s*(?:from)?\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s*(?:to|-|until)\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", text)
        if work_match:
            s_time = self._parse_time_str(work_match.group(1))
            e_time = self._parse_time_str(work_match.group(2))
            if s_time and e_time:
                # Determine weekdays vs all days
                is_weekdays = any(w in text for w in ["weekday", "mon to fri", "monday to friday", "work day"])
                days = [1, 2, 3, 4, 5] if is_weekdays else []
                items.append(RoutineItemExtracted(
                    name="Work / Study Hours",
                    category=RoutineCategory.WORK_STUDY,
                    routine_type=RoutineType.FIXED,
                    days_of_week=days,
                    start_time=s_time,
                    end_time=e_time,
                    duration_minutes=self._calc_duration(s_time, e_time),
                    is_protected=True,
                    confidence=1.0,
                ))
        elif "work" in text and not work_match:
            # User mentioned work without clear times
            uncertainty = True

        return items, uncertainty

    def _extract_meals(self, text: str) -> List[RoutineItemExtracted]:
        meals = []
        # Lunch
        lunch_match = re.search(r"lunch\s*(?:around|at|from)?\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", text)
        if lunch_match:
            s_time = self._parse_time_str(lunch_match.group(1))
            if s_time:
                meals.append(RoutineItemExtracted(
                    name="Lunch Routine",
                    category=RoutineCategory.MEAL,
                    routine_type=RoutineType.FIXED,
                    days_of_week=[],
                    start_time=s_time,
                    end_time=self._add_minutes(s_time, 45),
                    duration_minutes=45,
                    is_protected=True,
                    confidence=0.95,
                ))

        # Dinner
        dinner_match = re.search(r"dinner\s*(?:around|at)?\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", text)
        if dinner_match:
            s_time = self._parse_time_str(dinner_match.group(1))
            if s_time:
                meals.append(RoutineItemExtracted(
                    name="Dinner Routine",
                    category=RoutineCategory.MEAL,
                    routine_type=RoutineType.FIXED,
                    days_of_week=[],
                    start_time=s_time,
                    end_time=self._add_minutes(s_time, 60),
                    duration_minutes=60,
                    is_protected=True,
                    confidence=0.95,
                ))

        # Breakfast
        bfast_match = re.search(r"breakfast\s*(?:until|around|at)?\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", text)
        if bfast_match:
            t_str = self._parse_time_str(bfast_match.group(1))
            if t_str:
                meals.append(RoutineItemExtracted(
                    name="Breakfast Routine",
                    category=RoutineCategory.MEAL,
                    routine_type=RoutineType.FIXED,
                    days_of_week=[],
                    start_time=self._add_minutes(t_str, -30),
                    end_time=t_str,
                    duration_minutes=30,
                    is_protected=True,
                    confidence=0.95,
                ))

        return meals

    def _extract_days(self, text_segment: str) -> List[int]:
        days = []
        text_lower = text_segment.lower()
        if any(w in text_lower for w in ["weekday", "mon to fri", "monday to friday", "work day"]):
            return [1, 2, 3, 4, 5]
        if any(w in text_lower for w in ["weekend"]):
            return [0, 6]

        for word, day_idx in self.WEEKDAY_MAP.items():
            if re.search(r"\b" + re.escape(word) + r"(?:s)?\b", text_lower):
                if day_idx not in days:
                    days.append(day_idx)
        return sorted(days)

    def _extract_fitness(self, text: str) -> List[RoutineItemExtracted]:
        items = []
        # Find gym/workout mentions
        match = re.search(r"\b(gym|workout|run|running|exercise|training)\b([^\.\;]+)", text)
        if match:
            segment = match.group(0)
            days = self._extract_days(segment)
            
            # Find time in segment
            time_match = re.search(r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", segment)
            s_time = self._parse_time_str(time_match.group(1)) if time_match else "18:00"
            if not s_time:
                s_time = "18:00"

            dur = 60
            dur_match = re.search(r"(?:for\s+)?(\d+)\s*(?:mins?|minutes?)", segment)
            if dur_match:
                dur = int(dur_match.group(1))
            elif "an hour" in segment or "1 hour" in segment:
                dur = 60

            items.append(RoutineItemExtracted(
                name="Gym / Workout Session",
                category=RoutineCategory.FITNESS,
                routine_type=RoutineType.FLEXIBLE,
                days_of_week=days,
                start_time=s_time,
                end_time=self._add_minutes(s_time, dur),
                duration_minutes=dur,
                is_protected=False, # Flexible block per Blueprint
                confidence=0.95,
            ))
        return items

    def _extract_chores(self, text: str) -> List[RoutineItemExtracted]:
        items = []
        chore_match = re.search(r"(?:cleaning|groceries|shopping|laundry|chores)\s*(?:on\s+([a-zA-Z]+))?\s*(?:morning|afternoon|evening|at\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?))?", text)
        if chore_match:
            day_str = chore_match.group(1) or "saturday"
            day_idx = self.WEEKDAY_MAP.get(day_str.lower(), 6)
            s_time = "10:00"
            if chore_match.group(2):
                s_time = self._parse_time_str(chore_match.group(2)) or "10:00"

            items.append(RoutineItemExtracted(
                name="Weekly Chores & Errands",
                category=RoutineCategory.CHORE,
                routine_type=RoutineType.RECURRING_CHORE,
                days_of_week=[day_idx],
                start_time=s_time,
                end_time=self._add_minutes(s_time, 90),
                duration_minutes=90,
                is_protected=False,
                confidence=0.9,
            ))
        return items

    def _extract_commute(self, text: str) -> List[RoutineItemExtracted]:
        items = []
        commute_match = re.search(r"(?:commute|travel|drive)\s*(?:around|at)?\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?(?:\s*(?:takes?|for)\s*(\d+)\s*mins?)?", text)
        if commute_match and (commute_match.group(1) or commute_match.group(2)):
            s_time = self._parse_time_str(commute_match.group(1) or "08:15") or "08:15"
            dur = int(commute_match.group(2) or 45)
            items.append(RoutineItemExtracted(
                name="Work Commute",
                category=RoutineCategory.COMMUTE,
                routine_type=RoutineType.APPROXIMATE,
                days_of_week=[1, 2, 3, 4, 5],
                start_time=s_time,
                end_time=self._add_minutes(s_time, dur),
                duration_minutes=dur,
                is_protected=True,
                confidence=0.85,
                uncertainty_note="Traffic conditions may vary commute time"
            ))
        return items

    def _add_minutes(self, hhmm: str, minutes: int) -> str:
        h, m = map(int, hhmm.split(":"))
        total = (h * 60 + m + minutes) % (24 * 60)
        new_h = total // 60
        new_m = total % 60
        return f"{new_h:02d}:{new_m:02d}"

routine_extractor = AIRoutineExtractor()
