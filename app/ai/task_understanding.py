import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel, Field, ValidationError

from app.ai.groq_service import GroqProviderError
from app.ai.model_router import AIOperation, ModelRouter, model_router
from app.ai.prompts import (
    COMPLEX_BREAKDOWN_SYSTEM_PROMPT,
    ROUTINE_PARSING_SYSTEM_PROMPT,
    TASK_UNDERSTANDING_SYSTEM_PROMPT,
)
from app.core.logging import logger
from app.schemas.ai import (
    AIRoutineExtractionResponse,
    SmartParsedTaskItem,
    TaskBreakdownLLMOutput,
    TaskBreakdownSuggestionResponse,
    TaskUnderstandLLMOutput,
    TaskUnderstandResponse,
)
from app.schemas.routine import (
    RoutineCategory,
    RoutineItemExtracted,
    RoutineType,
)
from app.schemas.task import (
    CognitiveLoad,
    PreferredWindow,
    SubtaskItem,
    TaskCategory,
    TaskPriority,
)

TModel = TypeVar("TModel", bound=BaseModel)


class _RoutineItemLLM(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    category: RoutineCategory
    routine_type: RoutineType
    days_of_week: List[int] = Field(default_factory=list)
    start_time: str = Field(..., description="24-hour HH:MM start time, e.g. 06:00 or 21:00")
    end_time: str = Field(..., description="24-hour HH:MM end time, e.g. 08:00 or 22:00")
    duration_minutes: int = Field(..., gt=0, le=1440)
    is_protected: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty_note: Optional[str] = None


class _RoutineParseLLMOutput(BaseModel):
    extracted_items: List[_RoutineItemLLM]
    follow_up_questions: List[str] = Field(default_factory=list)
    uncertainty_detected: bool = False
    summary: str = Field(..., min_length=3, max_length=500)


def build_strict_json_schema(model_cls: Type[BaseModel], schema_name: str) -> Dict[str, Any]:
    """
    Convert a Pydantic v2 model into a Groq-compatible strict json_schema payload.
    Enforces additionalProperties=False and complete required key lists recursively.
    """
    raw_schema = model_cls.model_json_schema()

    def _normalize(node: Any, is_properties_map: bool = False) -> Any:
        if isinstance(node, dict):
            cleaned: Dict[str, Any] = {}
            for k, v in node.items():
                # Only strip schema-level metadata keywords ("title", "default"),
                # NEVER strip actual field names inside a "properties" dictionary!
                if not is_properties_map and k in {"title", "default"}:
                    continue
                cleaned[k] = _normalize(v, is_properties_map=(not is_properties_map and k == "properties"))

            if not is_properties_map and (cleaned.get("type") == "object" or "properties" in cleaned):
                props = cleaned.get("properties", {})
                if isinstance(props, dict):
                    cleaned["type"] = "object"
                    cleaned["additionalProperties"] = False
                    cleaned["required"] = list(props.keys())
            return cleaned
        if isinstance(node, list):
            return [_normalize(item, is_properties_map=False) for item in node]
        return node

    normalized_schema = _normalize(raw_schema)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_name,
            "strict": True,
            "schema": normalized_schema,
        },
    }


def _extract_balanced_json_object(raw: str) -> str:
    """Locate outermost JSON object if surrounded by explanatory text."""
    start = raw.find("{")
    if start == -1:
        return raw
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(raw)):
        ch = raw[idx]
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return raw[start : idx + 1]
    return raw


def parse_and_validate_json(raw_content: str, model_cls: Type[TModel]) -> TModel:
    """
    Extract JSON from model response text and strictly validate against a Pydantic schema.
    """
    text = (raw_content or "").strip()
    if not text:
        raise GroqProviderError(status_code=502, message="AI returned an empty structured response.")

    # Strip accidental markdown code fences if a fallback model emitted them
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        candidate = _extract_balanced_json_object(text)
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            logger.warning("AI response was not valid JSON for %s.", model_cls.__name__)
            raise GroqProviderError(
                status_code=502,
                message="AI response could not be parsed as valid JSON.",
            )

    try:
        return model_cls.model_validate(payload)
    except ValidationError as exc:
        logger.warning(
            "AI structured output failed %s validation (%d errors).",
            model_cls.__name__,
            len(exc.errors()),
        )
        raise GroqProviderError(
            status_code=502,
            message="AI response did not match the expected structured format.",
        )


class TaskUnderstandingService:
    """
    Stage 3 structured extraction service backed by ModelRouter + Groq structured outputs.
    """

    PRIORITY_MAP = {
        "critical": TaskPriority.P1,
        "high": TaskPriority.P2,
        "medium": TaskPriority.P3,
        "low": TaskPriority.P4,
    }

    COG_LOAD_MAP = {
        "high": CognitiveLoad.DEEP_WORK,
        "medium": CognitiveLoad.MEDIUM,
        "light": CognitiveLoad.LIGHT,
        "restorative": CognitiveLoad.RESTORATIVE,
    }

    def __init__(self, router: Optional[ModelRouter] = None):
        self._router = router or model_router

    async def understand_task(
        self,
        text: str,
        reference_datetime: Optional[datetime] = None,
        timezone_name: str = "UTC",
        user_id: Optional[str] = None,
    ) -> TaskUnderstandResponse:
        ref_dt = reference_datetime or datetime.now(timezone.utc)
        user_payload = json.dumps(
            {
                "instruction": text.strip(),
                "reference_datetime": ref_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                "reference_weekday": ref_dt.strftime("%A"),
                "timezone": timezone_name,
            }
        )

        routed = await self._router.execute_chat(
            operation=AIOperation.SIMPLE_TASK_EXTRACTION,
            messages=[
                {"role": "system", "content": TASK_UNDERSTANDING_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            response_format=build_strict_json_schema(TaskUnderstandLLMOutput, "task_understanding"),
            max_completion_tokens=2048,
            user_id=user_id,
        )

        parsed = parse_and_validate_json(routed.content, TaskUnderstandLLMOutput)

        parsed_deadline: Optional[datetime] = None
        unknowns = list(dict.fromkeys(parsed.unknown_fields))
        questions = list(parsed.clarification_questions)

        if parsed.deadline:
            try:
                iso_candidate = parsed.deadline.replace("Z", "+00:00")
                parsed_deadline = datetime.fromisoformat(iso_candidate)
            except ValueError:
                parsed_deadline = None
                if "deadline" not in unknowns:
                    unknowns.append("deadline")

        if parsed.duration_minutes is None and "duration_minutes" not in unknowns:
            unknowns.append("duration_minutes")
        if parsed_deadline is None and "deadline" not in unknowns:
            unknowns.append("deadline")

        requires_confirmation = parsed.requires_confirmation or (parsed.duration_minutes is None)
        if parsed.duration_minutes is None and not questions:
            questions.append("How long do you expect this task to take (in minutes)?")

        return TaskUnderstandResponse(
            task_name=parsed.task_name.strip(),
            description=parsed.description,
            duration_minutes=parsed.duration_minutes,
            deadline=parsed_deadline,
            priority=parsed.priority,
            mapped_priority=self.PRIORITY_MAP[parsed.priority],
            cognitive_load=parsed.cognitive_load,
            mapped_cognitive_load=self.COG_LOAD_MAP[parsed.cognitive_load],
            category=TaskCategory(parsed.category),
            preferred_window=PreferredWindow(parsed.preferred_window),
            flexibility=parsed.flexibility,
            splittable=parsed.splittable,
            minimum_session_minutes=parsed.minimum_session_minutes,
            requires_confirmation=requires_confirmation,
            unknown_fields=unknowns,
            clarification_questions=questions,
            original_instruction=text.strip(),
            model_used=routed.executed_model,
        )

    async def parse_routine(
        self,
        text: str,
        timezone_name: str = "UTC",
        user_id: Optional[str] = None,
    ) -> AIRoutineExtractionResponse:
        user_payload = json.dumps(
            {
                "routine_description": text.strip(),
                "timezone": timezone_name,
            }
        )

        routed = await self._router.execute_chat(
            operation=AIOperation.ROUTINE_PARSING,
            messages=[
                {"role": "system", "content": ROUTINE_PARSING_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            response_format=build_strict_json_schema(_RoutineParseLLMOutput, "routine_extraction"),
            max_completion_tokens=4096,
            user_id=user_id,
        )

        parsed = parse_and_validate_json(routed.content, _RoutineParseLLMOutput)

        def _norm_hhmm(raw: str, default: str = "09:00") -> str:
            s = (raw or "").strip()
            if s == "24:00":
                return "23:59"
            m = re.match(r"^(\d{1,2}):(\d{2})$", s)
            if not m:
                return default
            hh = min(23, max(0, int(m.group(1))))
            mm = min(59, max(0, int(m.group(2))))
            return f"{hh:02d}:{mm:02d}"

        items = [
            RoutineItemExtracted(
                name=item.name,
                category=item.category,
                routine_type=item.routine_type,
                days_of_week=[d for d in item.days_of_week if 0 <= d <= 6],
                start_time=_norm_hhmm(item.start_time, "09:00"),
                end_time=_norm_hhmm(item.end_time, "10:00"),
                duration_minutes=max(1, int(item.duration_minutes)),
                is_protected=item.is_protected,
                confidence=item.confidence,
                uncertainty_note=item.uncertainty_note,
            )
            for item in parsed.extracted_items
        ]

        return AIRoutineExtractionResponse(
            transcript=text.strip(),
            extracted_items=items,
            follow_up_questions=parsed.follow_up_questions,
            uncertainty_detected=parsed.uncertainty_detected,
            requires_user_confirmation=True,
            summary=parsed.summary,
            model_used=routed.executed_model,
        )

    async def breakdown_task(
        self,
        title: str,
        estimated_duration: int,
        description: Optional[str] = None,
        parent_task_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> TaskBreakdownSuggestionResponse:
        user_payload = json.dumps(
            {
                "title": title.strip(),
                "description": (description or "").strip() or None,
                "total_duration_minutes": estimated_duration,
            }
        )

        routed = await self._router.execute_chat(
            operation=AIOperation.COMPLEX_TASK_BREAKDOWN,
            messages=[
                {"role": "system", "content": COMPLEX_BREAKDOWN_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            response_format=build_strict_json_schema(TaskBreakdownLLMOutput, "task_breakdown"),
            max_completion_tokens=3072,
            user_id=user_id,
        )

        parsed = parse_and_validate_json(routed.content, TaskBreakdownLLMOutput)

        subtasks: List[SubtaskItem] = []
        for idx, sub in enumerate(parsed.suggested_subtasks):
            prereq = sub.prerequisite_index
            if prereq is not None and (prereq < 0 or prereq >= idx):
                prereq = idx - 1 if idx > 0 else None
            subtasks.append(
                SubtaskItem(
                    title=sub.title.strip(),
                    duration_minutes=sub.duration_minutes,
                    cognitive_load=CognitiveLoad(sub.cognitive_load),
                    preferred_window=PreferredWindow(sub.preferred_window),
                    prerequisite_index=prereq,
                )
            )

        return TaskBreakdownSuggestionResponse(
            parent_task_id=parent_task_id,
            parent_title=title.strip(),
            total_duration_minutes=estimated_duration,
            suggested_subtasks=subtasks,
            reasoning=parsed.reasoning,
            requires_user_approval=True,
            model_used=routed.executed_model,
        )

    @staticmethod
    def _parse_clock_to_mins(token: str) -> Optional[int]:
        raw = re.sub(r"\b([ap])\.\s*m\.?", r"\1m", (token or "").strip().lower()).replace(".", ":")
        m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", raw)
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

    @staticmethod
    def _mins_to_hhmm(mins: int) -> str:
        m = mins % 1440
        return f"{m // 60:02d}:{m % 60:02d}"

    @staticmethod
    def _mins_to_12h(mins: int) -> str:
        m = mins % 1440
        h24 = m // 60
        mm = m % 60
        ap = "PM" if h24 >= 12 else "AM"
        h12 = h24 % 12 or 12
        return f"{h12:02d}:{mm:02d} {ap}"

    @staticmethod
    def _clean_spoken_title(raw_title: str) -> str:
        s = (raw_title or "").strip()
        s = re.sub(
            r"^(?:i\s+(?:want|need|have)\s+to|want\s+to|need\s+to|have\s+to|i\s+will|please|remind\s+me\s+to|schedule\s+|add\s+)\s*",
            "",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(r"\bmy\b\s+", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\bassigment\b", "assignment", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+", " ", s).strip(" ,.-")
        if not s:
            return "Untitled Task"
        return " ".join(w[:1].upper() + w[1:] if len(w) > 1 else w.upper() for w in s.split(" "))

    _HINGLISH_MARKERS_RE = re.compile(
        r"[\u0900-\u097F]|\b(?:mujhe|mujhko|mera|meri|mere|aaj|kal|parso|subah|dopahar|shaam|sham|raat|"
        r"baje|ghanta|ghante|ghanto|aadha|aadhe|dedh|dhai|minat|karna|karni|karne|padhna|padhai|"
        r"jana|likhna|bhejna|banana|khana|sona|uthna|poora|pura|zaroori|jaroori|jaldi|turant|"
        r"ke\s+liye|se\s+\d|tak)\b",
        flags=re.IGNORECASE,
    )

    @classmethod
    def needs_hinglish_translation(cls, text: str, detected_language: Optional[str] = None) -> bool:
        raw = (text or "").strip()
        if not raw:
            return False
        lang = (detected_language or "").strip().lower()
        if lang in {"hi", "hindi", "ur", "urdu"}:
            return True
        return bool(cls._HINGLISH_MARKERS_RE.search(raw))

    @classmethod
    def _hinglish_to_english_deterministic(cls, text: str) -> str:
        """
        Deterministically normalize Hinglish / Hindi-mixed instructions into clean English
        preserving numbers, clock windows ('2 se 4 baje tak' -> 'from 2pm to 4pm'),
        durations ('ek ghante' -> '1 hour', 'aadhe ghante' -> '30 minutes'), and urgency.
        """
        s = (text or "").strip()
        if not s:
            return s

        # Convert Devanagari digits 0-9 to ASCII
        s = s.translate(str.maketrans("०१२३४५६७८९", "0123456789"))

        # Common Devanagari keywords -> Hinglish/English tokens cleanly
        dev_replacements = [
            (r"मुझे", "mujhe"),
            (r"आज", "today"),
            (r"कल", "tomorrow"),
            (r"सुबह", "subah"),
            (r"दोपहर", "dopahar"),
            (r"शाम", "shaam"),
            (r"रात", "raat"),
            (r"बजे", "baje"),
            (r"तक", "tak"),
            (r"से", "se"),
            (r"के\s*लिए", "for"),
            (r"घंटे|घंटा", "hour"),
            (r"मिनट", "minutes"),
            (r"आधे|आधा", "aadha"),
            (r"डेढ़", "1.5"),
            (r"ढाई", "2.5"),
            (r"एक", "1"),
            (r"दो", "2"),
            (r"तीन", "3"),
            (r"चार", "4"),
            (r"पाँच|पांच", "5"),
            (r"छह", "6"),
            (r"सात", "7"),
            (r"आठ", "8"),
            (r"नौ", "9"),
            (r"दस", "10"),
            (r"ग्यारह", "11"),
            (r"बारह", "12"),
            (r"ज़रूरी|जरूरी|जल्दी|तुरंत", "urgent"),
            (r"पूरा\s*करना\s*है|complete\s*करना\s*है", "complete"),
            (r"पढ़ना\s*है|पढ़ाई\s*करनी\s*है", "study"),
            (r"करना\s*है|करनी\s*है|करने\s*है", "do"),
            (r"जाना\s*है", "go to"),
            (r"लिखना\s*है", "write"),
            (r"भेजना\s*है", "send"),
            (r"बनाना\s*है", "prepare"),
        ]
        for pat, rep in dev_replacements:
            s = re.sub(pat, f" {rep} ", s, flags=re.IGNORECASE)

        lower_orig = s.lower()
        is_morning_ctx = bool(re.search(r"\bsubah\b|\bmorning\b", lower_orig))
        is_evening_ctx = bool(re.search(r"\b(dopahar|shaam|sham|raat|afternoon|evening|night)\b", lower_orig))

        # Hinglish number words before ghante/baje/se/minute
        num_words = [
            ("ek", "1"),
            ("do", "2"),
            ("teen", "3"),
            ("char", "4"),
            ("chaar", "4"),
            ("paanch", "5"),
            ("panch", "5"),
            ("chhe", "6"),
            ("che", "6"),
            ("saat", "7"),
            ("aath", "8"),
            ("nau", "9"),
            ("das", "10"),
            ("gyarah", "11"),
            ("barah", "12"),
        ]
        for hw, dig in num_words:
            s = re.sub(
                rf"\b{hw}\b(?=\s*(?:ghant[aeo]|hour|hrs?|hr|baje|se|min(?:ute)?s?|am|pm))",
                dig,
                s,
                flags=re.IGNORECASE,
            )

        # Durations: aadha/aadhe ghante, dedh ghanta, dhai ghante, N ghante
        s = re.sub(r"\b(?:aadha|aadhe)\s+(?:ghant[aeo]|hour?)\b", "30 minutes", s, flags=re.IGNORECASE)
        s = re.sub(r"\bdedh\s+(?:ghant[aeo]|hour?)\b", "1.5 hours", s, flags=re.IGNORECASE)
        s = re.sub(r"\bdhai\s+(?:ghant[aeo]|hour?)\b", "2.5 hours", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*ghant[aeo]\b", r"\1 hours", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(\d+)\s*(?:minat|mint)\b", r"\1 minutes", s, flags=re.IGNORECASE)

        # Clock range: "1 se 3 baje tak" / "2 se 4 baje" / "1pm se 3pm"
        def _repl_range(m: re.Match) -> str:
            t1, t2 = m.group(1).strip(), m.group(2).strip()
            has_ap = bool(re.search(r"am|pm", t1 + t2, re.I))
            if not has_ap:
                n1 = int(re.match(r"^\d{1,2}", t1).group(0))
                n2 = int(re.match(r"^\d{1,2}", t2).group(0))
                if is_morning_ctx and 5 <= n1 <= 11:
                    t1_f = f"{t1}am"
                    t2_f = f"{t2}am" if n2 <= 11 and n2 >= n1 else f"{t2}pm"
                elif is_evening_ctx or (1 <= n1 <= 8 and n2 <= 11):
                    t1_f = f"{t1}pm"
                    t2_f = f"{t2}pm"
                else:
                    t1_f, t2_f = f"{t1}am", f"{t2}am"
                return f"from {t1_f} to {t2_f}"
            return f"from {t1} to {t2}"

        s = re.sub(
            r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s+se\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s*(?:baje)?(?:\s*tak)?\b",
            _repl_range,
            s,
            flags=re.IGNORECASE,
        )

        # Single start clock: "subah 9 baje" / "shaam 5 baje" / "10 baje"
        def _repl_single_clock(m: re.Match) -> str:
            t = m.group(1).strip()
            if re.search(r"am|pm", t, re.I):
                return f"at {t}"
            n = int(re.match(r"^\d{1,2}", t).group(0))
            if is_morning_ctx or (6 <= n <= 11 and not is_evening_ctx):
                return f"at {t}am"
            return f"at {t}pm"

        s = re.sub(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s+baje\b", _repl_single_clock, s, flags=re.IGNORECASE)

        # Vocabulary & Hinglish verb phrasing cleanup
        vocab = [
            (r"\b(?:zaroori|jaroori|turant|jaldi)\b", "urgent"),
            (r"\b(?:padhna\s+hai|padhai\s+karni\s+hai|padhna|padhai)\b", "study"),
            (r"\b(?:poora|pura)\s+karna\s+hai\b", "complete"),
            (r"\bjana\s+hai\b", "go to"),
            (r"\blikhn[ae]\s+hai\b", "write"),
            (r"\bbhejn[ae]\s+hai\b", "send"),
            (r"\bban[aw]+n[ae]\s+hai\b", "prepare"),
            (r"\b(?:complete|finish)\s+karna\s+hai\b", "complete"),
            (r"\b(?:revise|revision)\s+karna\s+hai\b", "revise"),
            (r"\baaj\b", "today"),
            (r"\bsubah\b", "in the morning"),
            (r"\bdopahar\b", "in the afternoon"),
            (r"\b(?:shaam|sham)\b", "in the evening"),
            (r"\braat\b", "tonight"),
            (r"\b(?:mujhe|mujhko|mera|meri|mere|karna\s+hai|karni\s+hai|karne\s+hai|ke\s+liye|tak|mein|me|par|ko)\b", " "),
            (r"\bkal\b", "tomorrow"),
        ]
        for pat, rep in vocab:
            s = re.sub(pat, f" {rep} ", s, flags=re.IGNORECASE)

        s = re.sub(r"\s+", " ", s).strip(" ,.-")
        return s

    async def translate_hinglish_to_english(
        self,
        text: str,
        user_id: Optional[str] = None,
    ) -> str:
        """Convert Hinglish/Hindi spoken or typed instruction into clear English preserving times & intent."""
        raw = (text or "").strip()
        if not raw:
            return raw

        try:
            routed = await self._router.execute_chat(
                operation=AIOperation.SIMPLE_TASK_EXTRACTION,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Convert the user's Hinglish or Hindi voice transcript into a concise, natural English task command.\n"
                            "Rules:\n"
                            "- Output ONLY valid JSON: {\"english_text\": \"...\"}.\n"
                            "- Keep ALL clock times, ranges, durations, subjects, and urgency faithfully (e.g. 'mujhe aaj 2 se 4 baje tak maths assignment complete karna hai' -> 'Complete maths assignment from 2pm to 4pm').\n"
                            "- Keep 'ek ghante' -> 'for 1 hour', 'aadhe ghante' -> 'for 30 minutes', 'subah 9 baje' -> 'at 9am', 'shaam 5 baje' -> 'at 5pm', 'zaroori' -> 'urgent'."
                        ),
                    },
                    {"role": "user", "content": raw},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_completion_tokens=256,
                user_id=user_id,
            )
            txt = (routed.content or "").strip()
            fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", txt, flags=re.IGNORECASE)
            if fence:
                txt = fence.group(1).strip()
            data = json.loads(_extract_balanced_json_object(txt))
            eng = str(data.get("english_text") or "").strip()
            if eng:
                return eng
        except Exception as exc:
            logger.warning("AI Hinglish-to-English fallback triggered: %s", exc)

        return self._hinglish_to_english_deterministic(raw)

    _WORD_NUMBERS = {
        "half": 0.5,
        "a": 1.0,
        "an": 1.0,
        "one": 1.0,
        "two": 2.0,
        "three": 3.0,
        "four": 4.0,
        "five": 5.0,
        "six": 6.0,
        "seven": 7.0,
        "eight": 8.0,
    }

    @classmethod
    def _extract_duration_minutes_from_text(cls, clause: str) -> tuple[Optional[int], Optional[tuple[int, int]]]:
        """Extract explicit duration minutes and span from natural phrases like '1h 30m', 'half an hour', 'two hours'."""
        combo = re.search(
            r"(?:for\s+)?(\d+)\s*(?:hours?|hrs?|hr|h)\s*(?:and\s+)?(\d+)\s*(?:minutes?|mins?|min|m)\b",
            clause,
            flags=re.IGNORECASE,
        )
        if combo:
            mins = int(combo.group(1)) * 60 + int(combo.group(2))
            return max(15, min(720, mins)), combo.span()

        half_hr = re.search(
            r"(?:for\s+)?(?:a\s+)?half\s*(?:an?\s*)?(?:hours?|hrs?|hr)\b",
            clause,
            flags=re.IGNORECASE,
        )
        if half_hr:
            return 30, half_hr.span()

        quarter_hr = re.search(
            r"(?:for\s+)?(?:a\s+)?quarter\s*(?:of\s+an?\s+)?(?:hours?|hrs?|hr)\b",
            clause,
            flags=re.IGNORECASE,
        )
        if quarter_hr:
            return 15, quarter_hr.span()

        num_dur = re.search(
            r"(?:for\s+)?(\d+(?:\.\d+)?)\s*(hours?|hrs?|hr|minutes?|mins?|min)\b",
            clause,
            flags=re.IGNORECASE,
        )
        if num_dur:
            val = float(num_dur.group(1))
            unit = num_dur.group(2).lower()
            mins = int(round(val * 60 if unit.startswith("h") else val))
            return max(15, min(720, mins)), num_dur.span()

        word_dur = re.search(
            r"(?:for\s+)?\b(one|two|three|four|five|six|seven|eight|an?)\s+(hours?|hrs?|hr)\b",
            clause,
            flags=re.IGNORECASE,
        )
        if word_dur:
            val = cls._WORD_NUMBERS.get(word_dur.group(1).lower(), 1.0)
            return max(15, min(720, int(round(val * 60)))), word_dur.span()

        return None, None

    @classmethod
    def _extract_time_range_from_text(cls, clause: str) -> tuple[Optional[tuple[int, int]], Optional[tuple[int, int]]]:
        """Extract explicit (start_min, end_min) clock bounds from strings like 'from 1pm to 3pm' or '14:00 - 16:00'."""
        norm_clause = re.sub(r"\b([ap])\.\s*m\.?", r"\1m", clause, flags=re.IGNORECASE)
        time_range_re = re.compile(
            r"(?:between|from)?\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s*(?:to|-|–|—|until|till|and)\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm))",
            flags=re.IGNORECASE,
        )
        tr_match = time_range_re.search(norm_clause)
        if not tr_match:
            tr_match = re.search(
                r"(?:between|from)?\s*(\d{1,2}:\d{2})\s*(?:to|-|–|—|until|till)\s*(\d{1,2}:\d{2})",
                norm_clause,
                flags=re.IGNORECASE,
            )
        if not tr_match:
            # Also catch "at 2pm for 2 hours"
            at_dur = re.search(
                r"\bat\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b",
                norm_clause,
                flags=re.IGNORECASE,
            )
            if at_dur:
                s_min = cls._parse_clock_to_mins(at_dur.group(1))
                dur_mins, _ = cls._extract_duration_minutes_from_text(clause)
                if s_min is not None and dur_mins is not None and s_min + dur_mins <= 1440:
                    return (s_min, s_min + dur_mins), at_dur.span()
            return None, None

        raw_s, raw_e = tr_match.group(1).strip(), tr_match.group(2).strip()
        if ("am" in raw_e.lower() or "pm" in raw_e.lower()) and not re.search(r"am|pm", raw_s, re.I):
            suffix = "pm" if "pm" in raw_e.lower() else "am"
            raw_s_num = int(re.match(r"^\d{1,2}", raw_s).group(0))
            raw_e_num = int(re.match(r"^\d{1,2}", raw_e).group(0))
            if raw_s_num < 12 and raw_s_num > raw_e_num and suffix == "pm":
                raw_s = f"{raw_s} am"
            else:
                raw_s = f"{raw_s} {suffix}"

        s_min = cls._parse_clock_to_mins(raw_s)
        e_min = cls._parse_clock_to_mins(raw_e)
        if s_min is None or e_min is None:
            return None, None
        if e_min == s_min:
            return None, None
        if e_min < s_min:
            if e_min + 12 * 60 > s_min and e_min + 12 * 60 <= 1440:
                e_min += 12 * 60
            else:
                return None, None
        return (s_min, min(1440, e_min)), tr_match.span()

    @staticmethod
    def _is_flexible_window_phrase(
        clause: str,
        start_min: int,
        end_min: int,
        exp_dur: Optional[int],
    ) -> bool:
        """
        Distinguish flexible allowed windows ('any time between 12pm and 4pm for 1 hour',
        'within 1pm to 5pm') from exact fixed bookings ('from 1pm to 3pm', '14:00 - 16:00').
        """
        lower_c = (clause or "").lower()
        span_min = max(0, end_min - start_min)
        if re.search(r"\b(?:any\s*time\s+(?:between|from|within)|anytime\s+(?:between|from|within)|within\s+(?:the\s+)?(?:window\s+)?\d)", lower_c):
            return True
        if exp_dur is not None and exp_dur < span_min and re.search(r"\bbetween\b", lower_c):
            return True
        return False

    def _deterministic_parse_smart_tasks(self, text: str) -> List[SmartParsedTaskItem]:
        working_text = text.strip()
        if self.needs_hinglish_translation(working_text):
            working_text = self._hinglish_to_english_deterministic(working_text)

        clauses = [
            c.strip()
            for c in re.split(
                r"(?:\band\s+then\b|\bthen\b|\baur\s+phir\b|\bphir\b|,\s*(?=[a-zA-Z])|\band\b(?=\s+(?:i\s+|complete|do|finish|study|revise|read|write|practice|work|prepare|clean|buy|make))|[;\n]+)",
                working_text,
                flags=re.IGNORECASE,
            )
            if c and c.strip()
        ]
        if not clauses:
            clauses = [working_text]

        items: List[SmartParsedTaskItem] = []

        for clause in clauses:
            explicit_start_hhmm: Optional[str] = None
            explicit_end_hhmm: Optional[str] = None
            explicit_time_12h: Optional[str] = None
            dur_mins = 45
            cleaned_clause = clause

            rng, rng_span = self._extract_time_range_from_text(clause)
            exp_dur, dur_span = self._extract_duration_minutes_from_text(clause)
            time_mode = "duration_only"
            window_time_12h: Optional[str] = None
            if rng is not None and rng_span is not None:
                s_min, e_min = rng
                is_flex_win = self._is_flexible_window_phrase(clause, s_min, e_min, exp_dur)
                if is_flex_win:
                    time_mode = "window"
                    dur_mins = exp_dur if exp_dur is not None else 60
                    window_time_12h = f"{self._mins_to_12h(s_min)} - {self._mins_to_12h(e_min)}"
                    cleaned_clause = (clause[: rng_span[0]] + " " + clause[rng_span[1] :]).strip()
                    if dur_span is not None:
                        cleaned_clause = re.sub(r"\b(?:for\s+)?(?:the\s+)?\d+\s*(?:hours?|hrs?|hr|h|minutes?|mins?|min|m)\b", "", cleaned_clause, flags=re.I).strip()
                    cleaned_clause = re.sub(r"\b(?:any\s*time|anytime|within)\b", "", cleaned_clause, flags=re.I).strip()
                else:
                    time_mode = "fixed"
                    dur_mins = max(15, min(720, e_min - s_min))
                    explicit_start_hhmm = self._mins_to_hhmm(s_min)
                    explicit_end_hhmm = self._mins_to_hhmm(e_min)
                    explicit_time_12h = f"{self._mins_to_12h(s_min)} - {self._mins_to_12h(e_min)}"
                    cleaned_clause = (clause[: rng_span[0]] + " " + clause[rng_span[1] :]).strip()
                    if dur_span is not None and dur_span[0] >= rng_span[1]:
                        cleaned_clause = re.sub(r"\bfor\s+(?:the\s+)?\d+.*$", "", cleaned_clause, flags=re.I).strip()
            elif exp_dur is not None and dur_span is not None:
                dur_mins = exp_dur
                cleaned_clause = (clause[: dur_span[0]] + " " + clause[dur_span[1] :]).strip()

            title = self._clean_spoken_title(cleaned_clause)
            lower_c = clause.lower()
            cat = TaskCategory.STUDY if any(k in lower_c for k in ("math", "study", "assign", "exam", "read", "physics", "bio", "chem", "revision", "revise", "homework")) else TaskCategory.WORK
            load = CognitiveLoad.DEEP_WORK if cat == TaskCategory.STUDY or dur_mins >= 90 else CognitiveLoad.MEDIUM
            prio = (
                TaskPriority.P1
                if re.search(r"\b(urgent|asap|p1|critical|immediately|emergency)\b", lower_c)
                else TaskPriority.P2
                if re.search(r"\b(important|high\s+priority|p2|exam|assignment|assigment)\b", lower_c)
                else TaskPriority.P4
                if re.search(r"\b(low\s+priority|p4|whenever|optional)\b", lower_c)
                else TaskPriority.P3
            )
            pref = PreferredWindow.ANY
            if explicit_start_hhmm:
                sh = int(explicit_start_hhmm.split(":")[0])
                pref = PreferredWindow.MORNING if sh < 12 else PreferredWindow.AFTERNOON if sh < 17 else PreferredWindow.EVENING
            elif "morning" in lower_c:
                pref = PreferredWindow.MORNING
            elif "afternoon" in lower_c:
                pref = PreferredWindow.AFTERNOON
            elif "evening" in lower_c or "night" in lower_c:
                pref = PreferredWindow.EVENING
            if time_mode == "duration_only" and pref != PreferredWindow.ANY:
                time_mode = "preference_only"
            elif rng is not None and time_mode == "window":
                sh = rng[0] // 60
                pref = PreferredWindow.MORNING if sh < 12 else PreferredWindow.AFTERNOON if sh < 17 else PreferredWindow.EVENING

            items.append(
                SmartParsedTaskItem(
                    title=title,
                    category=cat,
                    priority=prio,
                    cognitive_load=load,
                    duration_minutes=dur_mins,
                    preferred_window=pref,
                    explicit_start_hhmm=explicit_start_hhmm,
                    explicit_end_hhmm=explicit_end_hhmm,
                    explicit_time_12h=explicit_time_12h,
                    time_mode=time_mode,
                    window_time_12h=window_time_12h,
                    scheduled_today=bool(explicit_start_hhmm and explicit_end_hhmm),
                )
            )
        return items

    async def parse_smart_tasks(
        self,
        text: str,
        timezone_name: str = "Asia/Kolkata",
        user_id: Optional[str] = None,
    ) -> tuple[List[SmartParsedTaskItem], str]:
        """
        Parse single or multiple tasks from natural language or spoken transcripts,
        preserving explicit clock intervals (e.g. 'from 1pm to 3pm') cleanly.
        """
        system_prompt = (
            "You extract ONE or MULTIPLE tasks from a user's spoken or typed description.\n"
            "The input may be English, Hinglish (Hindi+English mix in Latin script like 'mujhe aaj 2 se 4 baje tak maths assignment complete karna hai' or 'kal subah 9 baje ek ghante gym jana hai'), or Devanagari Hindi.\n"
            "Output ONLY valid JSON: {\"items\": [ ... ]}.\n"
            "Each item in `items` must have exact keys:\n"
            "- `title`: concise clean English action title (ALWAYS convert Hinglish/Hindi into clean natural English, e.g. 'mujhe aaj maths assignment complete karna hai' -> 'Complete Maths Assignment', 'kal subah gym jana hai' -> 'Go To Gym'). Fix obvious typos while preserving all task subjects.\n"
            "- `category`: one of work, study, health, personal, chore, creative.\n"
            "- `priority`: one of P1, P2, P3, P4 (P1=urgent/critical/asap/zaroori/turant, P2=important/exam/assignment, P3=normal, P4=low).\n"
            "- `cognitive_load`: one of deep_work, medium, light, restorative.\n"
            "- `duration_minutes`: positive integer minutes (if start/end times are given, MUST equal exact difference in minutes, e.g. '1pm to 3pm' or '2 se 4 baje' => 120; 'ek ghanta' => 60; 'aadha ghanta' => 30; otherwise stated duration or 45).\n"
            "- `preferred_window`: one of morning (subah), afternoon (dopahar), evening (shaam/raat), any.\n"
            "- `explicit_start_hhmm`: 24-hour 'HH:MM' string ONLY if a specific clock time is stated (e.g. 'from 1pm to 3pm' or '2 se 4 baje' -> '13:00' / '14:00'), else null.\n"
            "- `explicit_end_hhmm`: 24-hour 'HH:MM' string ONLY if a specific clock end time (or start+duration like 'at 2pm for 1h' / 'subah 9 baje ek ghante') is stated, else null."
        )

        try:
            routed = await self._router.execute_chat(
                operation=AIOperation.ROUTINE_PARSING,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps({"text": text.strip(), "timezone": timezone_name})},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_completion_tokens=2048,
                user_id=user_id,
            )
            raw = (routed.content or "").strip()
            fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE)
            if fence:
                raw = fence.group(1).strip()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = json.loads(_extract_balanced_json_object(raw))
            raw_items = payload.get("items") or []
            parsed_items: List[SmartParsedTaskItem] = []

            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                raw_t = str(entry.get("title") or "").strip()
                if not raw_t:
                    continue
                s_hhmm = entry.get("explicit_start_hhmm")
                e_hhmm = entry.get("explicit_end_hhmm")
                s_min = self._parse_clock_to_mins(str(s_hhmm)) if s_hhmm else None
                e_min = self._parse_clock_to_mins(str(e_hhmm)) if e_hhmm else None

                dur = entry.get("duration_minutes")
                try:
                    dur_int = int(dur) if dur is not None else 45
                except (TypeError, ValueError):
                    dur_int = 45

                explicit_12h = None
                norm_s = None
                norm_e = None
                if s_min is not None and e_min is not None:
                    if e_min <= s_min:
                        if e_min + 12 * 60 > s_min and e_min + 12 * 60 <= 1440:
                            e_min += 12 * 60
                        else:
                            e_min = None
                    if e_min is not None:
                        dur_int = max(15, min(720, e_min - s_min))
                        norm_s = self._mins_to_hhmm(s_min)
                        norm_e = self._mins_to_hhmm(e_min)
                        explicit_12h = f"{self._mins_to_12h(s_min)} - {self._mins_to_12h(e_min)}"
                elif s_min is not None and dur_int > 0:
                    e_calc = min(1440, s_min + max(15, min(720, dur_int)))
                    norm_s = self._mins_to_hhmm(s_min)
                    norm_e = self._mins_to_hhmm(e_calc)
                    explicit_12h = f"{self._mins_to_12h(s_min)} - {self._mins_to_12h(e_calc)}"

                dur_int = max(15, min(1440, dur_int))

                try:
                    cat = TaskCategory(str(entry.get("category") or "work").lower())
                except ValueError:
                    cat = TaskCategory.WORK
                try:
                    prio = TaskPriority(str(entry.get("priority") or "P3").upper())
                except ValueError:
                    prio = TaskPriority.P3
                try:
                    load = CognitiveLoad(str(entry.get("cognitive_load") or "medium").lower())
                except ValueError:
                    load = CognitiveLoad.MEDIUM
                try:
                    pref = PreferredWindow(str(entry.get("preferred_window") or "any").lower())
                except ValueError:
                    pref = PreferredWindow.ANY

                parsed_items.append(
                    SmartParsedTaskItem(
                        title=raw_t[:255],
                        category=cat,
                        priority=prio,
                        cognitive_load=load,
                        duration_minutes=dur_int,
                        preferred_window=pref,
                        explicit_start_hhmm=norm_s,
                        explicit_end_hhmm=norm_e,
                        explicit_time_12h=explicit_12h,
                        time_mode="fixed" if (norm_s and norm_e) else ("preference_only" if pref != PreferredWindow.ANY else "duration_only"),
                        scheduled_today=bool(norm_s and norm_e),
                    )
                )

            # Deterministic guardrail verification against user text (never drop explicit clock ranges or durations)
            if len(parsed_items) == 1:
                only = parsed_items[0]
                guard_text = (
                    self._hinglish_to_english_deterministic(text)
                    if self.needs_hinglish_translation(text)
                    else text
                )
                text_rng, _ = self._extract_time_range_from_text(guard_text)
                text_dur, _ = self._extract_duration_minutes_from_text(guard_text)
                lower_full = guard_text.lower()

                # Ensure English title even if model echoed Devanagari
                if re.search(r"[\u0900-\u097F]", only.title):
                    only.title = self._clean_spoken_title(guard_text)

                if text_rng is not None:
                    rs, re_m = text_rng
                    if self._is_flexible_window_phrase(guard_text, rs, re_m, text_dur):
                        only.time_mode = "window"
                        only.window_time_12h = f"{self._mins_to_12h(rs)} - {self._mins_to_12h(re_m)}"
                        only.explicit_start_hhmm = None
                        only.explicit_end_hhmm = None
                        only.explicit_time_12h = None
                        only.duration_minutes = text_dur if text_dur is not None else min(60, max(15, re_m - rs))
                        only.scheduled_today = False
                    else:
                        only.time_mode = "fixed"
                        only.window_time_12h = None
                        only.explicit_start_hhmm = self._mins_to_hhmm(rs)
                        only.explicit_end_hhmm = self._mins_to_hhmm(re_m)
                        only.explicit_time_12h = f"{self._mins_to_12h(rs)} - {self._mins_to_12h(re_m)}"
                        only.duration_minutes = max(15, min(720, re_m - rs))
                        only.scheduled_today = True
                    sh = rs // 60
                    only.preferred_window = (
                        PreferredWindow.MORNING if sh < 12 else PreferredWindow.AFTERNOON if sh < 17 else PreferredWindow.EVENING
                    )
                elif text_dur is not None and not only.explicit_start_hhmm:
                    only.duration_minutes = text_dur

                if re.search(r"\b(urgent|asap|p1|critical|immediately|emergency)\b", lower_full):
                    only.priority = TaskPriority.P1
                elif re.search(r"\b(p2|high\s+priority)\b", lower_full) and only.priority in {TaskPriority.P3, TaskPriority.P4}:
                    only.priority = TaskPriority.P2
                elif re.search(r"\b(low\s+priority|p4)\b", lower_full):
                    only.priority = TaskPriority.P4

            if parsed_items:
                return parsed_items, routed.executed_model
        except Exception as exc:
            logger.warning("AI multi-task parse fallback triggered: %s", exc)

        return self._deterministic_parse_smart_tasks(text), "deterministic-parser"


task_understanding_service = TaskUnderstandingService()
