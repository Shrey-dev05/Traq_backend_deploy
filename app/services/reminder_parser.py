from __future__ import annotations

import calendar
from datetime import date, datetime, time, timedelta, timezone
import json
import re
from typing import Any, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, field_validator

from app.ai.model_router import AIOperation, ModelRouter, model_router
from app.core.logging import logger
from app.schemas.reminder import RecurrenceRuleSchema, ReminderParseProposal, ReminderSource


def _safe_tz(tz_name: Optional[str]) -> ZoneInfo:
    try:
        return ZoneInfo((tz_name or "").strip() or "Asia/Kolkata")
    except (ZoneInfoNotFoundError, Exception):
        return ZoneInfo("UTC")


class _ReminderLLMOutput(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    english_translation: Optional[str] = None
    notes: Optional[str] = None
    category: Optional[str] = None
    local_date: Optional[str] = Field(
        default=None,
        description="YYYY-MM-DD in user timezone ONLY if explicitly stated or implied by relative day like today/tomorrow/aaj/kal/parso/weekday or explicit calendar date.",
    )
    local_time_hhmm: Optional[str] = Field(
        default=None,
        description="24h HH:MM ONLY if explicitly unambiguous (AM/PM or subah/dopahar/shaam/raat clear). Otherwise null.",
    )
    relative_offset_minutes: Optional[int] = Field(
        default=None,
        description="Minutes from reference_local_datetime when user specifies countdown like 'in 20 minutes' or '20 minute baad'. Otherwise null.",
    )
    recurrence_frequency: Optional[str] = Field(default="none", description="none, daily, weekly, monthly")
    recurrence_interval: int = Field(default=1, ge=1, le=52)
    recurrence_days_of_week: list[int] = Field(default_factory=list, description="0=Sun..6=Sat")
    recurrence_day_of_month: Optional[int] = Field(default=None)
    contact_reference: Optional[str] = None
    location_reference: Optional[str] = None
    detected_language: Optional[str] = Field(default=None, description="en, hinglish, or hi")
    needs_clarification: bool = False
    clarification_question: Optional[str] = None

    @field_validator("recurrence_frequency", mode="before")
    @classmethod
    def _coerce_freq(cls, v: Any) -> str:
        s = str(v or "none").strip().lower()
        return s if s in {"none", "daily", "weekly", "monthly"} else "none"

    @field_validator("recurrence_interval", mode="before")
    @classmethod
    def _coerce_interval(cls, v: Any) -> int:
        if v is None or v == "":
            return 1
        try:
            return max(1, min(52, int(v)))
        except (TypeError, ValueError):
            return 1

    @field_validator("recurrence_days_of_week", mode="before")
    @classmethod
    def _coerce_dow(cls, v: Any) -> list[int]:
        if not v or not isinstance(v, list):
            return []
        out: list[int] = []
        for item in v:
            try:
                num = int(item)
                if 0 <= num <= 6:
                    out.append(num)
            except (TypeError, ValueError):
                continue
        return sorted(set(out))

    @field_validator("recurrence_day_of_month", mode="before")
    @classmethod
    def _coerce_dom(cls, v: Any) -> Optional[int]:
        if v is None or v == "":
            return None
        try:
            num = int(v)
            return num if 1 <= num <= 31 else None
        except (TypeError, ValueError):
            return None

    @field_validator("relative_offset_minutes", mode="before")
    @classmethod
    def _coerce_rel_mins(cls, v: Any) -> Optional[int]:
        if v is None or v == "":
            return None
        try:
            num = int(round(float(v)))
            return num if 1 <= num <= 10080 else None
        except (TypeError, ValueError):
            return None

    @field_validator("needs_clarification", mode="before")
    @classmethod
    def _coerce_bool(cls, v: Any) -> bool:
        if v is None:
            return False
        return bool(v)


def _extract_balanced_json(text: str) -> str:
    raw = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw[start : end + 1]
    return raw


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_URDU_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_HINGLISH_MARKERS_RE = re.compile(
    r"[\u0900-\u097F\u0600-\u06FF]|\b(?:"
    r"mujhe|mujhko|apna|apni|apne|yaad|dilana|dila\s*dena|dilao|rakhna|lagao|laga\s*do|"
    r"aaj|kal|parso|narso|subah|savere|dopahar|shaam|sham|raat|"
    r"baje|saade|sade|sava|sawa|paune|dedh|dhai|aadha|aadhe|"
    r"ghante|ghanta|minat|baad|mein|tarikh|tareekh|"
    r"har\s+roz|rozana|har\s+din|har\s+hafte|har\s+mahine|"
    r"somwar|somvar|mangalwar|mangalvar|budhwar|budhvar|"
    r"guruwar|veerwar|shukrawar|shukravar|shaniwar|shanivar|ravivar|itwar|"
    r"karna|karni|karne|lena|leni|dena|dene|jana|bhejna|bharna|uthna|"
    r"dawai|dawa|goli|doodh|bijli|mummy|papa|ko|ka|ki|ke"
    r")\b",
    flags=re.IGNORECASE,
)

_TIME_OR_COUNTDOWN_CUE_RE = re.compile(
    r"\b(?:"
    r"\d{1,2}(?::\d{2})?\s*(?:am|pm)|"
    r"(?:[01]?\d|2[0-3]):[0-5]\d|"
    r"(?:saade|sade|sava|sawa|paune)\s*\d{1,2}|"
    r"(?:dedh|dhai)\s*baje|"
    r"\d{1,2}(?::\d{2})?\s*baje|"
    r"in\s+(?:\d+|half\s+an|an|a)\s*(?:min|mins|minute|minutes|hr|hrs|hour|hours)|"
    r"(?:\d+|ek|do|teen|chaar|char|paanch|panch|aadhe|aadha|dedh|dhai)\s*"
    r"(?:minute|minutes|min|mins|minat|ghante|ghanta|ghanto|hour|hours|hr|hrs)\s*(?:baad|mein|me|ke\s+baad)|"
    r"morning|afternoon|evening|night|tonight|noon|midnight|"
    r"subah|savere|dopahar|shaam|sham|raat|aadhi\s+raat"
    r")\b",
    flags=re.IGNORECASE,
)

_MONTH_MAP = {
    "jan": 1, "january": 1, "janvari": 1,
    "feb": 2, "february": 2, "farvari": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12, "disambar": 12,
}
_MONTH_NAMES_PATTERN = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))


def _detect_input_language(text: str, stt_lang: Optional[str] = None) -> str:
    raw = (text or "").strip()
    has_dev = bool(_DEVANAGARI_RE.search(raw))
    has_hinglish = bool(_HINGLISH_MARKERS_RE.search(raw))
    has_latin = bool(re.search(r"[A-Za-z]", raw))
    stt_norm = (stt_lang or "").strip().lower()

    if has_dev and not has_latin:
        return "hi"
    if has_dev or has_hinglish or stt_norm in {"hi", "hindi", "ur", "urdu"}:
        return "hinglish" if has_latin else "hi"
    return "en"


def _normalize_script_and_hinglish(text: str) -> str:
    """
    Convert Devanagari / common Urdu-script Whisper output and Hinglish number/time idioms
    into uniform Romanized time/date expressions while preserving subjects and contact/location nouns.
    """
    s = (text or "").strip()
    if not s:
        return s

    # Convert Devanagari and Arabic-Indic digits to ASCII digits
    s = s.translate(str.maketrans("०१२३४५६७८९۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"))

    script_replacements = [
        # Devanagari Hindi months & common reminder tokens
        (r"जनवरी", "january"), (r"फ़रवरी|फरवरी", "february"), (r"मार्च", "march"),
        (r"अप्रैल", "april"), (r"मई", "may"), (r"जून", "june"),
        (r"जुलाई", "july"), (r"अगस्त", "august"), (r"सितंबर|सितम्बर", "september"),
        (r"अक्टूबर", "october"), (r"नवंबर|नवम्बर", "november"), (r"दिसंबर|दिसम्बर", "december"),
        (r"मुझे", "mujhe"),
        (r"अपना|अपनी|अपने", "my"),
        (r"याद\s*दिलाना|याद\s*दिला\s*देना|याद\s*दिलाओ", "yaad dilana"),
        (r"रिमाइंडर", "reminder"),
        (r"आज", "aaj"),
        (r"परसों", "parso"),
        (r"कल", "kal"),
        (r"सुबह|सवेरे", "subah"),
        (r"दोपहर", "dopahar"),
        (r"शाम", "shaam"),
        (r"रात", "raat"),
        (r"बजे", "baje"),
        (r"साढ़े|साढे", "saade"),
        (r"सवा", "sava"),
        (r"पौने", "paune"),
        (r"डेढ़|डेढ", "dedh"),
        (r"ढाई", "dhai"),
        (r"आधे|आधा", "aadhe"),
        (r"घंटे|घंटा", "ghante"),
        (r"मिनट", "minute"),
        (r"बाद", "baad"),
        (r"में", "mein"),
        (r"को", "ko"),
        (r"तारीख|तारीख़", "tarikh"),
        (r"हर\s*रोज़|हर\s*रोज|रोज़ाना|रोजाना", "har roz"),
        (r"हर\s*हफ्ते|हर\s*सप्ताह", "har hafte"),
        (r"हर\s*महीने", "har mahine"),
        (r"सोमवार", "somwar"), (r"मंगलवार", "mangalwar"), (r"बुधवार", "budhwar"),
        (r"गुरुवार|वीरवार", "guruwar"), (r"शुक्रवार", "shukrawar"),
        (r"शनिवार", "shaniwar"), (r"रविवार", "ravivar"),
        (r"मम्मी|माँ", "mom"),
        (r"पापा", "dad"),
        (r"दवाई|दवा", "medicine"),
        (r"दूध", "milk"),
        (r"बिजली", "electricity"),
        (r"बिल", "bill"),
        (r"असाइनमेंट", "assignment"),
        (r"सबमिट", "submit"),
        (r"कॉल", "call"),
        (r"करना\s*है|करनी\s*है|करने\s*है", "karna hai"),
        (r"लेना\s*है|लेनी\s*है", "lena hai"),
        (r"देना\s*है|देनी\s*है", "dena hai"),
        (r"जाना\s*है", "jana hai"),
        (r"भेजना\s*है", "bhejna hai"),
        (r"भरना\s*है|पे\s*करना\s*है", "pay karna hai"),
        (r"एक", "1"), (r"दो", "2"), (r"तीन", "3"), (r"चार", "4"),
        (r"पाँच|पांच", "5"), (r"छह|छः", "6"), (r"सात", "7"), (r"आठ", "8"),
        (r"नौ", "9"), (r"दस", "10"), (r"ग्यारह", "11"), (r"बारह", "12"),
        # Urdu script words sometimes produced by Whisper on Hindi/Hinglish speech
        (r"جنوری", "january"), (r"فروری", "february"), (r"مارچ", "march"),
        (r"اپریل", "april"), (r"مئی", "may"), (r"جون", "june"),
        (r"جولائی", "july"), (r"اگست", "august"), (r"ستمبر", "september"),
        (r"اکتوبر", "october"), (r"نومبر", "november"), (r"دسمبر", "december"),
        (r"مجھے", "mujhe"), (r"یاد\s*دلانا|یاد\s*دلا\s*دینا", "yaad dilana"),
        (r"آج", "aaj"), (r"پرسوں", "parso"), (r"کل", "kal"),
        (r"صبح", "subah"), (r"دوپہر", "dopahar"), (r"شام", "shaam"), (r"رات", "raat"),
        (r"بجے", "baje"), (r"منٹ", "minute"), (r"گھنٹے|گھنٹہ", "ghante"),
        (r"بعد", "baad"), (r"میں", "mein"), (r"کو", "ko"), (r"تاریخ", "tarikh"),
        (r"ہر\s*روز|روزانہ", "har roz"), (r"ہر\s*ہفتے", "har hafte"), (r"ہر\s*مہینے", "har mahine"),
        (r"ساڑھے", "saade"), (r"سوا", "sava"), (r"پونے", "paune"), (r"آدھے", "aadhe"),
        (r"ممی", "mom"), (r"پاپا", "dad"), (r"دوائی", "medicine"), (r"دودھ", "milk"),
        (r"بجلی", "electricity"), (r"بل", "bill"), (r"اسائنمنٹ", "assignment"),
        (r"سبمٹ", "submit"), (r"میٹنگ", "meeting"), (r"کال", "call"),
        (r"کرنا\s*ہے|کرنی\s*ہے", "karna hai"), (r"دینی\s*ہے|دینا\s*ہے", "dena hai"),
        (r"ایک", "1"), (r"دو", "2"), (r"تین", "3"), (r"چار", "4"), (r"پانچ", "5"),
        (r"چھ", "6"), (r"سات", "7"), (r"آٹھ", "8"), (r"نو", "9"), (r"دس", "10"),
        (r"گیارہ", "11"), (r"بارہ", "12"),
    ]
    for pat, rep in script_replacements:
        s = re.sub(pat, f" {rep} ", s, flags=re.IGNORECASE)

    # Phonetic & elongated Hinglish ASR/Whisper repair before normalization
    phonetic_repairs = [
        (r"\b(\d{1,2}(?::\d{2})?)\s*(?:budget|budge|b[a]+j[ae]+y?|bje)\b", r"\1 baje"),
        (r"\bb[a]+j[ae]+y?\b", "baje"),
        (r"\b(?:su+b+a*h+a*|so+b+a*h+)\b", "subah"),
        (r"\bs[au]+v[ei]+r[ei]+\b", "savere"),
        (r"\bd[ou]+p[ae]*h[ae]*r\b", "dopahar"),
        (r"\bsh[a]+m+\b", "shaam"),
        (r"\bsh[y]+[a]+m+(?=\s+(?:ko|mein|me|\d|baje|saade|sadhe|sava|paune)\b)", "shaam"),
        (r"\br[a]+t+(?=\s*(?:ko|mein|me|\d|baje|saade|sadhe|sava|paune)|$)", "raat"),
        (r"\bka+l\b", "kal"),
        (r"\b(?:sadhe|sadey|saadey|saadhe)\b", "saade"),
        (r"\bpone(?=\s+(?:\d|ek|do|teen|chaar|char|paanch|panch|chhe|che|chay|saat|aath|ath|nau|das|gyarah|barah)\b)", "paune"),
        (r"\bderh\b", "dedh"),
        (r"\b(?:aadha|adha|adhe)\b", "aadhe"),
        (r"\bparson(?=\s*(?:subah|dopahar|shaam|sham|raat|\d|baje|ko|mein))", "parso"),
        (r"\b(?:aj|age)(?=\s*(?:subah|dopahar|shaam|sham|raat))", "aaj"),
        (r"\byad\s+(dilana|dila\s*dena|dilao|rakhna)\b", r"yaad \1"),
        (r"\bhar\s+roj\b|\brojana\b", "har roz"),
        (r"\b(?:ghantay|gante)\b", "ghante"),
        (r"\b(?:tareekh|tareek|tarik)\b", "tarikh"),
    ]
    for pat, rep in phonetic_repairs:
        s = re.sub(pat, rep, s, flags=re.IGNORECASE)

    # Whisper sometimes transcribes "kal" as "call" when another Hinglish verb is present
    if re.search(r"\b(?:karna|karni|karne|dena|deni|lena|leni|bhejna|submit|bharna|jana|uthna|yaad)\b", s, re.IGNORECASE):
        s = re.sub(r"\bcall\b(?=\s+(?:subah|dopahar|shaam|sham|raat)\b)", "kal", s, flags=re.IGNORECASE)

    # Normalize a.m. / p.m. / o'clock
    s = re.sub(r"\b([ap])\s*\.\s*m\s*\.?", r"\1m", s, flags=re.IGNORECASE)
    s = re.sub(r"\bo'?\s*clock\b", "", s, flags=re.IGNORECASE)

    # Hinglish spoken numbers before units OR after fractional/period markers (e.g. "saade saat", "subah aath")
    num_words = [
        ("ek", "1"), ("aik", "1"), ("do", "2"), ("teen", "3"),
        ("chaar", "4"), ("char", "4"), ("paanch", "5"), ("panch", "5"),
        ("chhe", "6"), ("che", "6"), ("chay", "6"),
        ("saat", "7"), ("aath", "8"), ("ath", "8"),
        ("nau", "9"), ("das", "10"), ("gyarah", "11"), ("barah", "12"),
        ("pandrah", "15"), ("bees", "20"), ("pachees", "25"),
        ("tees", "30"), ("chalis", "40"), ("pachas", "50"), ("saath", "60"),
    ]
    for hw, dig in num_words:
        s = re.sub(
            rf"\b{hw}\b(?=\s*(?:baje|budget|budge|bajay|ghant[aeo]|hour|hrs?|hr|min(?:ute|at)?s?|tarikh|tareekh|din|am|pm|{_MONTH_NAMES_PATTERN}))",
            dig,
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(
            rf"\b(saade|sava|sawa|paune|subah|savere|dopahar|shaam|sham|raat)\s+{hw}\b",
            rf"\1 {dig}",
            s,
            flags=re.IGNORECASE,
        )

    # Recover "N budget/bajay" exposed after spoken number conversion (e.g. "aath budget" -> "8 baje")
    s = re.sub(r"\b(\d{1,2}(?::\d{2})?)\s*(?:budget|budge|bajay|bajey|bje|baja)\b", r"\1 baje", s, flags=re.IGNORECASE)

    s = re.sub(r"\s+", " ", s).strip()
    return s


def _adjust_hour_for_period(hour_12: int, is_morning: bool, is_afternoon: bool, is_evening_or_night: bool, is_night: bool = False) -> int:
    """Convert 1..12 spoken hour into 24-hour clock given period hints."""
    if hour_12 == 12:
        if is_night:
            return 0
        return 12
    if is_morning:
        return hour_12
    if is_afternoon or is_evening_or_night:
        if 1 <= hour_12 <= 11:
            return hour_12 + 12
    return hour_12


def _hinglish_to_english_simple(s: str) -> str:
    """Offline fallback translator converting normalized Hinglish action phrases to readable English."""
    out = s.strip()
    # Direct verb / noun phrase normalizations for deterministic offline readability
    replacements = [
        (r"\bmummy\b", "Mom"),
        (r"\bpapa\b", "Dad"),
        (r"\bdawai\b|\bdawa\b|\bgoli\b", "medicine"),
        (r"\bdoodh\b", "milk"),
        (r"\bsabzi\b", "vegetables"),
        (r"\bpaani\b|\bpani\b", "water"),
        (r"\bbijli\b", "electricity"),
        (r"\bapna\b|\bapni\b|\bapne\b", "my"),
        (r"\bassignment\s+submit\b", "submit assignment"),
        (r"\bsubmit\s+karna\b|\bsubmit\s+karni\b", "submit"),
        (r"\bcall\s+karna\b|\bphone\s+karna\b", "call"),
        (r"\bbharna\b|\bpay\s+karna\b", "pay"),
        (r"\b([A-Za-z]+)\s+ko\s+call\b", r"Call \1"),
        (r"\b([A-Za-z]+)\s+ko\s+phone\b", r"Call \1"),
        (r"\b([A-Za-z]+)\s+ko\s+medicine\s+(?:dena|deni|dene)\b", r"Give medicine to \1"),
        (r"\b([A-Za-z]+)\s+ko\s+text\b", r"Text \1"),
        (r"\b([A-Za-z]+)\s+ko\s+message\b", r"Message \1"),
        (r"\bmilk\s+(?:lena|leni)\b", "Buy milk"),
        (r"\bvegetables\s+(?:lena|leni)\b", "Buy vegetables"),
        (r"\bmedicine\s+(?:lena|leni)\b", "Take medicine"),
        (r"\bwater\s+(?:peena|pina)\b", "Drink water"),
        (r"\belectricity\s+bill\s+pay\b", "Pay electricity bill"),
    ]
    for pat, rep in replacements:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


class ReminderParserService:
    """
    Bilingual (English + Hinglish/Hindi) quick-reminder extractor backed by Groq AI + deterministic guardrails.
    Extracts what to remember, when (date/recurrence), and at what time without inventing missing times.
    For Hinglish/Hindi input, converts action & summary cleanly into English.
    """

    def __init__(self, router: Optional[ModelRouter] = None):
        self._router = router or model_router

    @staticmethod
    def _clean_title(text: str, hinglish_mode: bool = False) -> str:
        s = (text or "").strip()
        # Strip reminder command clauses anywhere in the sentence (start, middle, or end)
        s = re.sub(
            r"[,;.\s]*\b(?:please\s+|kindly\s+)?(?:can\s+you\s+|could\s+you\s+)?"
            r"(?:remind\s+me(?:\s+(?:about\s+it|of\s+that|for\s+that|to|that|about))?|"
            r"set\s+(?:a\s+)?reminder(?:\s+(?:for|to|of|about))?|"
            r"don'?t\s+forget\s+to|remember\s+to|"
            r"(?:mujhe|mujhko|mera|meri|mere)\s+(?:ye|yeh|iss?|is)?\s*|"
            r"(?:ka\s+|ki\s+|ke\s+)?(?:yaad\s+dilana|yaad\s+dila\s+dena|yaad\s+dilao|yaad\s+rakhna|"
            r"yaad\s+karwana|reminder\s+lagao|reminder\s+laga\s+do|reminder\s+set\s+karo|bata\s+dena))\b[,;.\s]*",
            " ",
            s,
            flags=re.IGNORECASE,
        )
        # Strip leading personal-intent wrappers ("I want to submit...", "I have to...", "I need to...")
        s = re.sub(
            r"^(?:i\s+(?:want\s+to|need\s+to|have\s+to|would\s+like\s+to|'d\s+like\s+to|'ve\s+got\s+to|gotta)|we\s+need\s+to|to)\s+",
            "",
            s.strip(),
            flags=re.IGNORECASE,
        )
        # Strip Hinglish verb-end fillers
        s = re.sub(
            r"\b(?:karna\s+hai|karni\s+hai|karne\s+hai|lena\s+hai|leni\s+hai|dena\s+hai|dene\s+hai|"
            r"dene\s+ka|lena\s+ka|karne\s+ka|jana\s+hai|bhejna\s+hai|bharna\s+hai|hai)\s*$",
            "",
            s,
            flags=re.IGNORECASE,
        )
        if hinglish_mode:
            s = _hinglish_to_english_simple(s)
            s = re.sub(r"\b(?:ko|ke|ki|ka|se|mein|me|par)\b(?=\s*$)", "", s, flags=re.IGNORECASE)
        # Strip dangling prepositions left after removing date/time ("submit my assignment on", "call Mom at")
        s = re.sub(r"(?:\s+(?:on|at|by|for|in|from|the))+\s*$", "", s.strip(), flags=re.IGNORECASE)
        s = re.sub(r"\s+", " ", s).strip(" ,.-:")
        if not s:
            return "Reminder"
        return (s[0].upper() + s[1:])[:255]

    @staticmethod
    def _infer_category(lower: str) -> Optional[str]:
        if re.search(r"\b(doctor|appointment|pill|meds|medicine|dawai|dawa|goli|gym|workout|water|paani|health)\b", lower):
            return "health"
        if re.search(r"\b(bill|bijli|pay|rent|emi|bank|tax|invoice|recharge|paisa|paise)\b", lower):
            return "finance"
        if re.search(r"\b(submit|assignment|exam|study|padhai|homework|lecture|quiz|project)\b", lower):
            return "study"
        if re.search(r"\b(buy|milk|doodh|sabzi|grocer|market|shop|pick\s+up|pharmacy|ration|khareed)\b", lower):
            return "errand"
        if re.search(r"\b(meeting|report|deploy|review|office|standup|sync|presentation)\b", lower):
            return "work"
        if re.search(r"\b(call|phone|text|email|message|ping|mom|mummy|dad|papa|rahul|client|boss|baat)\b", lower):
            return "personal"
        return None

    @staticmethod
    def _parse_explicit_calendar_date(lower: str, ref_local: datetime) -> Tuple[Optional[date], Optional[str]]:
        """
        Parse explicit month+day or ISO date expressions like:
        '7th of December', 'December 7', '7 Dec 2026', '2026-12-07'.
        Returns (parsed_date, matched_substring_pattern).
        """
        ref_d = ref_local.date()

        def _build_future_date(yr: Optional[int], mo: int, dy: int) -> Optional[date]:
            y = yr or ref_d.year
            try:
                cand = date(y, mo, dy)
            except ValueError:
                return None
            if yr is None and cand < ref_d:
                try:
                    cand = date(ref_d.year + 1, mo, dy)
                except ValueError:
                    return None
            return cand

        # 1. ISO date YYYY-MM-DD
        iso_m = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", lower)
        if iso_m:
            try:
                return date(int(iso_m.group(1)), int(iso_m.group(2)), int(iso_m.group(3))), iso_m.group(0)
            except ValueError:
                pass

        # 2. Day + Month: "7th of December", "7 December 2026", "7 Dec"
        dm_m = re.search(
            rf"\b(?:on\s+(?:the\s+)?)?(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_NAMES_PATTERN})(?:\s*,?\s*(20\d{{2}}))?(?:\s+ko)?\b",
            lower,
        )
        if dm_m:
            dy = int(dm_m.group(1))
            mo = _MONTH_MAP[dm_m.group(2)]
            yr = int(dm_m.group(3)) if dm_m.group(3) else None
            d_obj = _build_future_date(yr, mo, dy)
            if d_obj is not None:
                return d_obj, dm_m.group(0)

        # 3. Month + Day: "December 7th", "Dec 7, 2026"
        md_m = re.search(
            rf"\b(?:on\s+)?({_MONTH_NAMES_PATTERN})\s+(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(20\d{{2}}))?(?:\s+ko)?\b",
            lower,
        )
        if md_m:
            mo = _MONTH_MAP[md_m.group(1)]
            dy = int(md_m.group(2))
            yr = int(md_m.group(3)) if md_m.group(3) else None
            d_obj = _build_future_date(yr, mo, dy)
            if d_obj is not None:
                return d_obj, md_m.group(0)

        return None, None

    @staticmethod
    def _parse_hinglish_or_english_time(
        lower: str,
    ) -> Tuple[Optional[time], bool, Optional[str], bool]:
        """
        Parse explicit clock time from normalized text.
        Returns (chosen_time, needs_clarification, clarification_question, is_bare_hour_ambiguity).
        """
        has_morning = bool(re.search(r"\b(morning|subah|savere|am)\b", lower))
        has_afternoon = bool(re.search(r"\b(afternoon|dopahar)\b", lower))
        has_night = bool(re.search(r"\b(night|tonight|raat)\b", lower))
        has_evening = bool(re.search(r"\b(evening|shaam|sham)\b", lower))
        has_period_ctx = has_morning or has_afternoon or has_evening or has_night

        def _fmt_ambig(hr: int, mn: int) -> str:
            return f"Did you mean {hr}:{mn:02d} AM or {hr}:{mn:02d} PM?"

        # 1. Explicit AM / PM clock: "9 AM", "3:00 pm", "6 baje pm"
        clock_explicit = re.search(r"\b(?:at|@|by)?\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", lower)
        if clock_explicit:
            hh = int(clock_explicit.group(1))
            mm = int(clock_explicit.group(2) or "0")
            ap = clock_explicit.group(3)
            if 1 <= hh <= 12 and 0 <= mm <= 59:
                if ap == "pm" and hh < 12:
                    hh += 12
                elif ap == "am" and hh == 12:
                    hh = 0
                return time(hh, mm), False, None, False

        # 2. Strict 24h HH:MM when hour >= 13 or == 00 (or explicit 0X:XX)
        clock_24h = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", lower)
        if clock_24h:
            hh = int(clock_24h.group(1))
            mm = int(clock_24h.group(2))
            if hh >= 13 or hh == 0 or clock_24h.group(1).startswith("0"):
                return time(hh, mm), False, None, False
            if has_period_ctx:
                adj = _adjust_hour_for_period(hh, has_morning, has_afternoon, has_evening or has_night, has_night)
                return time(adj, mm), False, None, False
            if 1 <= hh <= 12:
                return None, True, _fmt_ambig(hh, mm), True

        # 3. Fractional Hindi times: saade / sava / paune / dedh / dhai
        frac_match = re.search(r"\b(saade|sade|sava|sawa|paune)\s*(\d{1,2})(?:\s*baje)?\b", lower)
        if frac_match:
            kw = frac_match.group(1)
            hr = int(frac_match.group(2))
            if 1 <= hr <= 12:
                if kw in ("saade", "sade"):
                    mn = 30
                elif kw in ("sava", "sawa"):
                    mn = 15
                else:
                    hr = 12 if hr == 1 else hr - 1
                    mn = 45
                if has_period_ctx:
                    adj = _adjust_hour_for_period(hr, has_morning, has_afternoon, has_evening or has_night, has_night)
                    return time(adj, mn), False, None, False
                return None, True, _fmt_ambig(hr, mn), True

        if re.search(r"\bdedh\s*baje\b", lower):
            if has_period_ctx:
                adj = _adjust_hour_for_period(1, has_morning, has_afternoon, has_evening or has_night, has_night)
                return time(adj, 30), False, None, False
            return None, True, _fmt_ambig(1, 30), True

        if re.search(r"\bdhai\s*baje\b", lower):
            if has_period_ctx:
                adj = _adjust_hour_for_period(2, has_morning, has_afternoon, has_evening or has_night, has_night)
                return time(adj, 30), False, None, False
            return None, True, _fmt_ambig(2, 30), True

        # 4. Hinglish "N baje" OR period + hour ("subah 7", "shaam 6", "evening 7", "at 7")
        baje_match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*baje\b", lower)
        period_hour_match = re.search(
            r"\b(?:subah|savere|morning|dopahar|afternoon|shaam|sham|evening|raat|night|tonight)\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\b",
            lower,
        )
        at_hour_match = re.search(r"\b(?:at|@)\s*(\d{1,2})\b", lower)

        cand = baje_match or period_hour_match or at_hour_match
        if cand:
            hr_num = int(cand.group(1))
            mn_num = int(cand.group(2)) if cand.lastindex and cand.lastindex >= 2 and cand.group(2) else 0
            if 1 <= hr_num <= 12 and 0 <= mn_num <= 59:
                if has_period_ctx:
                    adj = _adjust_hour_for_period(hr_num, has_morning, has_afternoon, has_evening or has_night, has_night)
                    return time(adj, mn_num), False, None, False
                return None, True, _fmt_ambig(hr_num, mn_num), True
            if 13 <= hr_num <= 23 and 0 <= mn_num <= 59:
                return time(hr_num, mn_num), False, None, False

        return None, False, None, False

    @staticmethod
    def _deterministic_parse(
        text: str,
        tz_name: str,
        ref_local: datetime,
        source: ReminderSource,
        morning_default_hhmm: Optional[str] = None,
        stt_lang: Optional[str] = None,
    ) -> Tuple[ReminderParseProposal, bool]:
        """Returns (proposal, is_bare_hour_ambiguity)."""
        raw = text.strip()
        norm = _normalize_script_and_hinglish(raw)
        lower = norm.lower()
        tz = _safe_tz(tz_name)
        detected_lang = _detect_input_language(raw, stt_lang=stt_lang)

        # Extract contact ("Call Rahul", "Rahul ko call", "Mummy ko phone")
        contact_ref: Optional[str] = None
        c_en = re.search(r"\b(?:call|phone|text|email|message|ping)\s+([A-Za-z][a-zA-Z]{1,30}(?:\s+[A-Z][a-zA-Z]{1,30})?)\b", norm)
        c_hi = re.search(
            r"\b([A-Za-z][a-zA-Z]{1,30})\s+(?:ko|se)\s+(?:call|phone|text|email|message|msg|baat|milna|dawai|medicine|paise|paisa)\b",
            norm,
            flags=re.IGNORECASE,
        )
        if c_hi:
            cand_c = c_hi.group(1).strip()
            if cand_c.lower() not in {"today", "tomorrow", "kal", "aaj", "parso", "subah", "shaam", "raat", "dopahar", "baje"}:
                contact_ref = cand_c[0].upper() + cand_c[1:]
        elif c_en:
            cand_c = c_en.group(1).strip()
            if cand_c.lower() not in {"me", "back", "on", "at", "in", "karna", "karni"}:
                contact_ref = cand_c[0].upper() + cand_c[1:]

        # Extract location ("when I reach market", "at the pharmacy", "market jake", "jab office pahunchu")
        location_ref: Optional[str] = None
        l_en = re.search(r"\b(?:when\s+i\s+(?:reach|get\s+to|arrive\s+at)|at\s+the)\s+(?:the\s+)?([a-zA-Z0-9\s]{2,40}?)(?:$|,|\.)", lower)
        l_hi = re.search(
            r"\b(?:jab\s+(?:main\s+)?([a-zA-Z0-9\s]{2,30}?)\s+(?:pahunchu|pahuchun|jaun|jau)|([a-zA-Z]{2,25})\s+ja\s*ke)\b",
            lower,
        )
        if l_en:
            cand_loc = l_en.group(1).strip()
            if not re.match(r"^\d", cand_loc):
                location_ref = cand_loc
        elif l_hi:
            cand_loc = (l_hi.group(1) or l_hi.group(2) or "").strip()
            if cand_loc and not re.match(r"^\d", cand_loc):
                location_ref = cand_loc

        remind_at_utc: Optional[datetime] = None
        needs_clarification = False
        clarification_question: Optional[str] = None
        recurrence: Optional[RecurrenceRuleSchema] = None
        is_bare_hour_ambiguity = False
        explicit_date_token: Optional[str] = None

        # Relative countdowns: English & Hinglish ("in 20 mins", "20 minute baad", "aadhe ghante mein")
        in_rel_en = re.search(r"\bin\s+(half\s+an|an|a|\d+(?:\.\d+)?)\s*(minutes?|mins?|min|hours?|hrs?|hr)\b", lower)
        in_rel_hi = re.search(
            r"\b(aadhe|aadha|dedh|dhai|\d+(?:\.\d+)?)\s*(minute|minutes|min|mins|minat|ghante|ghanta|ghanto|hour|hours|hr|hrs)\s*(?:ke\s+)?(?:baad|mein|me)\b",
            lower,
        )

        if in_rel_en or in_rel_hi:
            m = in_rel_en or in_rel_hi
            raw_qty = m.group(1).strip().lower()
            unit = m.group(2).lower()
            qty_map = {"half an": 0.5, "an": 1.0, "a": 1.0, "aadhe": 0.5, "aadha": 0.5, "dedh": 1.5, "dhai": 2.5}
            qty = qty_map[raw_qty] if raw_qty in qty_map else float(raw_qty)
            mins = round(qty * 60) if unit.startswith(("h", "g")) else round(qty)
            remind_at_utc = (ref_local + timedelta(minutes=max(1, mins))).astimezone(timezone.utc)
        else:
            chosen_time, time_clarif, time_clarif_q, is_bare_hour_ambiguity = (
                ReminderParserService._parse_hinglish_or_english_time(lower)
            )
            needs_clarification = time_clarif
            clarification_question = time_clarif_q

            # Resolve calendar date: explicit month+day FIRST, then relative words, then recurring/tarikh/weekdays
            chosen_date, explicit_date_token = ReminderParserService._parse_explicit_calendar_date(lower, ref_local)

            has_morning_word = bool(re.search(r"\b(morning|subah|savere)\b", lower))
            has_afternoon_word = bool(re.search(r"\b(afternoon|dopahar)\b", lower))
            has_evening_word = bool(re.search(r"\b(evening|shaam|sham)\b", lower))
            has_night_word = bool(re.search(r"\b(night|tonight|raat)\b", lower))

            if chosen_date is None:
                has_parso = bool(re.search(r"\b(parso|day\s+after\s+tomorrow)\b", lower))
                has_narso = bool(re.search(r"\bnarso\b", lower))
                has_tomorrow = bool(re.search(r"\b(tomorrow|kal)\b", lower))
                has_today = bool(re.search(r"\b(today|tonight|aaj)\b", lower))

                if has_parso:
                    chosen_date = ref_local.date() + timedelta(days=2)
                elif has_narso:
                    chosen_date = ref_local.date() + timedelta(days=3)
                elif has_tomorrow:
                    chosen_date = ref_local.date() + timedelta(days=1)
                elif has_today:
                    chosen_date = ref_local.date()

            if chosen_date is None:
                m_dom_en = re.search(
                    r"\b(?:on\s+(?:the\s+)?)?(\d{1,2})(?:st|nd|rd|th)\s+(?:day\s+)?of\s+(?:every|each)\s+month\b",
                    lower,
                )
                m_dom_hi = re.search(
                    r"\bhar\s+mahine\s+(?:ki\s+|ko\s+)?(\d{1,2})(?:st|nd|rd|th)?\s*(?:tarikh|tareekh)?\b",
                    lower,
                )
                m_dom = m_dom_en or m_dom_hi
                if m_dom:
                    dom = max(1, min(31, int(m_dom.group(1))))
                    cur_d = ref_local.date()
                    cand_d = date(cur_d.year, cur_d.month, min(dom, calendar.monthrange(cur_d.year, cur_d.month)[1]))
                    if cand_d < cur_d or (
                        cand_d == cur_d
                        and chosen_time
                        and datetime.combine(cand_d, chosen_time, tzinfo=tz) <= ref_local
                    ):
                        ny, nm = (cur_d.year + (cur_d.month // 12), (cur_d.month % 12) + 1)
                        cand_d = date(ny, nm, min(dom, calendar.monthrange(ny, nm)[1]))
                    chosen_date = cand_d
                    recurrence = RecurrenceRuleSchema(
                        frequency="monthly",
                        interval=1,
                        day_of_month=dom,
                        monthly_overflow_policy="last_day",
                    )

            if chosen_date is None:
                single_tarikh = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s*(?:tarikh|tareekh)\b", lower)
                if single_tarikh:
                    dom = max(1, min(31, int(single_tarikh.group(1))))
                    cur_d = ref_local.date()
                    cand_d = date(cur_d.year, cur_d.month, min(dom, calendar.monthrange(cur_d.year, cur_d.month)[1]))
                    if cand_d < cur_d or (
                        cand_d == cur_d
                        and chosen_time
                        and datetime.combine(cand_d, chosen_time, tzinfo=tz) <= ref_local
                    ):
                        ny, nm = (cur_d.year + (cur_d.month // 12), (cur_d.month % 12) + 1)
                        cand_d = date(ny, nm, min(dom, calendar.monthrange(ny, nm)[1]))
                    chosen_date = cand_d

            if chosen_date is None:
                weekdays = {
                    "sunday": 0, "sun": 0, "ravivar": 0, "itwar": 0,
                    "monday": 1, "mon": 1, "somwar": 1, "somvar": 1,
                    "tuesday": 2, "tue": 2, "tues": 2, "mangalwar": 2, "mangalvar": 2,
                    "wednesday": 3, "wed": 3, "budhwar": 3, "budhvar": 3,
                    "thursday": 4, "thu": 4, "thurs": 4, "guruwar": 4, "veerwar": 4,
                    "friday": 5, "fri": 5, "shukrawar": 5, "shukravar": 5,
                    "saturday": 6, "sat": 6, "shaniwar": 6, "shanivar": 6,
                }
                found_wd = [
                    (name, idx)
                    for name, idx in weekdays.items()
                    if re.search(rf"\b{name}\b", lower)
                ]
                if found_wd:
                    wd_idx = found_wd[0][1]
                    ref_app_wd = (ref_local.date().weekday() + 1) % 7
                    diff = (wd_idx - ref_app_wd) % 7
                    if diff == 0 and chosen_time is not None:
                        if datetime.combine(ref_local.date(), chosen_time, tzinfo=tz) <= ref_local:
                            diff = 7
                    elif diff == 0 and re.search(r"\b(next|agle|agli)\b", lower):
                        diff = 7
                    chosen_date = ref_local.date() + timedelta(days=diff)
                    if re.search(r"\b(every|har)\b", lower):
                        recurrence = RecurrenceRuleSchema(
                            frequency="weekly",
                            interval=1,
                            days_of_week=sorted({w for _, w in found_wd}),
                        )

            if chosen_time is None and not needs_clarification:
                if has_morning_word:
                    if morning_default_hhmm:
                        mh, mm = map(int, morning_default_hhmm.split(":"))
                        chosen_time = time(mh, mm)
                    else:
                        needs_clarification = True
                        clarification_question = "What time in the morning should I set the reminder?"
                elif has_afternoon_word:
                    needs_clarification = True
                    clarification_question = "What time in the afternoon should I set the reminder?"
                elif has_evening_word:
                    needs_clarification = True
                    clarification_question = "What time in the evening should I set the reminder?"
                elif has_night_word:
                    needs_clarification = True
                    clarification_question = "What time tonight should I set the reminder?"

            if chosen_time is not None:
                if chosen_date is None:
                    today_cand = datetime.combine(ref_local.date(), chosen_time, tzinfo=tz)
                    chosen_date = ref_local.date() if today_cand > ref_local else (ref_local.date() + timedelta(days=1))
                remind_at_utc = datetime.combine(chosen_date, chosen_time, tzinfo=tz).astimezone(timezone.utc)

            if recurrence is None and re.search(r"\b(every\s*day|daily|har\s*roz|rozana|har\s*din)\b", lower):
                if remind_at_utc is not None:
                    local_dt = remind_at_utc.astimezone(tz)
                    recurrence = RecurrenceRuleSchema(
                        frequency="daily",
                        interval=1,
                        local_time_hhmm=f"{local_dt.hour:02d}:{local_dt.minute:02d}",
                    )
            elif recurrence is None and re.search(r"\b(every\s+week|weekly|har\s+hafte)\b", lower) and remind_at_utc is not None:
                local_dt = remind_at_utc.astimezone(tz)
                recurrence = RecurrenceRuleSchema(
                    frequency="weekly",
                    interval=1,
                    days_of_week=[(local_dt.date().weekday() + 1) % 7],
                    local_time_hhmm=f"{local_dt.hour:02d}:{local_dt.minute:02d}",
                )
            elif recurrence is not None and remind_at_utc is not None:
                local_dt = remind_at_utc.astimezone(tz)
                recurrence.local_time_hhmm = f"{local_dt.hour:02d}:{local_dt.minute:02d}"

        # Strip date/time/recurrence tokens cleanly to extract WHAT to remind about
        cleaned_title = norm
        if explicit_date_token:
            cleaned_title = re.sub(re.escape(explicit_date_token), " ", cleaned_title, flags=re.IGNORECASE)
        if in_rel_en:
            cleaned_title = re.sub(in_rel_en.re.pattern, " ", cleaned_title, flags=re.IGNORECASE)
        if in_rel_hi:
            cleaned_title = re.sub(in_rel_hi.re.pattern, " ", cleaned_title, flags=re.IGNORECASE)
        cleaned_title = re.sub(
            r"\b(?:tomorrow|today|tonight|parso|narso|kal|aaj)\b|"
            r"\b(?:on\s+(?:the\s+)?)?\d{1,2}(?:st|nd|rd|th)\s+(?:day\s+)?of\s+(?:every|each)\s+month\b|"
            r"\bhar\s+mahine\s+(?:ki\s+|ko\s+)?\d{1,2}(?:st|nd|rd|th)?\s*(?:tarikh|tareekh)?\b|"
            r"\b\d{1,2}(?:st|nd|rd|th)?\s*(?:tarikh|tareekh)(?:\s+ko)?\b|"
            r"\b(?:every|har)\s+(?:day|week|roz|din|hafte|sunday|monday|tuesday|wednesday|thursday|friday|saturday|"
            r"somwar|somvar|mangalwar|mangalvar|budhwar|budhvar|guruwar|veerwar|shukrawar|shukravar|shaniwar|shanivar|ravivar|itwar)\b|"
            r"\b(?:daily|weekly|rozana)\b",
            " ",
            cleaned_title,
            flags=re.IGNORECASE,
        )
        cleaned_title = re.sub(
            r"\b(?:saade|sade|sava|sawa|paune)\s*\d{1,2}(?:\s*baje)?\b|"
            r"\b(?:dedh|dhai)\s*baje\b|"
            r"\b(?:at|@|by)?\s*\d{1,2}(?::\d{2})?\s*(?:am|pm|baje)?\b|"
            r"\b(?:in\s+the\s+)?(?:morning|afternoon|evening|night)\b|"
            r"\b(?:subah|savere|dopahar|shaam|sham|raat)(?:\s+(?:ko|mein|me))?\b",
            " ",
            cleaned_title,
            flags=re.IGNORECASE,
        )
        title = ReminderParserService._clean_title(
            cleaned_title or norm,
            hinglish_mode=(detected_lang != "en"),
        )

        english_translation: Optional[str] = None
        if detected_lang != "en":
            if remind_at_utc is not None:
                ldt = remind_at_utc.astimezone(tz)
                english_translation = f"Remind me to {title[0].lower() + title[1:] if len(title) > 1 else title.lower()} on {ldt.strftime('%Y-%m-%d at %I:%M %p').lstrip('0')}"
            else:
                english_translation = title

        proposal = ReminderParseProposal(
            title=title,
            notes=None,
            category=ReminderParserService._infer_category(lower),
            remind_at=remind_at_utc,
            timezone=tz_name,
            recurrence=recurrence,
            contact_reference=contact_ref,
            location_reference=location_ref,
            needs_clarification=needs_clarification,
            clarification_question=clarification_question,
            source=source,
            english_transcript=english_translation,
            detected_language=detected_lang,
            model_used="deterministic-reminder-parser",
        )
        return proposal, is_bare_hour_ambiguity

    async def parse_reminder(
        self,
        text: str,
        timezone_name: str = "Asia/Kolkata",
        reference_datetime: Optional[datetime] = None,
        source: ReminderSource = "text",
        user_id: Optional[str] = None,
        morning_default_hhmm: Optional[str] = None,
        stt_detected_language: Optional[str] = None,
    ) -> ReminderParseProposal:
        tz = _safe_tz(timezone_name)
        ref_utc = reference_datetime or datetime.now(timezone.utc)
        if ref_utc.tzinfo is None:
            ref_utc = ref_utc.replace(tzinfo=timezone.utc)
        else:
            ref_utc = ref_utc.astimezone(timezone.utc)
        ref_local = ref_utc.astimezone(tz)

        fallback, is_bare_hour_ambig = self._deterministic_parse(
            text=text,
            tz_name=timezone_name,
            ref_local=ref_local,
            source=source,
            morning_default_hhmm=morning_default_hhmm,
            stt_lang=stt_detected_language,
        )

        norm_bilingual = _normalize_script_and_hinglish(text)
        has_any_time_or_rel_cue = bool(
            _TIME_OR_COUNTDOWN_CUE_RE.search(norm_bilingual)
            or re.search(r"\b(?:at|@)\s*\d{1,2}\b", norm_bilingual, flags=re.IGNORECASE)
        )

        system_prompt = (
            "You extract structured Quick Reminders from spoken or typed user input in English, Hinglish (Hindi+English mix in Roman script), or Hindi (Devanagari).\n"
            "Output ONLY valid JSON answering cleanly: (1) What to remind about, (2) When (date & recurrence), and (3) At what time.\n\n"
            "RULES:\n"
            "1. WHAT TO REMIND ABOUT (`title`, `english_translation`, `notes`, `category`, `contact_reference`, `location_reference`):\n"
            "   - `title` MUST ALWAYS be concise, natural English capturing ONLY the core action/subject (strip filler like 'I want to', 'remind me to', ', remind me at...', 'mujhe ... yaad dilana', dates, and times).\n"
            "     Examples:\n"
            "     - 'I want to submit my assignment on 7th of December, remind me at 3:00 p.m.' -> title: 'Submit my assignment', local_date: '2026-12-07', local_time_hhmm: '15:00'.\n"
            "     - 'Mujhe apna assignment 7 December ko submit karna hai, dopahar 3 baje yaad dilana' -> title: 'Submit my assignment', english_translation: 'Remind me to submit my assignment on December 7 at 3:00 PM', local_date: '2026-12-07', local_time_hhmm: '15:00', detected_language: 'hinglish'.\n"
            "     - 'Kal subah 8 baje mummy ko dawai dene ka yaad dilana' -> title: 'Give medicine to Mom', english_translation: 'Remind me to give medicine to Mom tomorrow at 8:00 AM', contact_reference: 'Mom', category: 'health'.\n"
            "   - For Hinglish or Hindi inputs, ALWAYS set `english_translation` to a clean full-sentence English translation of what the user said. For pure English inputs, set `english_translation: null`.\n"
            "   - Extract `contact_reference` if calling/texting/meeting/giving something to someone. Extract `location_reference` if a place is mentioned.\n"
            "   - `category`: one of personal, errand, finance, study, health, work, or null.\n"
            "2. WHEN TO REMIND (`local_date`, `recurrence_*`):\n"
            "   - Compute `local_date` (YYYY-MM-DD) strictly from `reference_local_datetime` & `reference_weekday`:\n"
            "     * Explicit calendar dates ('7th of December', 'Dec 7', '7 December') -> YYYY-MM-DD (same year if today/upcoming, next year only if that date already passed before reference date).\n"
            "     * aaj/today = today, kal/tomorrow = +1 day, parso = +2 days, somwar/monday .. ravivar/sunday = next matching weekday.\n"
            "   - `recurrence_frequency`: 'none', 'daily', 'weekly', or 'monthly'. Use `recurrence_interval: 1` and `recurrence_days_of_week: []` when none (never return null for integer/list defaults, or leave optional).\n"
            "   - If no date or time is mentioned (e.g. 'Buy milk'), keep `local_date: null`, `local_time_hhmm: null`, `needs_clarification: false`.\n"
            "3. AT WHAT TIME (`local_time_hhmm`, `relative_offset_minutes`):\n"
            "   - NEVER invent a time! If no clock time or countdown is given, `local_time_hhmm` MUST be null.\n"
            "   - For countdowns ('in 20 minutes', '20 minute baad', 'aadhe ghante mein' = 30, 'ek ghante baad' = 60), set `relative_offset_minutes` and `local_time_hhmm: null`.\n"
            "   - Hinglish periods: subah/savere = AM, dopahar = afternoon PM (12=12:00, 1..5=13:00..17:00), shaam = evening PM, raat = night PM.\n"
            "   - saade N = N:30, sava N = N:15, paune N = (N-1):45, dedh = 1:30, dhai = 2:30.\n"
            "   - Bare ambiguous hour without AM/PM or period ('at 7', 'kal 7 baje'): `local_time_hhmm: null`, `needs_clarification: true`, ask `'Did you mean 7:00 AM or 7:00 PM?'`.\n"
            "   - Vague time-of-day without clock hour ('kal shaam', 'tomorrow morning'):\n"
            + (
                f"     If 'morning'/'subah' without hour -> use `local_time_hhmm: \"{morning_default_hhmm}\"`. Otherwise"
                if morning_default_hhmm
                else "     Set"
            )
            + " `local_time_hhmm: null`, `needs_clarification: true`, and ask a short clarification question.\n"
            "4. HINGLISH VOICE STT PHONETIC REPAIR:\n"
            "   - Voice transcripts may contain minor Whisper phonetic spellings or Hindi/Urdu script remnants (e.g. '7 budget'/'bajay' = '7 baje', 'sadhe' = 'saade' (:30), 'parson' = 'parso', 'subha' = 'subah', 'shyam ko' = 'shaam ko', 'tarik' = 'tarikh'). Always reconstruct the user's true Hinglish meaning first, translate to natural English (`english_translation`), and extract clean `title`.\n"
            "5. `detected_language`: 'en', 'hinglish', or 'hi'.\n"
            "JSON keys: title, english_translation, notes, category, local_date, local_time_hhmm, relative_offset_minutes, recurrence_frequency, recurrence_interval, recurrence_days_of_week, recurrence_day_of_month, contact_reference, location_reference, detected_language, needs_clarification, clarification_question."
        )

        payload_dict: dict = {
            "text": text.strip(),
            "timezone": timezone_name,
            "reference_local_datetime": ref_local.strftime("%Y-%m-%dT%H:%M:%S"),
            "reference_weekday": ref_local.strftime("%A"),
            "morning_default_hhmm": morning_default_hhmm,
        }
        if norm_bilingual.lower() != text.strip().lower():
            payload_dict["normalized_hinglish_hint"] = norm_bilingual

        use_medium_reasoning = source == "voice" or fallback.detected_language != "en"

        has_fuzzy_period_ctx = bool(
            re.search(
                r"\b(?:a\.?m\.?|p\.?m\.?|morning|afternoon|evening|night|tonight|noon|midnight|"
                r"su+b+[ae]*h*|s[au]+v[ei]+r[ei]+|d[ou]+p[ae]*h[ae]*r|sh[ya]+m+|r[a]+t+)\b",
                norm_bilingual,
                flags=re.IGNORECASE,
            )
        )

        try:
            routed = await self._router.execute_chat(
                operation=AIOperation.SIMPLE_TASK_EXTRACTION,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(payload_dict, ensure_ascii=False)},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_completion_tokens=1500,
                reasoning_effort_override="medium" if use_medium_reasoning else None,
                user_id=user_id,
            )
            raw_json = _extract_balanced_json(routed.content)
            llm_out = _ReminderLLMOutput.model_validate(json.loads(raw_json))

            remind_at_utc: Optional[datetime] = None
            needs_clarif = llm_out.needs_clarification
            clarif_q = llm_out.clarification_question

            if not has_any_time_or_rel_cue:
                remind_at_utc = None
                needs_clarif = False
                clarif_q = None
            elif is_bare_hour_ambig and fallback.remind_at is None and not has_fuzzy_period_ctx:
                remind_at_utc = None
                needs_clarif = True
                clarif_q = fallback.clarification_question or clarif_q
            elif llm_out.relative_offset_minutes is not None:
                remind_at_utc = (
                    ref_local + timedelta(minutes=int(llm_out.relative_offset_minutes))
                ).astimezone(timezone.utc)
                needs_clarif = False
                clarif_q = None
            elif fallback.needs_clarification and not llm_out.local_time_hhmm:
                remind_at_utc = None
                needs_clarif = True
                clarif_q = clarif_q or fallback.clarification_question
            elif llm_out.local_time_hhmm and re.match(r"^([01]\d|2[0-3]):[0-5]\d$", llm_out.local_time_hhmm):
                hh, mm = map(int, llm_out.local_time_hhmm.split(":"))
                parsed_d: Optional[date] = None
                if llm_out.local_date:
                    try:
                        parsed_d = date.fromisoformat(llm_out.local_date)
                    except ValueError:
                        parsed_d = None
                if parsed_d is None and fallback.remind_at is not None:
                    parsed_d = fallback.remind_at.astimezone(tz).date()
                if parsed_d is None:
                    cand_today = datetime.combine(ref_local.date(), time(hh, mm), tzinfo=tz)
                    parsed_d = ref_local.date() if cand_today > ref_local else (ref_local.date() + timedelta(days=1))
                remind_at_utc = datetime.combine(parsed_d, time(hh, mm), tzinfo=tz).astimezone(timezone.utc)
                needs_clarif = False
                clarif_q = None
            elif fallback.remind_at is not None and not needs_clarif:
                remind_at_utc = fallback.remind_at

            rec: Optional[RecurrenceRuleSchema] = None
            freq = (llm_out.recurrence_frequency or "none").lower()
            if freq in ("daily", "weekly", "monthly") and remind_at_utc is not None:
                local_dt = remind_at_utc.astimezone(tz)
                rec = RecurrenceRuleSchema(
                    frequency=freq,  # type: ignore[arg-type]
                    interval=llm_out.recurrence_interval,
                    days_of_week=llm_out.recurrence_days_of_week,
                    day_of_month=llm_out.recurrence_day_of_month or (local_dt.day if freq == "monthly" else None),
                    monthly_overflow_policy="last_day",
                    local_time_hhmm=f"{local_dt.hour:02d}:{local_dt.minute:02d}",
                )
            elif fallback.recurrence and remind_at_utc is not None:
                rec = fallback.recurrence

            valid_cats = {"personal", "errand", "finance", "study", "health", "work"}
            llm_cat = (llm_out.category or "").strip().lower() or None
            final_cat = llm_cat if llm_cat in valid_cats else fallback.category

            det_lang = (llm_out.detected_language or fallback.detected_language or "en").lower()
            eng_trans = (
                (llm_out.english_translation or "").strip() or fallback.english_transcript
                if det_lang != "en"
                else None
            )

            return ReminderParseProposal(
                title=llm_out.title.strip()[:255],
                notes=llm_out.notes.strip() if llm_out.notes and llm_out.notes.strip() else None,
                category=final_cat,
                remind_at=remind_at_utc,
                timezone=timezone_name,
                recurrence=rec,
                contact_reference=llm_out.contact_reference or fallback.contact_reference,
                location_reference=llm_out.location_reference or fallback.location_reference,
                needs_clarification=needs_clarif,
                clarification_question=clarif_q,
                source=source,
                english_transcript=eng_trans,
                detected_language=det_lang,
                model_used=routed.executed_model,
            )
        except Exception as exc:
            logger.info("Using deterministic reminder parser fallback: %s", exc)
            return fallback


reminder_parser_service = ReminderParserService()
