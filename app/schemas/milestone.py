from datetime import date, datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class MilestoneHorizon(str, Enum):
    WEEK = "week"
    MONTH = "month"
    THREE_MONTHS = "three_months"
    SIX_MONTHS = "six_months"
    YEAR = "year"


class MilestoneCategory(str, Enum):
    WORK = "work"
    STUDY = "study"
    HEALTH = "health"
    PERSONAL = "personal"
    FINANCE = "finance"
    CREATIVE = "creative"


class MilestoneCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=2000)
    horizon: MilestoneHorizon
    category: MilestoneCategory = MilestoneCategory.PERSONAL
    target_date: Optional[date] = None


class MilestoneUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=2000)
    horizon: Optional[MilestoneHorizon] = None
    category: Optional[MilestoneCategory] = None
    target_date: Optional[date] = None
    is_completed: Optional[bool] = None


class MilestoneResponse(BaseModel):
    id: str
    user_id: str
    title: str
    description: Optional[str]
    horizon: str
    category: str
    target_date: Optional[date]
    is_completed: bool
    completed_at: Optional[datetime]
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}
