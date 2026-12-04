from datetime import datetime, date
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

# --- What-If Simulation Schemas ---

class SimulatedBlockChange(BaseModel):
    item_id: str
    title: str
    original_start: Optional[datetime] = None
    original_end: Optional[datetime] = None
    simulated_start: Optional[datetime] = None
    simulated_end: Optional[datetime] = None
    status: str = Field(..., description="UNCHANGED, SHIFTED, DISPLACED_TO_BACKLOG, ADDED_SCENARIO")
    delta_minutes: int = 0

class WhatIfSimulationRequest(BaseModel):
    scenario_text: str = Field(..., description="Natural language description of hypothetical scenario")
    target_date: Optional[date] = None
    blocked_window_start: Optional[datetime] = None
    blocked_window_end: Optional[datetime] = None
    simulated_task_id: Optional[str] = None
    simulated_task_duration: Optional[int] = None

class WhatIfSimulationResponse(BaseModel):
    simulation_id: str
    scenario_description: str
    feasibility: str = Field(..., description="FEASIBLE, AT_RISK, INFEASIBLE")
    displaced_task_count: int
    displaced_tasks: List[str]
    deadline_violations_count: int
    disruption_score: int
    simulated_changes: List[SimulatedBlockChange]
    impact_summary: str
    can_apply: bool

class WhatIfApplyRequest(BaseModel):
    simulation_id: str
    idempotency_key: Optional[str] = None

class WhatIfApplyResponse(BaseModel):
    simulation_id: str
    active_schedule_version: int
    status: str
    message: str

# --- Burnout Guard Schemas ---

class DailyBurnoutMetric(BaseModel):
    target_date: date
    total_focus_minutes: int
    deep_work_minutes: int
    break_minutes: int
    max_daily_focus_allowed: int
    risk_level: str = Field("LOW", description="LOW, MODERATE, HIGH, CRITICAL")
    is_overloaded: bool
    warning: Optional[str] = None

class BurnoutCheckResponse(BaseModel):
    overall_risk_level: str
    days_evaluated: List[DailyBurnoutMetric]
    overloaded_days_count: int
    recommendations: List[str]
    rebalance_available: bool

class BurnoutRebalanceRequest(BaseModel):
    target_date: Optional[date] = None
    strategy: str = Field("DEFER_LOW_PRIORITY", description="DEFER_LOW_PRIORITY, INSERT_BUFFER_BREAK, CAP_AT_6_HOURS")

class BurnoutRebalanceResponse(BaseModel):
    strategy_applied: str
    tasks_deferred_count: int
    breaks_inserted_count: int
    freed_focus_minutes: int
    new_risk_level: str
    message: str
