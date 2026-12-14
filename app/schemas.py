"""Pydantic schemas shared across the pipeline and API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class VehicleDetection(BaseModel):
    vehicle_type: str = Field(..., description="car | motorcycle | bus | truck | bicycle")
    sub_type: Optional[str] = Field(None, description="Body-style estimate, e.g. sedan/suv/hatchback/pickup")
    confidence: float
    bbox: BBox
    alt_types: list[str] = Field(default_factory=list, description="Other classes predicted for the same object (e.g. car vs truck for pickups)")


class DamageDetection(BaseModel):
    damage_type: str
    severity: Literal["minor", "moderate", "severe"]
    confidence: float
    bbox: BBox
    location: str = Field(..., description="Approximate panel/zone on the vehicle, e.g. front-left")
    area_ratio: float = Field(..., description="Damage area / vehicle area")


class VisionResult(BaseModel):
    image_width: int
    image_height: int
    vehicles: list[VehicleDetection] = []
    primary_vehicle: Optional[VehicleDetection] = None
    damages: list[DamageDetection] = []
    vehicle_model: str
    damage_model: str
    latency_ms: float


class IntentResult(BaseModel):
    primary_intent: str
    secondary_intents: list[str] = []
    confidence: float
    urgency: Literal["low", "medium", "high", "critical"]
    entities: dict[str, Any] = {}
    reported_issues: list[str] = []
    sentiment: Literal["positive", "neutral", "negative"] = "neutral"
    summary: str = ""
    engine: str = Field(..., description="llm:<model> or rule-based fallback")
    latency_ms: float = 0.0


class VehicleMetadata(BaseModel):
    vin: Optional[str] = None
    vin_valid: Optional[bool] = None
    make: Optional[str] = None
    model: Optional[str] = None
    year: Optional[int] = None
    body_class: Optional[str] = None
    vehicle_type: Optional[str] = None
    fuel_type: Optional[str] = None
    registration_number: Optional[str] = None
    odometer_km: Optional[int] = None
    last_service_date: Optional[str] = None
    owner_name: Optional[str] = None
    source: list[str] = []
    warnings: list[str] = []


class Consistency(BaseModel):
    check: str
    status: Literal["pass", "warn", "fail", "skipped"]
    detail: str


class ServiceItem(BaseModel):
    code: str
    description: str
    reason: str
    est_cost_inr_min: int
    est_cost_inr_max: int
    priority: Literal["low", "medium", "high", "critical"]


class ServiceRecord(BaseModel):
    record_id: str
    created_at: datetime
    status: Literal["draft", "needs_review", "ready"]
    vehicle: dict[str, Any]
    customer_request: dict[str, Any]
    damage_assessment: dict[str, Any]
    consistency_checks: list[Consistency]
    recommended_services: list[ServiceItem]
    estimated_total_inr: dict[str, int]
    overall_priority: Literal["low", "medium", "high", "critical"]
    requires_human_review: bool
    technician_notes: str
    pipeline: dict[str, Any]
