"""Structured vehicle service record generation + simple JSON-file persistence."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from app import config
from app.schemas import (Consistency, IntentResult, ServiceItem, ServiceRecord,
                         VehicleMetadata, VisionResult)


def template_notes(vision: VisionResult | None, intent: IntentResult, meta: VehicleMetadata,
                   checks: list[Consistency], items: list[ServiceItem]) -> str:
    veh = " ".join(str(x) for x in (meta.year, meta.make, meta.model) if x) or (
        vision.primary_vehicle.vehicle_type if vision and vision.primary_vehicle else "Vehicle")
    parts = [f"{veh}{' (' + meta.registration_number + ')' if meta.registration_number else ''}."]
    if vision and vision.damages:
        parts.append("Camera found: " + ", ".join(f"{d.damage_type} [{d.severity}] at {d.location}" for d in vision.damages) + ".")
    elif vision:
        parts.append("No visible damage detected in the supplied image.")
    parts.append(f"Request ({intent.urgency} urgency): {intent.summary}")
    problems = [c.detail for c in checks if c.status in ("warn", "fail")]
    if problems:
        parts.append("Attention: " + " ".join(problems))
    if items:
        parts.append("Next: " + "; ".join(i.code for i in items) + ".")
    return " ".join(parts)


def build_record(*, vision: VisionResult | None, intent: IntentResult, meta: VehicleMetadata,
                 checks, items, overall, review_reasons, notes: str, timings: dict, message: str) -> ServiceRecord:
    pv = vision.primary_vehicle if vision else None
    total_min = sum(i.est_cost_inr_min for i in items)
    total_max = sum(i.est_cost_inr_max for i in items)
    needs_review = bool(review_reasons)
    return ServiceRecord(
        record_id=f"SR-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:8].upper()}",
        created_at=datetime.now(timezone.utc),
        status="needs_review" if needs_review else "ready",
        vehicle={
            "detected_type": pv.vehicle_type if pv else None,
            "detected_body_style": pv.sub_type if pv else None,
            "detection_confidence": pv.confidence if pv else None,
            **meta.model_dump(exclude_none=True),
        },
        customer_request={"message": message, **intent.model_dump(exclude={"latency_ms"})},
        damage_assessment={
            "model": vision.damage_model if vision else None,
            "damage_count": len(vision.damages) if vision else 0,
            "damages": [d.model_dump() for d in vision.damages] if vision else [],
            "max_severity": max((d.severity for d in vision.damages),
                                key=["minor", "moderate", "severe"].index) if vision and vision.damages else None,
        },
        consistency_checks=checks,
        recommended_services=items,
        estimated_total_inr={"min": total_min, "max": total_max},
        overall_priority=overall,
        requires_human_review=needs_review,
        technician_notes=notes + (f" [Review: {', '.join(review_reasons)}]" if needs_review else ""),
        pipeline={"timings_ms": timings,
                  "models": {"vehicle": vision.vehicle_model if vision else None,
                             "damage": vision.damage_model if vision else None,
                             "intent": intent.engine}},
    )


def save_record(rec: ServiceRecord) -> None:
    config.RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RECORDS_DIR / f"{rec.record_id}.json").write_text(rec.model_dump_json(indent=2))


def load_record(record_id: str) -> dict | None:
    if not record_id.replace("-", "").isalnum():
        return None
    p = config.RECORDS_DIR / f"{record_id}.json"
    return json.loads(p.read_text()) if p.exists() else None


def list_records(limit: int = 50) -> list[dict]:
    if not config.RECORDS_DIR.exists():
        return []
    files = sorted(config.RECORDS_DIR.glob("SR-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    out = []
    for p in files:
        d = json.loads(p.read_text())
        out.append({k: d.get(k) for k in ("record_id", "created_at", "status", "overall_priority", "estimated_total_inr")}
                   | {"vehicle": d["vehicle"].get("detected_type") or d["vehicle"].get("vehicle_type")})
    return out
