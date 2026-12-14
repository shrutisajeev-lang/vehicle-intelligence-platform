"""Run: pytest -q"""
import base64
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.metadata.vehicle_meta import decode_vin_offline, resolve_metadata, vin_check_digit_ok
from app.nlp import intent as intent_mod

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_vehicle_detection_bus(client):
    with open(SAMPLES / "bus.jpg", "rb") as f:
        r = client.post("/api/v1/vision/vehicle", files={"image": ("bus.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["primary_vehicle"]["vehicle_type"] == "bus"


def test_clean_bus_has_no_damage(client):
    with open(SAMPLES / "bus.jpg", "rb") as f:
        r = client.post("/api/v1/vision/damage", files={"image": ("bus.jpg", f, "image/jpeg")})
    assert r.json()["damages"] == []


def test_full_pipeline_with_registry_resolution(client):
    with open(SAMPLES / "truck_synthetic_damage.jpg", "rb") as f:
        r = client.post("/api/v1/analyze", files={"image": ("t.jpg", f, "image/jpeg")}, data={
            "message": "Someone reversed into my pickup, scratches and rust on the side. Insurance claim please.",
            "registration_number": "HR26GG1100"})
    assert r.status_code == 200
    rec = r.json()["record"]
    assert rec["vehicle"]["make"] == "Tata Motors"
    assert rec["vehicle"]["detected_type"] == "truck"  # car/truck ambiguity resolved by registry
    assert rec["customer_request"]["primary_intent"] == "insurance_claim"
    assert rec["requires_human_review"] is True
    checks = {c["check"]: c["status"] for c in rec["consistency_checks"]}
    assert checks["vehicle_type_vs_registry"] == "pass"
    assert r.json()["annotated_image"].startswith("data:image/jpeg;base64,")
    # persisted and retrievable
    assert client.get(f"/api/v1/records/{rec['record_id']}").status_code == 200


def test_mismatch_flagged(client):
    with open(SAMPLES / "bus.jpg", "rb") as f:
        r = client.post("/api/v1/analyze", files={"image": ("b.jpg", f, "image/jpeg")},
                        data={"message": "service my scooter", "registration_number": "KA03HY2211"})
    checks = {c["check"]: c["status"] for c in r.json()["record"]["consistency_checks"]}
    assert checks["vehicle_type_vs_registry"] == "fail"


def test_text_only(client):
    r = client.post("/api/v1/analyze", data={"message": "Stuck on the highway, car won't start, smoke from bonnet!"})
    rec = r.json()["record"]
    assert rec["customer_request"]["primary_intent"] == "roadside_assistance"
    assert rec["overall_priority"] == "critical"


def test_bad_inputs(client):
    assert client.post("/api/v1/analyze", data={}).status_code == 400
    r = client.post("/api/v1/analyze", files={"image": ("x.jpg", b"notanimage", "image/jpeg")}, data={"message": "hi"})
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_intent_rules():
    r = await intent_mod.extract_intent("Please book a service slot on Saturday, brakes squeal. Odometer 39,500 km")
    assert r.primary_intent == "service_booking"
    assert r.entities["odometer_km"] == 39500
    assert "preferred_date" in r.entities


@pytest.mark.asyncio
async def test_intent_llm_path(monkeypatch):
    async def fake_llm(text):
        return {"primary_intent": "repair_request", "secondary_intents": ["cost_estimate"], "confidence": 0.93,
                "urgency": "medium", "sentiment": "neutral", "reported_issues": ["cracked headlight"],
                "entities": {"components": ["headlight"]}, "summary": "Cracked headlight, wants quote."}
    monkeypatch.setattr(intent_mod.config, "LLM_API_KEY", "test")
    monkeypatch.setattr(intent_mod, "_llm", fake_llm)
    r = await intent_mod.extract_intent("headlight cracked, how much to fix? reg KA01AB1234")
    assert r.engine.startswith("llm:") and r.primary_intent == "repair_request"
    assert r.entities["registration_number"] == "KA01AB1234"  # regex entity merged in


@pytest.mark.asyncio
async def test_intent_llm_failure_falls_back(monkeypatch):
    async def boom(text):
        raise RuntimeError("quota")
    monkeypatch.setattr(intent_mod.config, "LLM_API_KEY", "test")
    monkeypatch.setattr(intent_mod, "_llm", boom)
    r = await intent_mod.extract_intent("need towing, car broke down")
    assert r.engine == "rule-based-fallback" and r.primary_intent == "roadside_assistance"


def test_vin():
    assert vin_check_digit_ok("1HGCV1F37LA012345")
    d = decode_vin_offline("MALBM51C5PM123456")
    assert d["make"] == "Hyundai India" and d["vin_valid"]
    assert decode_vin_offline("BADVIN")["vin_valid"] is False
    m = resolve_metadata(registration_number="MH12CD5678")
    assert m.model == "Creta" and m.vehicle_type == "car"


def test_websocket_stream(client):
    b64 = base64.b64encode((SAMPLES / "bus.jpg").read_bytes()).decode()
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_json({"type": "frame", "image": "data:image/jpeg;base64," + b64})
        m = ws.receive_json()
        assert m["type"] == "frame_result" and m["vision"]["primary_vehicle"]["vehicle_type"] == "bus"
        ws.send_json({"type": "context", "message": "bus needs inspection"})
        assert ws.receive_json()["type"] == "ack"
        ws.send_json({"type": "finalize"})
        rec = ws.receive_json()
        assert rec["type"] == "record" and rec["record"]["vehicle"]["detected_type"] == "bus"
