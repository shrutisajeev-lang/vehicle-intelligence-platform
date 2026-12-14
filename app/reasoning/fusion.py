"""Multi-modal reasoning: fuse vision + customer intent + vehicle metadata.

Produces consistency checks (does the image agree with the registry? does the camera see
what the customer describes?), service line items with cost ranges, overall priority and a
human-review decision.
"""
from __future__ import annotations

from app.schemas import Consistency, IntentResult, ServiceItem, VehicleMetadata, VisionResult

PRIORITY_ORDER = ["low", "medium", "high", "critical"]

# customer words -> damage classes the camera could confirm
SYMPTOM_TO_DAMAGE = {
    "dent": {"dent"}, "scratch": {"scratch"}, "crack": {"crack", "glass_shatter"},
    "shatter": {"glass_shatter"}, "rust": {"rust"}, "flat": {"tire_flat"}, "puncture": {"tire_flat"},
}
COMPONENT_TO_DAMAGE = {
    "headlight": {"lamp_broken"}, "taillight": {"lamp_broken"}, "tail light": {"lamp_broken"},
    "windshield": {"glass_shatter", "crack"}, "windscreen": {"glass_shatter", "crack"}, "glass": {"glass_shatter", "crack"},
    "tyre": {"tire_flat"}, "tire": {"tire_flat"},
}
VISIBLE_SYMPTOMS = set(SYMPTOM_TO_DAMAGE)

# base cost ranges (INR) for a passenger car, by damage type & severity
DAMAGE_CATALOGUE = {
    "dent":          ("BD-DNT", "Dent removal (PDR / panel beating) and refinish", {"minor": (1500, 3500), "moderate": (3500, 8000), "severe": (8000, 25000)}),
    "scratch":       ("BD-SCR", "Scratch repair, polish / panel repaint",            {"minor": (800, 2500), "moderate": (2500, 6000), "severe": (6000, 15000)}),
    "crack":         ("BD-CRK", "Cracked part repair or replacement",               {"minor": (2000, 5000), "moderate": (5000, 12000), "severe": (12000, 30000)}),
    "glass_shatter": ("GL-RPL", "Glass / windshield replacement",                   {"minor": (4000, 9000), "moderate": (6000, 15000), "severe": (9000, 30000)}),
    "lamp_broken":   ("EL-LMP", "Headlamp / tail-lamp assembly replacement",        {"minor": (2500, 6000), "moderate": (4000, 12000), "severe": (8000, 35000)}),
    "tire_flat":     ("TY-FLT", "Puncture repair / tyre replacement",               {"minor": (200, 600), "moderate": (300, 5000), "severe": (3500, 12000)}),
    "rust":          ("BD-RST", "Rust treatment, anti-corrosion and repaint",       {"minor": (1500, 4000), "moderate": (4000, 10000), "severe": (10000, 30000)}),
}
TYPE_MULT = {"motorcycle": 0.4, "bicycle": 0.15, "car": 1.0, "truck": 1.6, "bus": 2.2}
PREMIUM = ("bmw", "mercedes", "audi", "land rover", "volvo", "tesla", "jaguar", "lexus", "porsche")

INTENT_SERVICES = {
    "service_booking": ("MT-PRD", "Periodic maintenance service (oil, filters, fluids, 40-pt check)", (2500, 7000), "low"),
    "inspection": ("IN-MPI", "Multi-point vehicle inspection & report", (500, 1500), "low"),
    "roadside_assistance": ("RS-TOW", "Roadside assistance / towing to workshop", (1000, 4000), "critical"),
    "insurance_claim": ("IN-CLM", "Insurance claim documentation & surveyor coordination", (0, 0), "medium"),
}
MECH_SYMPTOMS = {
    "noise": ("DG-NVH", "Noise/vibration diagnosis", (500, 1500)),
    "vibration": ("DG-NVH", "Noise/vibration diagnosis", (500, 1500)),
    "leak": ("DG-LEK", "Fluid leak diagnosis", (500, 1500)),
    "overheating": ("DG-CLT", "Cooling system diagnosis", (800, 2500)),
    "smoke": ("DG-ENG", "Engine / exhaust smoke diagnosis", (1000, 3000)),
    "squeal": ("BR-INS", "Brake inspection (pads/discs)", (500, 1500)),
    "grinding": ("BR-INS", "Brake inspection (pads/discs)", (500, 1500)),
    "not starting": ("EL-STR", "Starting/charging system diagnosis", (500, 2000)),
    "won't start": ("EL-STR", "Starting/charging system diagnosis", (500, 2000)),
    "warning light": ("DG-OBD", "OBD-II scan & fault code diagnosis", (500, 1200)),
    "pulling": ("SU-ALN", "Wheel alignment & suspension check", (600, 2000)),
}


def _maxp(*ps: str) -> str:
    return max(ps, key=PRIORITY_ORDER.index)


def fuse(vision: VisionResult | None, intent: IntentResult, meta: VehicleMetadata, damage_model_learned: bool):
    checks: list[Consistency] = []
    items: dict[str, ServiceItem] = {}
    pv = vision.primary_vehicle if vision else None

    # ---- 1. Vehicle present -------------------------------------------------
    if vision is None:
        checks.append(Consistency(check="vehicle_in_image", status="skipped", detail="No image supplied."))
    elif pv is None:
        checks.append(Consistency(check="vehicle_in_image", status="fail",
                                  detail="No vehicle detected in the image; ask the customer for a clearer photo."))
    else:
        checks.append(Consistency(check="vehicle_in_image", status="pass",
                                  detail=f"Detected {pv.vehicle_type} ({pv.confidence:.0%})."))

    # ---- 2. Vision vs metadata vehicle type ---------------------------------
    if pv and meta.vehicle_type and pv.vehicle_type != meta.vehicle_type and meta.vehicle_type in pv.alt_types:
        checks.append(Consistency(
            check="vehicle_type_vs_registry", status="pass",
            detail=f"Camera was split between {pv.vehicle_type} and {', '.join(pv.alt_types)}; registry body "
                   f"'{meta.body_class}' resolves it to {meta.vehicle_type}."))
        pv = pv.model_copy(update={"vehicle_type": meta.vehicle_type,
                                   "sub_type": (meta.body_class or pv.sub_type).lower()})
        vision.primary_vehicle = pv  # resolved label flows into the service record
    elif pv and meta.vehicle_type and pv.vehicle_type != meta.vehicle_type and any(
            v.vehicle_type == meta.vehicle_type for v in vision.vehicles):
        checks.append(Consistency(
            check="vehicle_type_vs_registry", status="warn",
            detail=f"Several vehicles in frame. Main subject looks like a {pv.vehicle_type}, but a {meta.vehicle_type} "
                   f"matching the registry is also visible - ask for a photo of just the customer's vehicle."))
    elif pv and meta.vehicle_type:
        ok = pv.vehicle_type == meta.vehicle_type
        checks.append(Consistency(
            check="vehicle_type_vs_registry", status="pass" if ok else "fail",
            detail=f"Camera: {pv.vehicle_type}; registry/VIN: {meta.vehicle_type} ({meta.body_class or 'n/a'})."
                   + ("" if ok else " Possible wrong VIN/registration or wrong photo.")))
    else:
        checks.append(Consistency(check="vehicle_type_vs_registry", status="skipped",
                                  detail="Need both an image and VIN/registry body type."))

    # ---- 3. Customer description vs visible damage --------------------------
    detected = {d.damage_type for d in (vision.damages if vision else [])}
    ents = intent.entities or {}
    claimed: set[str] = set()
    for s in ents.get("symptoms", []) or []:
        claimed |= SYMPTOM_TO_DAMAGE.get(str(s).lower(), set())
    for c in ents.get("components", []) or []:
        if any(w in " ".join(map(str, ents.get("symptoms", []) or [])).lower() for w in ("broken", "crack", "shatter", "flat")):
            claimed |= COMPONENT_TO_DAMAGE.get(str(c).lower(), set())
    issues_text = " ".join(intent.reported_issues).lower()
    for s, dset in SYMPTOM_TO_DAMAGE.items():
        if s in issues_text:
            claimed |= dset
    if vision is not None and pv is not None:
        if claimed:
            confirmed = claimed & detected
            missing = claimed - detected
            status = "pass" if not missing else ("warn" if confirmed else "warn")
            detail = (f"Customer reports {sorted(claimed)}; camera confirms {sorted(confirmed) or 'none'}."
                      + (f" Not visible: {sorted(missing)} - request close-up photos of that area." if missing else ""))
            checks.append(Consistency(check="reported_vs_visible_damage", status=status, detail=detail))
        else:
            checks.append(Consistency(check="reported_vs_visible_damage", status="skipped",
                                      detail="Customer did not describe visible damage."))
        unreported = detected - claimed
        if unreported and claimed:
            checks.append(Consistency(check="unreported_damage", status="warn",
                                      detail=f"Camera also found {sorted(unreported)} not mentioned by customer - record as pre-existing."))
    if intent.primary_intent == "insurance_claim" and vision is not None and not detected:
        checks.append(Consistency(check="claim_evidence", status="warn",
                                  detail="Insurance claim requested but no damage visible in image - additional evidence required."))

    # ---- 4. Metadata sanity -------------------------------------------------
    if meta.vin_valid is False:
        checks.append(Consistency(check="vin_format", status="fail", detail="; ".join(meta.warnings) or "Invalid VIN."))
    elif meta.vin:
        checks.append(Consistency(check="vin_format", status="pass" if not meta.warnings else "warn",
                                  detail="; ".join(meta.warnings) or "VIN structure and check digit valid."))

    # ---- 5. Service items ---------------------------------------------------
    vtype = (pv.vehicle_type if pv else None) or meta.vehicle_type or "car"
    mult = TYPE_MULT.get(vtype, 1.0) * (1.6 if (meta.make or "").lower().startswith(PREMIUM) else 1.0)
    damage_priority = "low"
    for d in (vision.damages if vision else []):
        if d.damage_type not in DAMAGE_CATALOGUE:
            continue
        code, desc, ranges = DAMAGE_CATALOGUE[d.damage_type]
        lo, hi = ranges[d.severity]
        prio = {"minor": "low", "moderate": "medium", "severe": "high"}[d.severity]
        if d.damage_type in ("glass_shatter", "tire_flat", "lamp_broken"):
            prio = _maxp(prio, "high")  # safety relevant
        damage_priority = _maxp(damage_priority, prio)
        key = f"{code}-{d.location}"
        items[key] = ServiceItem(code=code, description=f"{desc} - {d.location}",
                                 reason=f"Camera: {d.damage_type} ({d.severity}, {d.confidence:.0%})",
                                 est_cost_inr_min=int(lo * mult), est_cost_inr_max=int(hi * mult), priority=prio)
    for intent_name in [intent.primary_intent, *intent.secondary_intents]:
        if intent_name in INTENT_SERVICES:
            code, desc, (lo, hi), prio = INTENT_SERVICES[intent_name]
            items.setdefault(code, ServiceItem(code=code, description=desc, reason=f"Customer intent: {intent_name}",
                                               est_cost_inr_min=int(lo * mult), est_cost_inr_max=int(hi * mult), priority=prio))
    for s in ents.get("symptoms", []) or []:
        s = str(s).lower()
        if s in MECH_SYMPTOMS:
            code, desc, (lo, hi) = MECH_SYMPTOMS[s]
            items.setdefault(code, ServiceItem(code=code, description=desc, reason=f"Customer reports: {s}",
                                               est_cost_inr_min=int(lo * mult), est_cost_inr_max=int(hi * mult),
                                               priority="high" if code.startswith("BR") else "medium"))
    odo = meta.odometer_km or ents.get("odometer_km")
    if odo and "MT-PRD" not in items and int(odo) % 10000 > 9000:
        items["MT-PRD"] = ServiceItem(code="MT-PRD", description=INTENT_SERVICES["service_booking"][1],
                                      reason=f"Odometer {odo} km is close to the next 10,000 km service interval",
                                      est_cost_inr_min=int(2500 * mult), est_cost_inr_max=int(7000 * mult), priority="low")

    overall = _maxp(intent.urgency, damage_priority)
    review_reasons = []
    if any(c.status == "fail" for c in checks):
        review_reasons.append("consistency check failed")
    if any(c.status == "warn" for c in checks):
        review_reasons.append("consistency warning")
    if vision is not None and not damage_model_learned:
        review_reasons.append("damage assessed by heuristic fallback model")
    if intent.confidence < 0.5:
        review_reasons.append("low intent confidence")
    if intent.primary_intent == "insurance_claim":
        review_reasons.append("insurance claims always need surveyor review")

    return checks, list(items.values()), overall, review_reasons
