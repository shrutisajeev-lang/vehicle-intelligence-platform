"""Customer intent extraction.

Primary:  LLM (any OpenAI-compatible chat endpoint - Groq Llama-3.1, GPT-4o-mini, etc.)
          prompted for strict JSON, validated with Pydantic.
Fallback: deterministic rule/regex extractor (also used to cross-check the LLM and when
          no API key is configured or the call fails/times out).
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import date, timedelta

import httpx

from app import config
from app.schemas import IntentResult

log = logging.getLogger(__name__)

INTENTS = {
    "service_booking": "Book periodic/general service or maintenance appointment",
    "repair_request": "Fix a specific mechanical/electrical problem or visible damage",
    "insurance_claim": "Raise or support an insurance claim after accident/damage",
    "cost_estimate": "Wants a price/quotation before deciding",
    "roadside_assistance": "Vehicle stuck/breakdown, needs towing or on-spot help now",
    "inspection": "Pre-purchase / pre-trip / PUC / fitness inspection",
    "complaint": "Unhappy about earlier service or recurring problem",
    "status_inquiry": "Asking about status of an existing job/claim",
    "general_inquiry": "Anything else",
}

KEYWORDS = {
    "service_booking": ["service", "servicing", "maintenance", "oil change", "book", "appointment", "slot", "schedule", "periodic"],
    "repair_request": ["repair", "fix", "dent", "scratch", "broken", "crack", "damage", "noise", "leak", "not working", "replace", "bumper", "headlight", "windshield", "brake"],
    "insurance_claim": ["insurance", "claim", "accident", "collision", "hit", "policy", "surveyor", "cashless", "fir"],
    "cost_estimate": ["cost", "price", "estimate", "quote", "quotation", "how much", "charges", "budget"],
    "roadside_assistance": ["stuck", "breakdown", "broke down", "tow", "towing", "won't start", "wont start", "flat tyre", "flat tire", "stranded", "highway"],
    "inspection": ["inspection", "inspect", "check-up", "checkup", "pre-purchase", "puc", "fitness", "before trip"],
    "complaint": ["complaint", "unhappy", "disappointed", "again", "still", "worst", "not satisfied", "poor service", "refund"],
    "status_inquiry": ["status", "when will", "ready yet", "update on", "track", "job card"],
}

COMPONENTS = ["bumper", "headlight", "taillight", "tail light", "windshield", "windscreen", "door", "bonnet", "hood",
              "fender", "mirror", "tyre", "tire", "wheel", "brake", "engine", "clutch", "gearbox", "battery", "ac",
              "suspension", "radiator", "exhaust", "boot", "trunk", "roof", "glass", "paint", "steering", "horn", "wiper"]

SYMPTOMS = ["dent", "scratch", "crack", "noise", "leak", "vibration", "overheating", "smoke", "rust", "shatter",
            "flat", "puncture", "squeal", "grinding", "not starting", "won't start", "warning light", "pulling"]

SYSTEM_PROMPT = f"""You are an intake assistant for a vehicle service centre. Extract the customer's intent from their message.
Allowed intents: {json.dumps(INTENTS)}
Return ONLY a JSON object with keys:
 primary_intent (one allowed intent), secondary_intents (list of allowed intents), confidence (0-1),
 urgency (low|medium|high|critical; critical = safety risk or stranded), sentiment (positive|neutral|negative),
 reported_issues (list of short strings, e.g. "dent on rear bumper"),
 entities (object; include when present: components [list], symptoms [list], preferred_date (YYYY-MM-DD),
   preferred_time, location, budget_inr (number), insurance_provider, registration_number, vin, odometer_km (number),
   pickup_drop_required (bool)),
 summary (one sentence for a technician).
Do not invent facts that are not in the message. Today's date is {{today}}."""


def _rule_based(text: str) -> dict:
    t = text.lower()
    scores = {k: sum(1 for w in ws if re.search(rf"\b{re.escape(w)}", t)) for k, ws in KEYWORDS.items()}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    primary = ranked[0][0] if ranked[0][1] > 0 else "general_inquiry"
    # accident + damage words => claim is usually the real goal
    if scores["insurance_claim"] >= 2 and scores["repair_request"] >= 1 and "insurance" in t:
        primary = "insurance_claim"
    secondary = [k for k, v in ranked if v > 0 and k != primary][:3]
    total = sum(scores.values()) or 1
    conf = round(min(0.4 + 0.5 * scores.get(primary, 0) / total, 0.85), 2) if primary != "general_inquiry" else 0.3

    entities: dict = {}
    comps = sorted({c for c in COMPONENTS if re.search(rf"\b{re.escape(c)}s?\b", t)})
    if comps:
        entities["components"] = comps
    syms = sorted({s for s in SYMPTOMS if re.search(rf"\b{re.escape(s)}", t)})  # \b: 'accident' is not a 'dent'
    if syms:
        entities["symptoms"] = syms
    if m := re.search(r"\b([A-HJ-NPR-Z0-9]{17})\b", text.upper()):
        entities["vin"] = m.group(1)
    if m := re.search(r"\b([A-Z]{2}[ -]?\d{1,2}[ -]?[A-Z]{1,3}[ -]?\d{3,4})\b", text.upper()):
        entities["registration_number"] = re.sub(r"[ -]", "", m.group(1))
    if m := re.search(r"(?:₹|rs\.?|inr)\s*([\d,]+)", t):
        entities["budget_inr"] = int(m.group(1).replace(",", ""))
    if m := re.search(r"([\d,]{3,7})\s*(?:km|kms|kilometers)\b(?!\s+(?:service|servicing))", t):
        entities["odometer_km"] = int(m.group(1).replace(",", ""))
    today = date.today()
    if "day after tomorrow" in t:
        entities["preferred_date"] = str(today + timedelta(days=2))
    elif "tomorrow" in t:
        entities["preferred_date"] = str(today + timedelta(days=1))
    elif "today" in t:
        entities["preferred_date"] = str(today)
    days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    for i, d in enumerate(days):
        if d in t and "preferred_date" not in entities:
            delta = (i - today.weekday()) % 7 or 7
            entities["preferred_date"] = str(today + timedelta(days=delta))
    if m := re.search(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", t):
        entities["preferred_time"] = m.group(1)
    for ins in ["icici lombard", "hdfc ergo", "bajaj allianz", "tata aig", "new india", "acko", "digit", "reliance general", "sbi general"]:
        if ins in t:
            entities["insurance_provider"] = ins.title()
    if any(w in t for w in ["pick up", "pick it up", "pick-up and drop", "pickup and drop", "pickup & drop",
                            "pick up and drop", "drop off", "drop-off", "doorstep"]):
        entities["pickup_drop_required"] = True

    urgency = "low"
    if any(w in t for w in ["urgent", "asap", "immediately", "today", "emergency"]):
        urgency = "high"
    if any(w in t for w in ["stuck", "stranded", "brake fail", "brakes failed", "smoke", "fire", "won't start", "highway"]):
        urgency = "critical"
    elif urgency == "low" and (scores["repair_request"] or scores["insurance_claim"]):
        urgency = "medium"

    neg = sum(w in t for w in ["bad", "worst", "angry", "unhappy", "disappointed", "terrible", "frustrated", "not satisfied"])
    pos = sum(w in t for w in ["thanks", "thank you", "great", "good", "happy", "please"])
    sentiment = "negative" if neg > pos else ("positive" if pos > neg and pos >= 2 else "neutral")

    issues = []
    for c in entities.get("components", []):
        for s in entities.get("symptoms", []):
            if re.search(rf"{s}\w*\W+(?:\w+\W+){{0,4}}{c}|{c}\w*\W+(?:\w+\W+){{0,4}}{s}", t):
                issues.append(f"{s} on {c}")
    if not issues:
        issues = entities.get("symptoms", [])[:3]

    return dict(primary_intent=primary, secondary_intents=secondary, confidence=conf, urgency=urgency,
                entities=entities, reported_issues=issues, sentiment=sentiment,
                summary=f"Customer wants {primary.replace('_', ' ')}"
                        + (f"; issues: {', '.join(issues)}" if issues else "") + ".")


async def _llm(text: str) -> dict:
    payload = {
        "model": config.LLM_MODEL,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT.replace("{today}", str(date.today()))},
            {"role": "user", "content": text[:4000]},
        ],
    }
    async with httpx.AsyncClient(timeout=config.LLM_TIMEOUT) as client:
        r = await client.post(f"{config.LLM_BASE_URL.rstrip('/')}/chat/completions",
                              headers={"Authorization": f"Bearer {config.LLM_API_KEY}"}, json=payload)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
    content = re.sub(r"^```(?:json)?|```$", "", content.strip()).strip()
    data = json.loads(content)
    if data.get("primary_intent") not in INTENTS:
        data["primary_intent"] = "general_inquiry"
    data["secondary_intents"] = [i for i in data.get("secondary_intents", []) if i in INTENTS]
    return data


async def extract_intent(text: str) -> IntentResult:
    t0 = time.perf_counter()
    text = (text or "").strip()
    if not text:
        return IntentResult(primary_intent="general_inquiry", confidence=0.0, urgency="low",
                            summary="No customer message provided.", engine="none", latency_ms=0)
    rules = _rule_based(text)
    if config.LLM_API_KEY:
        try:
            data = await _llm(text)
            # merge: LLM wins, but keep regex-extracted hard identifiers the LLM may have missed
            ents = {**rules["entities"], **(data.get("entities") or {})}
            data["entities"] = {k: v for k, v in ents.items() if v not in (None, "", [], {})}
            res = IntentResult(**{**rules, **data}, engine=f"llm:{config.LLM_MODEL}",
                               latency_ms=round((time.perf_counter() - t0) * 1000, 1))
            return res
        except Exception as e:  # network, quota, bad JSON, validation ...
            log.warning("LLM intent extraction failed, using rule-based fallback: %s", e)
    return IntentResult(**rules, engine="rule-based-fallback",
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1))


async def llm_technician_notes(context: dict) -> str | None:
    """Optional: ask the LLM to write the technician notes from the fused JSON (multi-modal summary)."""
    if not config.LLM_API_KEY:
        return None
    prompt = ("Write 3-4 concise sentences of technician notes for this vehicle service record. "
              "Mention vehicle, what the camera found, what the customer asked for, any mismatch between "
              "them, and next action. Use only the facts given.\n\n" + json.dumps(context, default=str)[:6000])
    try:
        async with httpx.AsyncClient(timeout=config.LLM_TIMEOUT) as client:
            r = await client.post(f"{config.LLM_BASE_URL.rstrip('/')}/chat/completions",
                                  headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
                                  json={"model": config.LLM_MODEL, "temperature": 0.2,
                                        "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        log.warning("LLM notes failed: %s", e)
        return None
