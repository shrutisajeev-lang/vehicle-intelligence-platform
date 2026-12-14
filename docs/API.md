# API Documentation & Testing

Base URL: `http://localhost:8000` locally, or your hosted URL. Interactive docs: **`/docs`** (Swagger UI) and **`/redoc`**.
Authentication: none by default. If `API_KEY` is set on the server, send the header `X-API-Key: <key>` (WebSocket: `?api_key=<key>`).

---

## 1. `POST /api/v1/analyze` — full multi-modal pipeline

`multipart/form-data` fields (at least one of image / message / vin / registration_number is required):

| field | type | notes |
|---|---|---|
| `image` | file | jpg/png/webp, ≤ 10 MB |
| `message` | string | customer's free-text request |
| `vin` | string | 17-char VIN |
| `registration_number` | string | e.g. `MH12CD5678` |
| `metadata` | JSON string | extra fields, e.g. `{"odometer_km": 39800, "make": "Honda"}` |
| `annotate` | bool | default `true`, returns `annotated_image` as a data-URL |

```bash
curl -X POST $URL/api/v1/analyze \
  -F image=@samples/truck_synthetic_damage.jpg \
  -F "message=Someone reversed into my pickup - scratches and rust on the side. I want to file an insurance claim. Can you pick it up tomorrow at 10am?" \
  -F registration_number=HR26GG1100
```

Response: `{ "record": ServiceRecord, "vision": VisionResult, "annotated_image": "data:image/jpeg;base64,..." }`.
See a full real `record` in [`sample_response.json`](sample_response.json). Key fields:

| field | meaning |
|---|---|
| `record_id` | `SR-YYYYMMDD-XXXXXXXX` |
| `status` | `ready` or `needs_review` |
| `vehicle` | detected type/body style + merged metadata (make, model, year, VIN, odometer, sources) |
| `customer_request` | intent, secondary intents, urgency, sentiment, entities, reported issues, engine used |
| `damage_assessment` | list of damages (type, severity, bbox, location, area ratio), max severity, model used |
| `consistency_checks[]` | `{check, status: pass/warn/fail/skipped, detail}` — the cross-modal reasoning |
| `recommended_services[]` | `{code, description, reason, est_cost_inr_min/max, priority}` |
| `estimated_total_inr` | `{min, max}` |
| `overall_priority` | low / medium / high / critical |
| `requires_human_review` | bool; reasons are appended to `technician_notes` |
| `pipeline` | per-stage timings (ms) and the models used |

Errors: `400` (no input / bad image / bad metadata JSON), `401` (API key), `413` (image too large), `422` (validation).

## 2. `POST /api/v1/vision/vehicle` — vehicle type only
```bash
curl -X POST $URL/api/v1/vision/vehicle -F image=@samples/bus.jpg
```
```json
{"image_width":810,"image_height":1080,
 "vehicles":[{"vehicle_type":"bus","sub_type":"bus","confidence":0.87,"bbox":{"x1":17,"y1":231,"x2":802,"y2":768},"alt_types":[]}],
 "primary_vehicle":{...},"damages":[],"vehicle_model":"yolov8-onnx:yolov8n.onnx","damage_model":"not-run","latency_ms":71.3}
```

## 3. `POST /api/v1/vision/damage` — vehicle + damage
```bash
curl -X POST $URL/api/v1/vision/damage -F image=@samples/bus_synthetic_damage.jpg
```

## 4. `POST /api/v1/intent` — customer intent
```bash
curl -X POST $URL/api/v1/intent -H "Content-Type: application/json" \
  -d '{"text":"My Creta headlight is cracked after a minor accident, how much will it cost? reg MH12CD5678"}'
```
```json
{"primary_intent":"repair_request","secondary_intents":["cost_estimate","insurance_claim"],"confidence":0.65,
 "urgency":"medium","entities":{"components":["headlight"],"symptoms":["crack"],"registration_number":"MH12CD5678"},
 "reported_issues":["crack on headlight"],"sentiment":"neutral","summary":"...","engine":"llm:llama-3.1-8b-instant"}
```
Intents: `service_booking, repair_request, insurance_claim, cost_estimate, roadside_assistance, inspection, complaint, status_inquiry, general_inquiry`.

## 5. `GET /api/v1/vehicle` — metadata
```bash
curl "$URL/api/v1/vehicle?vin=MALBM51C5PM123456"
curl "$URL/api/v1/vehicle?registration_number=KA01AB1234"
```

## 6. Records
```bash
curl $URL/api/v1/records
curl $URL/api/v1/records/SR-20261214-2CBD5E3C
```

## 7. `WS /ws/stream` — real-time inference

```
→ {"type":"frame","image":"data:image/jpeg;base64,..."}        (send as fast as you like)
← {"type":"frame_result","vision":{...},"annotated_image":"...","fps":8.1,"dropped":2}
→ {"type":"context","message":"rear bumper dent","registration_number":"MH12CD5678"}
← {"type":"ack","context":{...}}
→ {"type":"finalize"}
← {"type":"record","record":{...ServiceRecord...}}
```
Python client example:
```python
import asyncio, base64, json, websockets
async def main():
    async with websockets.connect("ws://localhost:8000/ws/stream") as ws:
        img = base64.b64encode(open("samples/bus.jpg","rb").read()).decode()
        await ws.send(json.dumps({"type":"frame","image":img}))
        print(json.loads(await ws.recv())["vision"]["primary_vehicle"])
        await ws.send(json.dumps({"type":"finalize"}))
        print(json.loads(await ws.recv())["record"]["record_id"])
asyncio.run(main())
```

## Test scenarios to try

| Scenario | Inputs | Expected reasoning |
|---|---|---|
| Claim with matching evidence | `truck_synthetic_damage.jpg` + "scratches and rust… insurance claim" + `HR26GG1100` | car/truck ambiguity resolved by registry → pass; damage confirmed; review (claim) |
| Wrong photo / wrong vehicle | `bus.jpg` + `KA03HY2211` (scooter) | `vehicle_type_vs_registry: fail` |
| Claim without evidence | `bus.jpg` + "insurance claim for dent" | `claim_evidence: warn`, request close-ups |
| Emergency, text only | "Stuck on highway, won't start, smoke" | `roadside_assistance`, priority `critical`, towing item |
| Service due | "book 40k service Saturday, brakes squeal" + metadata `{"odometer_km":39800}` | periodic service + brake inspection, date parsed |

Automated: `pytest -q` (12 tests, including the WebSocket flow and the LLM success/failure paths).
