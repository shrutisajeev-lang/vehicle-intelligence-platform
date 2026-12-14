# Vehicle Intelligence Platform — Multi-Modal AI System

A multi-modal AI service. It takes a **vehicle photo**, a **free-text customer message** and **vehicle identifiers (VIN / registration number)**, and turns them into a **structured, validated vehicle service record**. The service runs through a REST API, a real-time WebSocket stream and a demo web UI.

| Deliverable | Where |
|---|---|
| Vehicle type detection (CV) | `app/cv/vehicle_detector.py`, YOLOv8 → ONNX Runtime |
| Visible damage identification (CV) | `app/cv/damage_detector.py`, YOLOv8 damage model (CarDD) + classical-CV fallback |
| Customer intent extraction (LLM/NLP) | `app/nlp/intent.py`, LLM with strict JSON output + rule-based fallback |
| Vehicle metadata integration | `app/metadata/vehicle_meta.py`, VIN decoding, registry dataset, NHTSA vPIC |
| Multi-modal reasoning | `app/reasoning/fusion.py`, cross-checks between image, text and metadata |
| Structured service records | `app/records/service_record.py`, Pydantic schema, persisted as JSON |
| Functional API | `app/main.py`, FastAPI, Swagger at `/docs` |
| Real-time inference pipeline | `app/pipeline.py` (concurrent branches) + `WS /ws/stream` (live camera) |
| Deployment | `Dockerfile`, `render.yaml`, Hugging Face Spaces (see **Deploy**) |

---

## Architecture

```mermaid
flowchart LR
    A[Vehicle image / camera frames] --> V[Vision service]
    V --> V1[YOLOv8 vehicle detector<br/>type + body style + occluders]
    V1 --> V2[Damage detector<br/>YOLOv8-CarDD or CV fallback]
    B[Customer message] --> N[Intent extractor<br/>LLM JSON + regex entities]
    C[VIN / Reg. no. / metadata] --> M[Metadata resolver<br/>VIN decode + registry + NHTSA]
    V2 --> F[Multi-modal fusion & reasoning]
    N --> F
    M --> F
    F --> R[Structured service record<br/>checks, services, cost, priority, review flag]
    R --> API[(REST / WebSocket / UI)]
```

The three input branches run **concurrently**: vision and metadata in a thread pool, and the LLM call asynchronously. End-to-end latency is therefore roughly the slowest branch, not the sum of all three. On a 2-vCPU CPU box, vision takes about 70–110 ms per image (YOLOv8n ONNX), and the full pipeline without the LLM takes about 100 ms.

## Approach

**1. Vehicle type detection.** YOLOv8n, pretrained on COCO and exported to **ONNX**, so serving needs no PyTorch. That keeps the container small (~300 MB) and fast on CPU. It detects `car / motorcycle / bus / truck / bicycle`. The *primary* vehicle is chosen as the largest, most confident motor vehicle. A body-style estimate (sedan / hatchback / SUV / pickup …) comes from box geometry. When YOLO gives two classes for the same object (pickups and SUVs are often both "car" and "truck"), the alternative label is kept so the metadata can settle it later.

**2. Damage identification.** The production path is a YOLOv8 detector fine-tuned on **CarDD** (dent, scratch, crack, glass_shatter, lamp_broken, tire_flat), using `training/train_damage.py`. When no trained weights are present, a **classical-CV fallback** keeps the pipeline working end to end:
- rust: HSV segmentation plus a texture check
- scratches: morphological top-hat, then Hough lines kept only for diagonal, spatially compact segments
- cracks / shattered glass: grid edge density plus gradient-orientation entropy

People standing in front of the vehicle are masked out first. Each damage gets a severity (from damage area ÷ vehicle area, with safety-critical classes raised) and a location zone. Fallback results are always sent to human review.

**3. Intent extraction (LLM).** Any OpenAI-compatible LLM works (Groq Llama-3.1 by default, also OpenAI, OpenRouter or Ollama). The prompt fixes the intent taxonomy, sets `temperature=0`, and uses `response_format=json_object`. The output is validated with Pydantic. Regex-extracted hard identifiers (VIN, Indian registration format, odometer, ₹ budget, dates such as "tomorrow" or "Saturday") are merged in, so the LLM can't drop them. If there's no key, a timeout or invalid JSON, a deterministic rule-based extractor takes over. The service never fails because of the LLM.

**4. Vehicle metadata.** Sources are merged in this order: request fields, then a registry dataset (`data/vehicle_metadata.csv`; swap in the brief's dataset), then the NHTSA vPIC VIN decoder, then offline VIN decoding (structure, ISO 3779 check digit, WMI → manufacturer including Indian WMIs, model-year code).

**5. Multi-modal reasoning (the core of the system).** The fusion layer cross-checks the modalities instead of just putting them side by side:
- *Image vs registry:* does the detected vehicle type match the VIN/registry body class? A mismatch suggests the wrong photo or wrong VIN. Ambiguous detections (car/truck) are resolved using the registry.
- *Text vs image:* the damage the customer describes is compared with what the camera sees. Claimed damage that isn't visible leads to a request for close-ups. Visible damage that wasn't mentioned is recorded as pre-existing.
- *Intent vs evidence:* an insurance claim with no visible damage is flagged as needing more evidence.
- *Metadata rules:* an odometer near a service interval adds periodic maintenance.
- Service line items and ₹ cost ranges are scaled by vehicle class and premium make. Overall priority is the higher of the customer's urgency and the damage severity. A `requires_human_review` flag lists its reasons.
- Technician notes are written by the LLM from the fused JSON (with a template fallback).

**6. Real-time pipeline.** `WS /ws/stream` takes camera frames and returns annotated detections for each frame. It uses **latest-frame-wins** back-pressure: stale frames are dropped, so latency stays bounded and no queue builds up. On `finalize`, the best frame plus the conversation context become a service record. The web UI's *Live camera* tab uses this.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # optional: add a free Groq key to LLM_API_KEY
uvicorn app.main:app --reload --port 8000
```
Open http://localhost:8000 for the UI and http://localhost:8000/docs for Swagger.

Run the tests (12 tests: CV, intent with LLM + fallback, VIN, fusion, REST, WebSocket):
```bash
pip install -r requirements-dev.txt && pytest -q
```

Docker:
```bash
docker build -t vip . && docker run -p 7860:7860 --env-file .env vip
```

## Train the damage model (recommended before submission)

1. Open a free Colab notebook with a **T4 GPU**, then `pip install ultralytics`.
2. Get **CarDD** (https://cardd-ustc.github.io/, COCO format) or a Roboflow "car damage" dataset exported as *YOLOv8*.
3. Run `python training/train_damage.py --coco-dir /content/CarDD_COCO` (or `--data data.yaml`). It takes about 1 hour.
4. Copy the resulting `models/damage_yolov8.onnx` into this repo's `models/` folder and restart. `/health` will then show `yolov8-damage-onnx`.

`training/evaluate.py <folder>` reports vehicle-type accuracy and latency on a labelled folder (`folder/<class>/*.jpg`).

## Deploy (temporary public URL)

**Option A: Hugging Face Spaces (free, 16 GB RAM, recommended)**
1. Create a Space → SDK **Docker** → blank.
2. `git clone https://huggingface.co/spaces/<you>/<space>` and copy this project into it.
3. Put the header from `deploy/huggingface_space_header.md` at the top of the Space's `README.md`.
4. Run `git lfs install && git lfs track "*.onnx"`, then `git add . && git commit -m init && git push`.
5. Under Space → Settings → *Variables and secrets*, add `LLM_API_KEY` (secret).
6. The URL is `https://<you>-<space>.hf.space`.

**Option B: Render (from GitHub)**: New → *Blueprint* → pick the repo (uses `render.yaml`) → set `LLM_API_KEY`. The free tier sleeps after 15 minutes idle, so the first request takes about 1 minute.

**Option C: Instant tunnel from your laptop**: run the app, then `cloudflared tunnel --url http://localhost:8000` (or `ngrok http 8000`).

## API (summary — full details in `docs/API.md` and `/docs`)

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | status and which models are loaded |
| POST | `/api/v1/analyze` | **full pipeline**: multipart `image`, `message`, `vin`, `registration_number`, `metadata` (JSON) → service record + vision + annotated image |
| POST | `/api/v1/vision/vehicle` | vehicle type detection |
| POST | `/api/v1/vision/damage` | vehicle + damage detection |
| POST | `/api/v1/intent` | `{"text": ...}` → intent JSON |
| GET | `/api/v1/vehicle?vin=&registration_number=` | metadata lookup |
| GET | `/api/v1/records`, `/api/v1/records/{id}` | stored service records |
| WS | `/ws/stream` | real-time frames → detections; `finalize` → record |

## Project layout
```
app/
  main.py            FastAPI app (REST + WebSocket + UI)
  pipeline.py        concurrent end-to-end orchestration
  cv/                yolo_onnx.py, vehicle_detector.py, damage_detector.py, vision.py
  nlp/intent.py      LLM + rule-based intent extraction, LLM technician notes
  metadata/          VIN decoding, registry, NHTSA
  reasoning/fusion.py multi-modal consistency checks, service items, priority
  records/           service record builder + store
  static/index.html  demo UI (upload + live camera)
models/yolov8n.onnx  COCO vehicle detector (damage model goes here after training)
data/vehicle_metadata.csv  sample registry (synthetic sample data)
training/            train_damage.py, export_vehicle_model.py, evaluate.py
tests/               pytest suite
docs/                API.md, sample_response.json
```

## Limitations & next steps
- The damage fallback is heuristic. Production accuracy needs the trained CarDD model (script included). A next step is instance segmentation (YOLOv8-seg) for exact damaged area and part-level localisation (bumper / door / fender via a car-parts model).
- Body style from box geometry is approximate. A fine-tuned classifier (Stanford Cars / brief dataset) could plug into `_sub_type`.
- Cost ranges are illustrative catalogue values. A real deployment would pull a parts and labour price list by make and model.
- Records are stored as JSON files. Swap in Postgres or Mongo for multi-instance deployment.
