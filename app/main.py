"""FastAPI application: REST API, WebSocket real-time stream and a demo web UI.

Run locally:  uvicorn app.main:app --host 0.0.0.0 --port 8000
Docs:         http://localhost:8000/docs  (Swagger)   /redoc
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import (Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile,
                     WebSocket, WebSocketDisconnect)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app import config
from app.cv.vision import VisionService, decode_image
from app.metadata.vehicle_meta import resolve_metadata
from app.nlp.intent import extract_intent
from app.pipeline import Pipeline
from app.records.service_record import list_records, load_record
from app.schemas import IntentResult, ServiceRecord, VehicleMetadata, VisionResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("vip")
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["pipeline"] = Pipeline()
    # warm-up so the first real request is fast
    import numpy as np
    STATE["pipeline"].vision.analyze(np.zeros((480, 640, 3), np.uint8))
    log.info("Pipeline ready")
    yield


app = FastAPI(
    title="Vehicle Intelligence Platform API",
    version="1.0.0",
    description="Multi-modal AI: vehicle type detection, visible damage identification, LLM customer-intent "
                "extraction, vehicle metadata integration and structured service-record generation.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def auth(x_api_key: Optional[str] = Header(default=None)):
    if config.API_KEY and x_api_key != config.API_KEY:
        raise HTTPException(401, "Invalid or missing X-API-Key header")


def pipe() -> Pipeline:
    return STATE["pipeline"]


async def read_image(file: UploadFile | None):
    if file is None or not file.filename:
        return None
    data = await file.read()
    if len(data) > config.MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(413, f"Image larger than {config.MAX_IMAGE_MB} MB")
    try:
        return decode_image(data)
    except ValueError as e:
        raise HTTPException(400, str(e))


class IntentRequest(BaseModel):
    text: str = Field(..., examples=["Someone hit my car's rear bumper yesterday, big dent. Need insurance claim, can you pick it up tomorrow 10am?"])


class AnalyzeResponse(BaseModel):
    record: ServiceRecord
    vision: Optional[VisionResult] = None
    annotated_image: Optional[str] = Field(None, description="data:image/jpeg;base64,... with boxes drawn")


# ------------------------------------------------------------------ UI & health
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(config.BASE_DIR / "app" / "static" / "index.html")


@app.get("/health", tags=["system"])
def health():
    p: Pipeline = STATE.get("pipeline")
    return {"status": "ok" if p else "starting",
            "models": {"vehicle": p.vision.vehicle.name if p else None,
                       "damage": p.vision.damage.name if p else None,
                       "intent": f"llm:{config.LLM_MODEL}" if config.LLM_API_KEY else "rule-based-fallback"}}


# ------------------------------------------------------------------ full pipeline
@app.post("/api/v1/analyze", response_model=AnalyzeResponse, tags=["pipeline"], dependencies=[Depends(auth)],
          summary="Full multi-modal analysis -> structured service record")
async def analyze(
    image: Optional[UploadFile] = File(None, description="Vehicle photo (jpg/png/webp)"),
    message: str = Form("", description="Customer message / complaint / request"),
    vin: Optional[str] = Form(None),
    registration_number: Optional[str] = Form(None),
    metadata: Optional[str] = Form(None, description='Extra metadata as JSON, e.g. {"odometer_km": 45000, "make": "Honda"}'),
    annotate: bool = Form(True),
):
    img = await read_image(image)
    try:
        meta_dict = json.loads(metadata) if metadata else None
    except json.JSONDecodeError:
        raise HTTPException(400, "metadata must be valid JSON")
    if img is None and not message.strip() and not vin and not registration_number:
        raise HTTPException(400, "Provide at least an image, a message, a VIN or a registration number")
    rec, vis = await pipe().run(image=img, message=message, vin=vin, registration_number=registration_number,
                                metadata=meta_dict)
    ann = VisionService.annotate(img, vis) if (annotate and img is not None and vis) else None
    return AnalyzeResponse(record=rec, vision=vis, annotated_image=ann)


# ------------------------------------------------------------------ individual modules
@app.post("/api/v1/vision/vehicle", response_model=VisionResult, tags=["computer vision"], dependencies=[Depends(auth)],
          summary="Vehicle type detection only")
async def detect_vehicle(image: UploadFile = File(...)):
    img = await read_image(image)
    if img is None:
        raise HTTPException(400, "image required")
    v = pipe().vision
    t0 = time.perf_counter()
    vehicles = await run_in_threadpool(v.vehicle.detect, img)
    return VisionResult(image_width=img.shape[1], image_height=img.shape[0], vehicles=vehicles,
                        primary_vehicle=v.vehicle.primary(vehicles), damages=[], vehicle_model=v.vehicle.name,
                        damage_model="not-run", latency_ms=round((time.perf_counter() - t0) * 1000, 1))


@app.post("/api/v1/vision/damage", response_model=VisionResult, tags=["computer vision"], dependencies=[Depends(auth)],
          summary="Vehicle + visible damage detection")
async def detect_damage(image: UploadFile = File(...)):
    img = await read_image(image)
    if img is None:
        raise HTTPException(400, "image required")
    return await run_in_threadpool(pipe().vision.analyze, img)


@app.post("/api/v1/intent", response_model=IntentResult, tags=["nlp"], dependencies=[Depends(auth)],
          summary="Customer intent extraction (LLM with rule-based fallback)")
async def intent(req: IntentRequest):
    return await extract_intent(req.text)


@app.get("/api/v1/vehicle", response_model=VehicleMetadata, tags=["metadata"], dependencies=[Depends(auth)],
         summary="Resolve vehicle metadata from VIN and/or registration number")
async def vehicle(vin: Optional[str] = Query(None), registration_number: Optional[str] = Query(None)):
    if not vin and not registration_number:
        raise HTTPException(400, "vin or registration_number required")
    return await run_in_threadpool(resolve_metadata, vin, registration_number, None)


@app.get("/api/v1/records", tags=["records"], dependencies=[Depends(auth)])
def records(limit: int = 50):
    return list_records(limit)


@app.get("/api/v1/records/{record_id}", tags=["records"], dependencies=[Depends(auth)])
def record(record_id: str):
    r = load_record(record_id)
    if not r:
        raise HTTPException(404, "record not found")
    return r


# ------------------------------------------------------------------ real-time stream
@app.websocket("/ws/stream")
async def stream(ws: WebSocket):
    """Real-time inference over WebSocket.

    Client -> server messages (JSON):
      {"type": "frame", "image": "<base64 jpeg, data-url ok>"}         per camera frame
      {"type": "context", "message": "...", "vin": "...", "registration_number": "..."}
      {"type": "finalize"}   -> builds a service record from the best frame seen + context
    Server -> client:
      {"type": "frame_result", "vision": {...}, "annotated_image": "...", "fps": 7.9, "dropped": 3}
      {"type": "record", "record": {...}}
    Latest-frame-wins: if frames arrive faster than inference, stale frames are dropped so
    latency stays bounded (no growing queue).
    """
    if config.API_KEY and ws.query_params.get("api_key") != config.API_KEY:
        await ws.close(code=4401)
        return
    await ws.accept()
    p = pipe()
    latest: dict = {"frame": None}
    ctx: dict = {"message": "", "vin": None, "registration_number": None}
    best: dict = {"vision": None, "score": -1}
    stats = {"dropped": 0, "done": 0, "t0": time.perf_counter()}
    new_frame = asyncio.Event()
    closed = False

    async def worker():
        while not closed:
            await new_frame.wait()
            new_frame.clear()
            data, latest["frame"] = latest["frame"], None
            if data is None:
                continue
            try:
                img = decode_image(data)
            except ValueError:
                continue
            vis = await run_in_threadpool(p.vision.analyze, img)
            score = (1 if vis.primary_vehicle else 0) * (1 + len(vis.damages)) * (vis.primary_vehicle.confidence if vis.primary_vehicle else 0)
            if score > best["score"]:
                best.update(vision=vis, score=score)
            stats["done"] += 1
            el = time.perf_counter() - stats["t0"]
            try:
                await ws.send_json({"type": "frame_result", "vision": vis.model_dump(),
                                    "annotated_image": VisionService.annotate(img, vis),
                                    "fps": round(stats["done"] / el, 2) if el else None, "dropped": stats["dropped"]})
            except Exception:
                return

    task = asyncio.create_task(worker())
    try:
        while True:
            msg = await ws.receive_json()
            t = msg.get("type")
            if t == "frame":
                b64 = msg.get("image", "")
                b64 = b64.split(",", 1)[1] if b64.startswith("data:") else b64
                if latest["frame"] is not None:
                    stats["dropped"] += 1
                latest["frame"] = base64.b64decode(b64)
                new_frame.set()
            elif t == "context":
                ctx.update({k: msg.get(k) for k in ctx if k in msg})
                await ws.send_json({"type": "ack", "context": ctx})
            elif t == "finalize":
                rec, _ = await p.run(image=None, message=ctx["message"] or "", vin=ctx["vin"],
                                     registration_number=ctx["registration_number"], precomputed_vision=best["vision"])
                await ws.send_json({"type": "record", "record": json.loads(rec.model_dump_json())})
            else:
                await ws.send_json({"type": "error", "detail": f"unknown message type {t!r}"})
    except WebSocketDisconnect:
        pass
    finally:
        closed = True
        new_frame.set()
        task.cancel()
