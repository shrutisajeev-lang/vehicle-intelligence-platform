"""End-to-end inference pipeline.

   image ──► VisionService (vehicle + damage) ─┐
   text  ──► Intent extractor (LLM / rules)  ──┼──► Fusion / reasoning ──► Service record
   VIN   ──► Metadata resolver               ──┘

The three branches run concurrently (vision + metadata in a thread pool, LLM call async),
so end-to-end latency ≈ the slowest branch, not the sum.
"""
from __future__ import annotations

import asyncio
import time

import numpy as np
from starlette.concurrency import run_in_threadpool

from app.cv.vision import VisionService
from app.metadata.vehicle_meta import resolve_metadata
from app.nlp.intent import extract_intent, llm_technician_notes
from app.reasoning.fusion import fuse
from app.records.service_record import build_record, save_record, template_notes
from app.schemas import ServiceRecord, VisionResult


class Pipeline:
    def __init__(self):
        self.vision = VisionService()

    async def run(self, *, image: np.ndarray | None, message: str, vin: str | None = None,
                  registration_number: str | None = None, metadata: dict | None = None,
                  use_llm_notes: bool = True, persist: bool = True,
                  precomputed_vision: VisionResult | None = None) -> tuple[ServiceRecord, VisionResult | None]:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}

        async def timed(name, coro):
            s = time.perf_counter()
            r = await coro
            timings[name] = round((time.perf_counter() - s) * 1000, 1)
            return r

        async def no_vision():
            return precomputed_vision

        vision_task = (timed("vision", run_in_threadpool(self.vision.analyze, image))
                       if image is not None and precomputed_vision is None else no_vision())
        vision, intent, meta = await asyncio.gather(
            vision_task,
            timed("intent", extract_intent(message)),
            timed("metadata", run_in_threadpool(resolve_metadata, vin, registration_number, metadata)),
        )

        s = time.perf_counter()
        checks, items, overall, review = fuse(vision, intent, meta, self.vision.damage.is_learned)
        timings["fusion"] = round((time.perf_counter() - s) * 1000, 1)

        notes = None
        if use_llm_notes:
            ctx = {"vision": vision.model_dump(exclude={"vehicles"}) if vision else None,
                   "intent": intent.model_dump(), "vehicle": meta.model_dump(exclude_none=True),
                   "checks": [c.model_dump() for c in checks], "services": [i.code for i in items]}
            notes = await timed("llm_notes", llm_technician_notes(ctx))
        notes = notes or template_notes(vision, intent, meta, checks, items)
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)

        rec = build_record(vision=vision, intent=intent, meta=meta, checks=checks, items=items,
                           overall=overall, review_reasons=review, notes=notes, timings=timings, message=message)
        if persist:
            save_record(rec)
        return rec, vision
