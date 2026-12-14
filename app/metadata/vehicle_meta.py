"""Vehicle metadata integration.

Sources merged in priority order:
 1. Fields supplied by the caller in the request (form / JSON) - highest priority.
 2. Local fleet/registry dataset (data/vehicle_metadata.csv - replace with the brief's dataset).
 3. NHTSA vPIC public VIN decoder (free, no key) - optional, cached.
 4. Offline VIN decoding: structure check, ISO 3779 check digit, WMI -> manufacturer, model year.
"""
from __future__ import annotations

import csv
import logging
import re
from functools import lru_cache

import httpx

from app import config
from app.schemas import VehicleMetadata

log = logging.getLogger(__name__)

TRANSLIT = {**{str(d): d for d in range(10)},
            **dict(zip("ABCDEFGH", range(1, 9))), **dict(zip("JKLMN", range(1, 6))), "P": 7, "R": 9,
            **dict(zip("STUVWXYZ", range(2, 10)))}
WEIGHTS = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2]
YEAR_CODES = "ABCDEFGHJKLMNPRSTVWXY123456789"  # 1980.. / 2010..

WMI = {
    "MA1": "Mahindra", "MA3": "Maruti Suzuki", "MAJ": "Ford India", "MAK": "Honda Cars India", "MAL": "Hyundai India",
    "MAT": "Tata Motors", "MBH": "Suzuki (India)", "MBJ": "Toyota Kirloskar", "MBL": "Hero MotoCorp", "MC2": "Eicher / Volvo",
    "MCA": "FCA India", "MD2": "Bajaj Auto", "MD6": "TVS Motor", "ME1": "Yamaha India", "ME4": "Honda Motorcycle India",
    "MEE": "Renault India", "MZB": "Kia India", "MZ7": "MG Motor India", "MEX": "Skoda/VW India", "MAN": "Mahindra (Navistar)",
    "1HG": "Honda (USA)", "1FA": "Ford (USA)", "1FT": "Ford Truck (USA)", "1G1": "Chevrolet (USA)", "2T1": "Toyota (Canada)",
    "3VW": "Volkswagen (Mexico)", "4T1": "Toyota (USA)", "5YJ": "Tesla", "JHM": "Honda (Japan)", "JN1": "Nissan (Japan)",
    "JT2": "Toyota (Japan)", "KMH": "Hyundai (Korea)", "KNA": "Kia (Korea)", "SAL": "Land Rover", "WAU": "Audi",
    "WBA": "BMW", "WDD": "Mercedes-Benz", "WVW": "Volkswagen", "YV1": "Volvo", "ZFA": "Fiat",
}

BODY_TO_TYPE = [("motorcycle", "motorcycle"), ("scooter", "motorcycle"), ("bus", "bus"), ("truck", "truck"),
                ("pickup", "truck"), ("van", "car"), ("sedan", "car"), ("hatchback", "car"), ("suv", "car"),
                ("sport utility", "car"), ("coupe", "car"), ("wagon", "car"), ("convertible", "car"), ("mpv", "car")]


def body_to_vehicle_type(body: str | None) -> str | None:
    if not body:
        return None
    b = body.lower()
    for k, v in BODY_TO_TYPE:
        if k in b:
            return v
    return None


def vin_check_digit_ok(vin: str) -> bool:
    total = sum(TRANSLIT[c] * w for c, w in zip(vin, WEIGHTS))
    cd = total % 11
    return vin[8] == ("X" if cd == 10 else str(cd))


def decode_vin_offline(vin: str) -> dict:
    vin = vin.strip().upper()
    out: dict = {"vin": vin, "warnings": []}
    if not re.fullmatch(r"[A-HJ-NPR-Z0-9]{17}", vin):
        out["vin_valid"] = False
        out["warnings"].append("VIN must be 17 chars and cannot contain I, O or Q.")
        return out
    out["vin_valid"] = True
    if not vin_check_digit_ok(vin):
        # Check digit is mandatory in North America only; many Indian/EU VINs don't use it.
        out["warnings"].append("VIN check digit (pos 9) does not validate - fine for non-North-American VINs, verify otherwise.")
    make = WMI.get(vin[:3]) or WMI.get(vin[:2] + "*")
    if make:
        out["make"] = make
    yc = vin[9]
    if yc in YEAR_CODES:
        idx = YEAR_CODES.index(yc)
        # 30-year cycle: prefer the most recent year not in the future
        from datetime import date
        cands = [1980 + idx, 2010 + idx]
        cands = [y for y in cands if y <= date.today().year + 1]
        out["year"] = max(cands) if cands else 1980 + idx
    return out


@lru_cache(maxsize=1)
def _registry() -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if config.METADATA_CSV.exists():
        with open(config.METADATA_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for key in (r.get("vin"), r.get("registration_number")):
                    if key:
                        rows[key.strip().upper().replace(" ", "")] = r
    return rows


@lru_cache(maxsize=512)
def _nhtsa(vin: str) -> dict:
    url = f"https://vpic.nhtsa.dot.gov/api/vehicles/DecodeVinValues/{vin}?format=json"
    try:
        r = httpx.get(url, timeout=6)
        r.raise_for_status()
        d = r.json()["Results"][0]
        out = {"make": d.get("Make") or None, "model": d.get("Model") or None,
               "body_class": d.get("BodyClass") or None, "fuel_type": d.get("FuelTypePrimary") or None}
        if d.get("ModelYear"):
            out["year"] = int(d["ModelYear"])
        return {k: v for k, v in out.items() if v}
    except Exception as e:
        log.info("NHTSA lookup unavailable: %s", e)
        return {}


def resolve_metadata(vin: str | None = None, registration_number: str | None = None,
                     supplied: dict | None = None) -> VehicleMetadata:
    supplied = {k: v for k, v in (supplied or {}).items() if v not in (None, "")}
    vin = (vin or supplied.get("vin") or "").strip().upper() or None
    reg = (registration_number or supplied.get("registration_number") or "").strip().upper().replace(" ", "") or None
    merged: dict = {}
    sources: list[str] = []
    warnings: list[str] = []

    if vin:
        off = decode_vin_offline(vin)
        warnings += off.pop("warnings", [])
        merged.update({k: v for k, v in off.items() if v is not None})
        sources.append("vin-decoder-offline")
        if off.get("vin_valid") and config.ENABLE_NHTSA_LOOKUP:
            n = _nhtsa(vin)
            if n:
                merged.update(n)
                sources.append("nhtsa-vpic")

    reg_row = _registry().get(vin or "") or _registry().get(reg or "")
    if reg_row:
        clean = {k: v for k, v in reg_row.items() if v not in (None, "")}
        for k in ("year", "odometer_km"):
            if k in clean:
                clean[k] = int(clean[k])
        merged.update(clean)
        sources.append(f"registry:{config.METADATA_CSV.name}")

    if supplied:
        for k in ("year", "odometer_km"):
            if k in supplied:
                try:
                    supplied[k] = int(supplied[k])
                except (TypeError, ValueError):
                    supplied.pop(k)
        merged.update(supplied)
        sources.append("request")
    if reg:
        merged.setdefault("registration_number", reg)
    merged["vehicle_type"] = merged.get("vehicle_type") or body_to_vehicle_type(merged.get("body_class"))
    if not sources:
        warnings.append("No VIN, registration number or metadata supplied.")
    allowed = set(VehicleMetadata.model_fields)
    return VehicleMetadata(**{k: v for k, v in merged.items() if k in allowed},
                           source=sources, warnings=warnings)
