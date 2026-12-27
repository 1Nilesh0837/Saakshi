"""Track 1C: Local mock RC Details FastAPI service + swappable HTTP/mock client.

Uses fictitious synthetic records only — never calls real government portals or scrapes.
Swap to an authorised provider later by setting SAAKSHI_RC_API_MODE=http,
SAAKSHI_RC_API_URL, and SAAKSHI_RC_API_KEY in .env (never in code).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from saakshi.plates import clean_plate_text

# Fictitious demo records only (no real owner names, chassis, or engine numbers).
MOCK_RECORDS: dict[str, dict[str, Any]] = {
    "KA05MN1234": {
        "rc_number": "KA05MN1234",
        "registration_date": "2019-04-11",
        "rc_status": "ACTIVE",
        "owner_name": "R***** K****",
        "owner_serial": 1,
        "maker": "MARUTI SUZUKI INDIA LTD",
        "maker_model": "SWIFT VXI",
        "vehicle_class": "Motor Car (LMV)",
        "fuel_type": "PETROL",
        "norms_type": "BHARAT STAGE IV",
        "chassis_number": "MA3DEMO0000012345",
        "engine_number": "K12DEMO0005678",
        "financer": "NONE",
        "insurance_upto": "2027-08-18",
        "fitness_upto": "2034-04-10",
        "pucc_upto": "2027-05-30",
        "blacklist_status": False,
        "registered_at": "BANGALORE (SOUTH), KARNATAKA",
    },
    "MH12DE1433": {
        "rc_number": "MH12DE1433",
        "registration_date": "2018-03-15",
        "rc_status": "ACTIVE",
        "owner_name": "S**** D***",
        "owner_serial": 3,
        "maker": "HYUNDAI MOTOR INDIA LTD",
        "maker_model": "I20 ASTA",
        "vehicle_class": "Motor Car (LMV)",
        "fuel_type": "PETROL",
        "norms_type": "BHARAT STAGE IV",
        "chassis_number": "MALDEMO0000099111",
        "engine_number": "G4LDEMO0004321",
        "financer": "DEMO BANK LTD",
        "insurance_upto": "2026-01-18",
        "fitness_upto": "2033-03-14",
        "pucc_upto": "2026-06-30",
        "blacklist_status": False,
        "registered_at": "PUNE, MAHARASHTRA",
    },
    "DL01AB9999": {
        "rc_number": "DL01AB9999",
        "registration_date": "2015-07-22",
        "rc_status": "SUSPENDED",
        "owner_name": "A**** V****",
        "owner_serial": 2,
        "maker": "HONDA CARS INDIA LTD",
        "maker_model": "CITY VX",
        "vehicle_class": "Motor Car (LMV)",
        "fuel_type": "DIESEL",
        "norms_type": "BHARAT STAGE IV",
        "chassis_number": "MAKDEMO0000055555",
        "engine_number": "N15DEMO0008888",
        "financer": "NONE",
        "insurance_upto": "2025-11-10",
        "fitness_upto": "2030-07-21",
        "pucc_upto": "2025-12-01",
        "blacklist_status": True,
        "registered_at": "DELHI CENTRAL",
    },
    "22BH1234AA": {
        "rc_number": "22BH1234AA",
        "registration_date": "2022-09-05",
        "rc_status": "ACTIVE",
        "owner_name": "P**** S****",
        "owner_serial": 1,
        "maker": "TATA MOTORS LTD",
        "maker_model": "NEXON EV MAX",
        "vehicle_class": "Motor Car (LMV)",
        "fuel_type": "PURE EV",
        "norms_type": "BHARAT STAGE VI",
        "chassis_number": "MATDEMO0000077777",
        "engine_number": "EVDEMO00001122",
        "financer": "NONE",
        "insurance_upto": "2027-09-04",
        "fitness_upto": "2037-09-04",
        "pucc_upto": None,
        "blacklist_status": False,
        "registered_at": "BHARAT SERIES",
    },
    # Partial record simulates real-world provider omitting fields.
    "TN09CD5678": {
        "rc_number": "TN09CD5678",
        "registration_date": "2020-02-10",
        "rc_status": "ACTIVE",
        "owner_name": "K**** M****",
        "owner_serial": 1,
        "maker": "TVS MOTOR COMPANY",
        "maker_model": "JUPITER",
        "vehicle_class": "M-Cycle/Scooter",
        "fuel_type": "PETROL",
        "norms_type": "BHARAT STAGE VI",
        "chassis_number": "MD6DEMO0000022222",
        "engine_number": None,
        "financer": "NONE",
        "insurance_upto": "2027-02-09",
        "fitness_upto": "2035-02-09",
        "pucc_upto": None,
        "blacklist_status": False,
        "registered_at": "CHENNAI WEST, TAMIL NADU",
    },
}

app = FastAPI(title="Saakshi Mock RC Details API", version="0.1.0")


class RcLookupRequest(BaseModel):
    rc_number: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "mode": "mock_synthetic_only"}


@app.post("/rc/details")
def rc_details(req: RcLookupRequest) -> dict[str, Any]:
    norm = clean_plate_text(req.rc_number)
    if norm == "RJ14TT5555":
        raise HTTPException(status_code=503, detail="Simulated registry outage.")
    rec = MOCK_RECORDS.get(norm)
    if rec is None:
        raise HTTPException(status_code=404, detail="Record not found in mock registry.")
    return rec


@dataclass(frozen=True)
class RegistryLookupResult:
    status: str  # "OK", "NOT_FOUND", "TIMEOUT", "ERROR", "SKIPPED"
    record: dict[str, Any] | None
    from_cache: bool = False
    error: str | None = None


class RegistryClient:
    """Swappable RC Details API client with caching, timeouts, and graceful failure handling."""

    def __init__(
        self,
        mode: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self.mode = (mode or os.getenv("SAAKSHI_RC_API_MODE", "mock")).lower()
        self.base_url = (base_url or os.getenv("SAAKSHI_RC_API_URL", "")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("SAAKSHI_RC_API_KEY", "")
        self.timeout_s = timeout_s
        self._cache: dict[str, RegistryLookupResult] = {}

    def lookup(self, rc_number: str | None) -> RegistryLookupResult:
        norm = clean_plate_text(rc_number)
        if not norm:
            return RegistryLookupResult("SKIPPED", None, False, "No valid registration number to query.")
        if norm in self._cache:
            cached = self._cache[norm]
            return RegistryLookupResult(cached.status, cached.record, True, cached.error)

        if self.mode == "mock":
            if norm == "RJ14TT5555":
                res = RegistryLookupResult("TIMEOUT", None, False, "Simulated provider timeout.")
            elif norm in MOCK_RECORDS:
                res = RegistryLookupResult("OK", dict(MOCK_RECORDS[norm]), False, None)
            else:
                res = RegistryLookupResult("NOT_FOUND", None, False, "Record not found in mock registry.")
        elif self.mode == "http" and self.base_url:
            res = self._lookup_http(norm)
        else:
            res = RegistryLookupResult("ERROR", None, False, "RC API URL not configured for http mode.")

        # Cache OK and NOT_FOUND responses; retry transient TIMEOUT/ERROR on future calls.
        if res.status in ("OK", "NOT_FOUND"):
            self._cache[norm] = res
        return res

    def _lookup_http(self, norm: str) -> RegistryLookupResult:
        from urllib.parse import urlparse
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        host = (urlparse(self.base_url).hostname or "").lower()
        is_local = host in ("127.0.0.1", "localhost", "::1")
        try:
            with httpx.Client(trust_env=not is_local, timeout=self.timeout_s) as client:
                resp = client.post(
                    f"{self.base_url}/rc/details",
                    json={"rc_number": norm},
                    headers=headers,
                )
            if resp.status_code == 404:
                return RegistryLookupResult("NOT_FOUND", None, False, "Record not found.")
            if resp.status_code >= 500:
                return RegistryLookupResult("ERROR", None, False, f"Upstream HTTP {resp.status_code}.")
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                return RegistryLookupResult("ERROR", None, False, "Malformed JSON response.")
            return RegistryLookupResult("OK", data, False, None)
        except httpx.TimeoutException:
            return RegistryLookupResult("TIMEOUT", None, False, "Registry API timed out.")
        except Exception as exc:
            return RegistryLookupResult("ERROR", None, False, type(exc).__name__)
