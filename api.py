import hashlib
import io
import os
from uuid import UUID
import secrets
from time import perf_counter
from monitoring import Monitor
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.security import APIKeyHeader
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from sqlalchemy.exc import SQLAlchemyError

import pandas as pd
import history
from explain import explain, reference_rows
from report import prediction_pdf
from app import DATA_PATH
from app import MODEL_PATH, load_model, predict_charges


class Profile(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    age: int = Field(ge=18, le=64)
    sex: Literal["female", "male"]
    bmi: float = Field(ge=10, le=70)
    children: int = Field(ge=0, le=5)
    smoker: Literal["yes", "no"]
    region: Literal["northeast", "northwest", "southeast", "southwest"]


class Estimate(BaseModel):
    estimate_usd: float
    lower_usd: float
    upper_usd: float
    coverage_target: float
    bmi_extrapolation: bool
    model_version: str
    prediction_id: UUID | None
    baseline: float | None = None
    contributions: dict[str, float] | None = None


class HistoryEntry(BaseModel):
    prediction_id: UUID
    created_utc: str
    model_version: str
    estimate_usd: float


def probe(bundle):
    predict_charges(bundle, dict(age=35, sex="female", bmi=26.0, children=1,
                                 smoker="no", region="northeast"))


@asynccontextmanager
async def lifespan(app):
    key = os.environ.get("INSURANCE_API_KEY", "")
    if not (len(key) >= 32 and key.isascii() and key.isprintable() and " " not in key):
        raise RuntimeError("Set INSURANCE_API_KEY to at least 32 visible ASCII characters without spaces.")
    app.state.api_key = key.encode("ascii")
    artifact = MODEL_PATH.read_bytes()
    app.state.model_version = hashlib.sha256(artifact).hexdigest()
    bundle = load_model(io.BytesIO(artifact))
    probe(bundle)
    app.state.bundle = bundle
    app.state.monitor = Monitor(bundle.get('monitoring_reference'))
    url = os.getenv("INSURANCE_DATABASE_URL")
    engine = history.open_history(url) if url else None
    app.state.history = engine
    try:
        yield
    finally:
        if engine is not None:
            engine.dispose()


app = FastAPI(title="Insurance charge estimates", version="1.0", lifespan=lifespan,
              description="Historical estimates in USD. Interval coverage is population-level. "
                          "These estimates are not insurance quotes.")


@app.middleware("http")
async def measure_predictions(request, call_next):
    if request.method != "POST" or request.url.path != "/v1/predict":
        return await call_next(request)
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        request.app.state.monitor.record(status, (perf_counter() - start) * 1000,
                                         getattr(request.state, "sample", None))


@app.exception_handler(RequestValidationError)
async def invalid_profile(request, exc):
    # Avoid reflecting input values or arbitrary user-provided field names.
    fields = sorted({str(part) for error in exc.errors() for part in error["loc"]
                     if part in Profile.model_fields})
    return JSONResponse({"detail": "Invalid request", "fields": fields}, status_code=422,
                        headers={"Cache-Control": "no-store"})


@app.get("/health/live")
def live():
    return {"status": "alive"}


@app.get("/health/ready")
def ready(request: Request):
    try:
        probe(request.app.state.bundle)
        if request.app.state.history is not None:
            history.check_history(request.app.state.history)
    except Exception:
        return JSONResponse({"status": "unavailable"}, status_code=503)
    return {"status": "ready"}


key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_key(request: Request, key: str | None = Depends(key_header)):
    if (not key or len(request.headers.getlist("X-API-Key")) != 1
            or not secrets.compare_digest(key.encode("utf-8"), request.app.state.api_key)):
        raise HTTPException(status_code=401, detail="Missing or invalid API key",
                            headers={"WWW-Authenticate": "APIKey", "Cache-Control": "no-store"})


@app.post("/v1/predict", response_model=Estimate, dependencies=[Depends(require_key)],
          responses={401: {"description": "Missing or invalid API key"}})
def predict(profile: Profile, request: Request, response: Response, details: bool = False):
    response.headers["Cache-Control"] = "no-store"
    state = request.app.state
    result = predict_charges(state.bundle, profile.model_dump())
    if details:
        baseline, contributions = explain(state.bundle["model"], profile.model_dump(),
                                          reference_rows(pd.read_csv(DATA_PATH)))
        result.update(baseline=baseline, contributions=contributions.to_dict())
    prediction_id = None
    if state.history is not None and not getattr(request.state, "public_dashboard", False):
        prediction_id = history.record(state.history, state.model_version, result["estimate_usd"])
    request.state.sample = (profile.model_dump(), result["estimate_usd"])
    return Estimate(**result, prediction_id=prediction_id, model_version=state.model_version)


@app.exception_handler(SQLAlchemyError)
async def database_error(request, exc):
    return JSONResponse({"detail": "History unavailable"}, status_code=503,
                        headers={"Cache-Control": "no-store"})


@app.get("/v1/predictions/{prediction_id}", response_model=HistoryEntry,
         dependencies=[Depends(require_key)])
def get_prediction(prediction_id: UUID, request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    engine = request.app.state.history
    entry = history.lookup(engine, prediction_id) if engine is not None else None
    if entry is None:
        raise HTTPException(status_code=404, detail="Prediction not found",
                            headers={"Cache-Control": "no-store"})
    return entry

@app.get("/v1/monitoring", dependencies=[Depends(require_key)])
def monitoring(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    state = request.app.state
    return {"model_version": state.model_version, **state.monitor.snapshot()}

@app.post("/v1/report", dependencies=[Depends(require_key)])
def report(profile: Profile, request: Request):
    bundle = request.app.state.bundle
    person = profile.model_dump()
    value = predict_charges(bundle, person)["estimate_usd"]
    baseline, effects = explain(bundle["model"], person, reference_rows(pd.read_csv(DATA_PATH)))
    return Response(prediction_pdf(person, value, bundle, baseline, effects),
                    media_type="application/pdf", headers={"Cache-Control": "no-store"})


@app.get("/v1/analytics", dependencies=[Depends(require_key)])
def analytics(response: Response):
    response.headers["Cache-Control"] = "no-store"
    data = pd.read_csv(DATA_PATH).drop_duplicates()
    data["bmi"] = data.bmi.round().astype(int)
    groups = {}
    for field in ["age", "bmi", "children"]:
        groups[field] = (data.groupby(["region", "smoker", field]).charges
                         .agg(["size", "sum"]).reset_index().to_dict("records"))
    scores = pd.read_csv(DATA_PATH.with_name("benchmark.csv"))
    return {"groups": groups, "scores": scores.to_dict("records")}
