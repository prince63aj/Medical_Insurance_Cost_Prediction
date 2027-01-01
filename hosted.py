"""Single-process HTTPS-hosted dashboard. Run behind the Render TLS proxy."""
import os
from pathlib import Path

from fastapi import Request
from fastapi.staticfiles import StaticFiles

from api import app, require_key

browser_routes = {"/v1/predict", "/v1/report", "/v1/analytics"}


@app.middleware("http")
async def dashboard_access(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


async def authorize(request: Request):
    if (request.url.path in browser_routes
            and request.headers.get("sec-fetch-site") == "same-origin"
            and request.headers.get("X-ChargeScope") == "browser"
            and "X-API-Key" not in request.headers):
        # These three routes are public. Browser headers are not credentials.
        request.state.public_dashboard = True
        return
    await require_key(request, request.headers.get("X-API-Key"))


app.dependency_overrides[require_key] = authorize
app.mount("/", StaticFiles(directory=Path(__file__).parent / "frontend" / ("dist-hosted" if os.getenv("HOSTED_PREVIEW") == "1" else "dist"), html=True))
