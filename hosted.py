"""Single-process HTTPS-hosted dashboard. Run behind the Render TLS proxy."""
import base64
import os
import secrets
from pathlib import Path

from fastapi import Request, Response
from fastapi.staticfiles import StaticFiles

from api import app, require_key

password = os.environ.get("DASHBOARD_PASSWORD", "")
if len(password) < 24 or not password.isascii() or not password.isprintable():
    raise RuntimeError("Configure DASHBOARD_PASSWORD with at least 24 printable ASCII characters.")
expected = b"Basic " + base64.b64encode(("viewer:" + password).encode())
browser_routes = {"/v1/predict", "/v1/report", "/v1/analytics"}


@app.middleware("http")
async def dashboard_access(request: Request, call_next):
    path = request.url.path
    if path in {"/health/live", "/health/ready"}:
        return await call_next(request)
    if not path.startswith("/v1/"):
        if not valid_login(request):
            return Response(status_code=401, headers={
                "WWW-Authenticate": 'Basic realm="ChargeScope"',
                "Cache-Control": "no-store",
            })
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def valid_login(request):
    return secrets.compare_digest(request.headers.get("authorization", "").encode(), expected)


async def authorize(request: Request):
    if (request.url.path in browser_routes
            and request.headers.get("sec-fetch-site") == "same-origin"
            and request.headers.get("X-ChargeScope") == "browser"
            and valid_login(request)):
        return
    await require_key(request, request.headers.get("X-API-Key"))


app.dependency_overrides[require_key] = authorize
app.mount("/", StaticFiles(directory=Path(__file__).parent / "frontend" / ("dist-hosted" if os.getenv("HOSTED_PREVIEW") == "1" else "dist"), html=True))
