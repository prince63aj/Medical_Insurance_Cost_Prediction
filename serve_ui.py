"""Run the local React UI with a temporary browser session."""
import os
import secrets
import sys
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import Request, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from api import app, require_key
from app import MODEL_PATH, load_or_train_model

ORIGIN = "http://127.0.0.1:8100"
DIST = Path(__file__).parent / "frontend" / "dist"


def main():
    if not (DIST / "index.html").exists():
        raise SystemExit("Build frontend first. Run npm ci and npm run build inside frontend.")
    if not MODEL_PATH.exists():
        load_or_train_model()
    os.environ.setdefault("INSURANCE_API_KEY", secrets.token_urlsafe(32))
    code = secrets.token_urlsafe(32)
    session = secrets.token_urlsafe(32)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])

    @app.post("/local/session")
    async def start(request: Request):
        nonlocal code
        supplied = request.headers.get("X-Launch-Code", "").encode()
        if code is None or request.headers.get("origin") != ORIGIN or not secrets.compare_digest(
                supplied, code.encode()):
            return Response(status_code=401)
        code = None
        response = Response(status_code=204)
        response.set_cookie("chargescope", session, httponly=True, samesite="strict", path="/v1")
        return response

    async def authorize(request: Request):
        if (request.url.path in {"/v1/predict", "/v1/report", "/v1/analytics"}
                and request.headers.get("sec-fetch-site") == "same-origin"
                and request.headers.get("X-ChargeScope") == "browser"
                and secrets.compare_digest(request.cookies.get("chargescope", "").encode(), session.encode())):
            return
        await require_key(request, request.headers.get("X-API-Key"))

    app.dependency_overrides[require_key] = authorize
    app.mount("/", StaticFiles(directory=DIST, html=True))
    class LocalServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                url = f"{ORIGIN}/#login={code}"
                print("Open this one-time link in your browser:", url, flush=True)
                if "--open" in sys.argv:
                    webbrowser.open(url)

    LocalServer(uvicorn.Config(app, host="127.0.0.1", port=8100, access_log=False)).run()


if __name__ == "__main__":
    main()
