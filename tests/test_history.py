import hashlib
import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from api import app
from app import MODEL_PATH, load_or_train_model


class HistoryTests(unittest.TestCase):
    def test_history(self):
        load_or_train_model()
        profile = dict(age=35, sex="female", bmi=26.0, children=1,
                       smoker="no", region="northeast")
        with tempfile.TemporaryDirectory() as folder:
            url = os.getenv("TEST_POSTGRES_URL") or "sqlite:///" + (Path(folder)/"history.db").as_posix()
            key = secrets.token_urlsafe(32)
            headers = {"X-API-Key": key}
            with patch.dict(os.environ, INSURANCE_API_KEY=key, INSURANCE_DATABASE_URL=url):
                with TestClient(app) as client:
                    self.assertEqual(client.get("/health/ready").status_code, 200)
                    result = client.post("/v1/predict", json=profile, headers=headers).json()
                    version = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
                    self.assertEqual(result["model_version"], version)
                    path = "/v1/predictions/" + result["prediction_id"]
                    self.assertEqual(client.get(path).status_code, 401)
                    with patch("history.record", side_effect=OperationalError("private", None, None)):
                        failed = client.post("/v1/predict", json=profile, headers=headers)
                        self.assertEqual(failed.status_code, 503)
                        self.assertNotIn("private", failed.text)
                    with patch("history.check_history", side_effect=RuntimeError):
                        self.assertEqual(client.get("/health/ready").status_code, 503)
                with TestClient(app) as client:
                    response = client.get(path, headers=headers)
                    self.assertEqual(response.status_code, 200)
                    row = response.json()
                    self.assertEqual(set(row), {"prediction_id", "created_utc", "estimate_usd", "model_version"})
                    self.assertEqual(row["model_version"], version)
                    self.assertEqual(row["estimate_usd"], round(result["estimate_usd"], 2))
                    self.assertEqual(response.headers["cache-control"], "no-store")
