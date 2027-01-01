import os
import secrets
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app
from app import load_or_train_model
from monitoring import Monitor, WINDOW


class MonitoringTests(unittest.TestCase):
    def test_windows(self):
        row = dict(age=35, sex="male", bmi=30, children=1, smoker="no", region="northwest")
        monitor = Monitor({"smoker": {"no": 100}})
        for _ in range(WINDOW):
            monitor.record(200, 10, (row, 5000))
        self.assertFalse(monitor.snapshot()["windows"][0]["alerts"])
        for _ in range(WINDOW):
            monitor.record(200, 20, (dict(row, smoker="yes"), 40000))
        snapshot = monitor.snapshot()
        self.assertEqual(snapshot["mean_latency_ms"], 15)
        self.assertEqual(snapshot["windows"][1]["alerts"], ["smoker"])
        self.assertEqual(snapshot["windows"][1]["total_variation"]["smoker"], 1)
        self.assertEqual(snapshot["windows"][1]["counts"]["bmi"], {">=30": WINDOW})
        self.assertEqual(snapshot["pending_successes"], 0)
        self.assertEqual(Monitor(None).snapshot()["drift_status"], "missing_reference")

    def test_endpoint(self):
        load_or_train_model()
        key = secrets.token_urlsafe(32)
        headers = {"X-API-Key": key}
        row = dict(age=35, sex="male", bmi=30, children=1, smoker="no", region="northwest")
        with patch.dict(os.environ, INSURANCE_API_KEY=key, INSURANCE_DATABASE_URL=""):
            with TestClient(app) as client:
                self.assertEqual(client.get("/v1/monitoring").status_code, 401)
                client.post("/v1/predict", json=row)
                client.post("/v1/predict", json={}, headers=headers)
                client.post("/v1/predict", json=row, headers=headers)
                response = client.get("/v1/monitoring", headers=headers)
                self.assertEqual(response.headers["cache-control"], "no-store")
                result = response.json()
                self.assertEqual(result["statuses"], {"200": 1, "401": 1, "422": 1})
                self.assertEqual(result["pending_successes"], 1)
                self.assertEqual(result["windows"], [])
                self.assertNotIn(key, response.text)
