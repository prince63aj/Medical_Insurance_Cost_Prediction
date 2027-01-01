import os
import secrets
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app
from app import build_customer_features, load_or_train_model


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_or_train_model()
        cls.key = secrets.token_urlsafe(32)
        cls.enterClassContext(patch.dict(os.environ, INSURANCE_API_KEY=cls.key, INSURANCE_DATABASE_URL=""))
        cls.client = cls.enterClassContext(TestClient(app, headers={"X-API-Key": cls.key}))
        cls.profile = dict(age=35, sex="female", bmi=26.0, children=1,
                           smoker="no", region="northeast")

    def test_missing_or_invalid_key(self):
        with TestClient(app) as anonymous:
            self.assertEqual(anonymous.get("/health/ready").status_code, 200)
            self.assertEqual(anonymous.get("/health/live").status_code, 200)
            for headers in [{}, {"X-API-Key": "bad-key"}, {"Authorization": self.key}]:
                response = anonymous.post("/v1/predict", json=self.profile, headers=headers)
                self.assertEqual(response.status_code, 401)
                self.assertNotIn(self.key, response.text)
                self.assertNotIn("bad-key", response.text)
            schema = anonymous.get("/openapi.json").json()
            self.assertTrue(schema["paths"]["/v1/predict"]["post"]["security"])

    def test_startup_requires_key(self):
        for key in ["", "short", " " * 40]:
            with patch.dict(os.environ, INSURANCE_API_KEY=key):
                with self.assertRaisesRegex(RuntimeError, "INSURANCE_API_KEY"):
                    with TestClient(app):
                        pass

    def test_react_data(self):
        result = self.client.post("/v1/predict?details=true", json=self.profile).json()
        self.assertAlmostEqual(result["baseline"] + sum(result["contributions"].values()),
                               result["estimate_usd"])
        pdf = self.client.post("/v1/report", json=self.profile)
        self.assertTrue(pdf.content.startswith(b"%PDF-"))
        data = self.client.get("/v1/analytics").json()
        self.assertEqual(len(data["scores"]), 20)
        self.assertEqual(sum(row["size"] for row in data["groups"]["age"]), 1337)
        self.assertEqual(self.client.get("/v1/analytics", headers={"X-API-Key":"wrong"}).status_code, 401)

    def test_prediction(self):
        response = self.client.post("/v1/predict", json=self.profile)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        result = response.json()
        self.assertIsNone(result["prediction_id"])
        self.assertEqual(len(result["model_version"]), 64)
        expected = self.bundle["model"].predict(build_customer_features(**self.profile))[0]
        self.assertAlmostEqual(result["estimate_usd"], expected)
        self.assertEqual(result["lower_usd"], max(0, expected-self.bundle["interval_radius"]))
        self.assertEqual(result["upper_usd"], expected+self.bundle["interval_radius"])
        self.assertFalse(result["bmi_extrapolation"])
        extreme = self.client.post("/v1/predict", json=self.profile | {"bmi": 70})
        self.assertTrue(extreme.json()["bmi_extrapolation"])

    def test_invalid_input(self):
        for change in [{"age": 17}, {"age": "35"}, {"children": True}, {"bmi": 71},
                       {"region": "private"}, {"private": "private"}]:
            response = self.client.post("/v1/predict", json=self.profile | change)
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("private", response.text)

    def test_health(self):
        self.assertEqual(self.client.get("/health/ready").status_code, 200)
        with patch("api.probe", side_effect=ValueError):
            self.assertEqual(self.client.get("/health/ready").status_code, 503)
            self.assertEqual(self.client.get("/health/live").status_code, 200)
