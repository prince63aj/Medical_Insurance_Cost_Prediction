import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app import DATA_PATH, build_customer_features, load_or_train_model
from explain import explain, reference_rows


class DashboardTests(unittest.TestCase):
    def test_shap_reconstructs_prediction(self):
        model = load_or_train_model()["model"]
        background = reference_rows(pd.read_csv(DATA_PATH))
        person = dict(age=42, bmi=30., children=2, smoker="yes", sex="male", region="southwest")
        base, contributions = explain(model, person, background)
        prediction = model.predict(build_customer_features(**person))[0]
        from report import prediction_pdf

        pdf = prediction_pdf(person, prediction, load_or_train_model(), base, contributions)
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertTrue(pdf.rstrip().endswith(b"%%EOF"))
        self.assertEqual(len(contributions), 6)
        np.testing.assert_allclose(base + contributions.sum(), prediction)

    def test_scenario_and_filters(self):
        app = AppTest.from_file(str(DATA_PATH.with_name("app.py")), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("download_button")), 1)
        original = app.metric[0].value
        app.selectbox(key="altsmoker").select("yes").run()
        self.assertEqual(app.metric[0].value, original)
        self.assertNotEqual(app.metric[2].value, original)
        app.button[0].click().run()
        self.assertEqual(app.metric[2].value, original)
        app.multiselect[0].set_value([]).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.info)
