import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app import build_customer_features, load_model


class BuildCustomerFeaturesTests(unittest.TestCase):
    def test_builds_features_for_smoker_using_notebook_categories(self):
        features = build_customer_features(
            age=30,
            sex="female",
            bmi=30.0,
            children=2,
            smoker="yes",
            region="northwest",
        )

        self.assertEqual(
            list(features.columns),
            [
                "age",
                "sex",
                "bmi",
                "children",
                "region",
                "age_group",
                "bmi_category",
                "smoker_flag",
                "smoker_obese",
                "smoker_age",
                "smoker_bmi",
            ],
        )
        self.assertEqual(features.loc[0, "age_group"], "30-39")
        self.assertEqual(features.loc[0, "bmi_category"], "Overweight")
        self.assertEqual(features.loc[0, "smoker_flag"], 1)
        self.assertEqual(features.loc[0, "smoker_obese"], 1)
        self.assertEqual(features.loc[0, "smoker_age"], 30)
        self.assertEqual(features.loc[0, "smoker_bmi"], 30.0)

    def test_non_smoker_interaction_features_are_zero(self):
        features = build_customer_features(
            age=29,
            sex="male",
            bmi=18.5,
            children=0,
            smoker="no",
            region="southeast",
        )

        self.assertEqual(features.loc[0, "age_group"], "18-29")
        self.assertEqual(features.loc[0, "bmi_category"], "Underweight")
        self.assertEqual(features.loc[0, "smoker_flag"], 0)
        self.assertEqual(features.loc[0, "smoker_obese"], 0)
        self.assertEqual(features.loc[0, "smoker_age"], 0)
        self.assertEqual(features.loc[0, "smoker_bmi"], 0.0)

    def test_rejects_age_outside_model_feature_categories(self):
        with self.assertRaisesRegex(ValueError, "Age must be between 18 and 64"):
            build_customer_features(
                age=65,
                sex="female",
                bmi=25.0,
                children=0,
                smoker="no",
                region="northeast",
            )


class ModelPersistenceTests(unittest.TestCase):
    def test_saved_pipeline_reloads_with_identical_prediction(self):
        customers = pd.concat(
            [
                build_customer_features(25, "female", 22.0, 0, "no", "northeast"),
                build_customer_features(42, "male", 31.0, 2, "yes", "southwest"),
                build_customer_features(55, "female", 27.5, 1, "no", "northwest"),
                build_customer_features(36, "male", 35.0, 3, "yes", "southeast"),
            ],
            ignore_index=True,
        )
        targets = np.array([3000.0, 18000.0, 7000.0, 22000.0])
        numeric_features = [
            "age",
            "bmi",
            "children",
            "smoker_flag",
            "smoker_obese",
            "smoker_age",
            "smoker_bmi",
        ]
        categorical_features = ["sex", "region", "age_group", "bmi_category"]
        model = Pipeline(
            [
                (
                    "preprocessor",
                    ColumnTransformer(
                        [
                            ("numeric", StandardScaler(), numeric_features),
                            (
                                "categorical",
                                OneHotEncoder(
                                    drop="first", handle_unknown="ignore"
                                ),
                                categorical_features,
                            ),
                        ]
                    ),
                ),
                ("regressor", Ridge()),
            ]
        ).fit(customers, targets)

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "insurance_cost_model.joblib"
            joblib.dump(model, model_path)
            reloaded_model = load_model(model_path)

        np.testing.assert_allclose(
            reloaded_model.predict(customers),
            model.predict(customers),
        )


if __name__ == "__main__":
    unittest.main()
