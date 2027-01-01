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

from app import (
    build_customer_features,
    conformal_interval_radius,
    load_model,
    load_or_train_model,
)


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
        self.assertEqual(features.loc[0, "bmi_category"], "Obese")
        self.assertEqual(features.loc[0, "smoker_flag"], 1)
        self.assertEqual(features.loc[0, "smoker_obese"], 1)
        self.assertEqual(features.loc[0, "smoker_age"], 30)
        self.assertEqual(features.loc[0, "smoker_bmi"], 30.0)

    def test_bmi_cutoffs_match_batch_features(self):
        from app import add_customer_features

        values = [18.49, 18.5, 24.99, 25, 29.99, 30]
        labels = ["Underweight", "Normal", "Normal", "Overweight", "Overweight", "Obese"]
        rows = pd.DataFrame({"age": 30, "bmi": values, "smoker": "yes"})
        batch = add_customer_features(rows)
        self.assertEqual(batch["bmi_category"].tolist(), labels)
        for bmi, label in zip(values, labels):
            with self.subTest(bmi=bmi):
                row = build_customer_features(30, "male", bmi, 0, "yes", "northwest")
                self.assertEqual(row.at[0, "bmi_category"], label)
                self.assertEqual(row.at[0, "smoker_obese"], int(label == "Obese"))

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
        self.assertEqual(features.loc[0, "bmi_category"], "Normal")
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

    def test_retains_valid_bmi_instead_of_global_capping(self):
        features = build_customer_features(
            age=40,
            sex="male",
            bmi=70.0,
            children=0,
            smoker="yes",
            region="northeast",
        )

        self.assertEqual(features.loc[0, "bmi"], 70.0)
        self.assertEqual(features.loc[0, "bmi_category"], "Obese")
        self.assertEqual(features.loc[0, "smoker_bmi"], 70.0)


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
        bundle = {
            "model": model,
            "interval_radius": 1234.5,
            "interval_coverage": 0.9,
            "bmi_training_range": (16.0, 52.0),
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "insurance_cost_model.joblib"
            joblib.dump(bundle, model_path)
            reloaded_bundle = load_model(model_path)

        np.testing.assert_allclose(
            reloaded_bundle["model"].predict(customers),
            model.predict(customers),
        )
        self.assertEqual(reloaded_bundle["interval_radius"], 1234.5)
        self.assertEqual(reloaded_bundle["interval_coverage"], 0.9)


class TrainingBundleTests(unittest.TestCase):
    def test_trains_and_saves_bundle_when_artifact_is_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "insurance_cost_model.joblib"
            bundle = load_or_train_model(model_path=model_path)

            self.assertTrue(model_path.is_file())
            self.assertEqual(bundle["interval_coverage"], 0.9)
            self.assertGreater(bundle["interval_radius"], 0)
            self.assertLess(
                bundle["bmi_training_range"][0],
                bundle["bmi_training_range"][1],
            )
            sample = build_customer_features(
                35, "female", 26.0, 1, "no", "northeast"
            )
            self.assertTrue(np.isfinite(bundle["model"].predict(sample)[0]))


class ConformalIntervalTests(unittest.TestCase):
    def test_uses_finite_sample_conformal_order_statistic(self):
        radius = conformal_interval_radius(
            y_true=[1, 2, 3, 4],
            y_pred=[0, 0, 0, 0],
            coverage=0.5,
        )

        self.assertEqual(radius, 3.0)

    def test_returns_infinite_radius_when_sample_cannot_support_coverage(self):
        radius = conformal_interval_radius(
            y_true=[1, 2],
            y_pred=[0, 0],
            coverage=0.95,
        )

        self.assertTrue(np.isinf(radius))


if __name__ == "__main__":
    unittest.main()
