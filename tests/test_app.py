import unittest

from app import build_customer_features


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


if __name__ == "__main__":
    unittest.main()
