from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from monitoring import reference
from app import DATA_PATH, MODEL_PATH, build_customer_features, conformal_interval_radius


def read_rows(data_path):
    data = pd.read_csv(data_path)
    required_columns = {
        "age",
        "sex",
        "bmi",
        "children",
        "smoker",
        "region",
        "charges",
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    data = data[sorted(required_columns)].copy()
    for column in ("sex", "smoker", "region"):
        data[column] = data[column].astype("string").str.strip().str.lower()
    for column in ("age", "children", "bmi", "charges"):
        values = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(values).all() or values.isna().any() or (values < 0).any():
            raise ValueError(f"Invalid numeric values in {column}.")
        if column in ("age", "children") and (values % 1 != 0).any():
            raise ValueError(f"{column} must contain integers.")
        data[column] = values
    if data.empty or data.isna().any().any():
        raise ValueError("Expected complete labeled rows.")
    return data.drop_duplicates().reset_index(drop=True)


def features_and_targets(data):
    features = pd.concat([
        build_customer_features(int(r.age), r.sex, float(r.bmi), int(r.children), r.smoker, r.region)
        for r in data.itertuples(index=False)
    ], ignore_index=True)
    return features, data["charges"].reset_index(drop=True)


def split_rows(data_path=DATA_PATH, extra_path=None):
    original = read_rows(data_path)
    development, test = train_test_split(original, test_size=0.2, random_state=42)
    if extra_path is not None:
        extra = read_rows(extra_path)
        if not original.merge(extra).empty:
            raise ValueError("Additional rows overlap the original dataset.")
        development = pd.concat([development, extra], ignore_index=True)
    return development, test


def training_split(data_path: Path = DATA_PATH):
    development, _ = split_rows(data_path)
    return split_calibration(development)


def split_calibration(development):
    features, targets = features_and_targets(development)
    return train_test_split(features, targets, test_size=0.2, random_state=42)


def make_pipeline(regressor):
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
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", regressor),
        ]
    )


SVR_GRID = {
    "model__C": [100, 1000, 10000],
    "model__epsilon": [100, 500, 1000],
}


def train_prediction_bundle(data_path: Path = DATA_PATH) -> dict:
    return fit_bundle(training_split(data_path))


def fit_bundle(split):
    X_train, X_calibration, y_train, y_calibration = split
    bmi_training_range = (
        float(X_train["bmi"].min()),
        float(X_train["bmi"].max()),
    )

    search = GridSearchCV(
        make_pipeline(SVR()),
        param_grid=SVR_GRID,
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring="neg_mean_squared_error",
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    calibration_predictions = model.predict(X_calibration)
    interval_coverage = 0.9

    return {
        "model": model,
        "monitoring_reference": reference(model, X_train),
        "interval_radius": conformal_interval_radius(
            y_calibration.to_numpy(),
            calibration_predictions,
            coverage=interval_coverage,
        ),
        "interval_coverage": interval_coverage,
        "bmi_training_range": bmi_training_range,
    }


def main():
    bundle = train_prediction_bundle()
    joblib.dump(bundle, MODEL_PATH)
    print("Saved trained model bundle to:", MODEL_PATH)


if __name__ == "__main__":
    main()
