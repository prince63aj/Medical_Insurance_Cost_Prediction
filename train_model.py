from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from app import DATA_PATH, MODEL_PATH, build_customer_features, conformal_interval_radius


def train_prediction_bundle(data_path: Path = DATA_PATH) -> dict:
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

    data = data.drop_duplicates().reset_index(drop=True)
    if data[list(required_columns)].isnull().any().any():
        raise ValueError("Dataset contains missing values required for training.")
    for column in ("sex", "smoker", "region"):
        data[column] = data[column].str.strip().str.lower()

    features = pd.concat(
        [
            build_customer_features(
                age=int(row.age),
                sex=row.sex,
                bmi=float(row.bmi),
                children=int(row.children),
                smoker=row.smoker,
                region=row.region,
            )
            for row in data.itertuples(index=False)
        ],
        ignore_index=True,
    )
    targets = data["charges"].reset_index(drop=True)

    X_development, _, y_development, _ = train_test_split(
        features, targets, test_size=0.2, random_state=42
    )
    X_train, X_calibration, y_train, y_calibration = train_test_split(
        X_development, y_development, test_size=0.2, random_state=42
    )
    bmi_training_range = (
        float(X_train["bmi"].min()),
        float(X_train["bmi"].max()),
    )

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
    estimator = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", SVR()),
        ]
    )
    search = GridSearchCV(
        estimator,
        param_grid={
            "model__C": [100, 1000, 10000],
            "model__epsilon": [100, 500, 1000],
        },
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
