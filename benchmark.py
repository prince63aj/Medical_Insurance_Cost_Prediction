"""Compare candidates on training rows only. Run with python benchmark.py."""
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.svm import SVR
from xgboost import XGBRegressor

from train_model import SVR_GRID, make_pipeline, training_split


def compare():
    X, _, y, _ = training_split()
    options = dict(random_state=42, n_jobs=1, learning_rate=0.06, n_estimators=120)
    candidates = {
        "SVR": (SVR(), SVR_GRID),
        "XGBoost": (XGBRegressor(**options), {"model__max_depth": [2, 3, 5]}),
        "LightGBM": (LGBMRegressor(**options, verbosity=-1), {"model__num_leaves": [4, 8, 16]}),
        "CatBoost": (
            CatBoostRegressor(random_seed=42, thread_count=1, learning_rate=0.06,
                              iterations=120, verbose=False, allow_writing_files=False),
            {"model__depth": [3, 5, 7]},
        ),
    }
    rows = []
    for name, (model, grid) in candidates.items():
        search = GridSearchCV(
            make_pipeline(model), grid, scoring="neg_mean_squared_error",
            cv=KFold(3, shuffle=True, random_state=17), error_score="raise",
        )
        results = cross_validate(
            search, X, y, cv=KFold(5, shuffle=True, random_state=42),
            scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"],
            error_score="raise",
        )
        for i in range(5):
            rows.append(dict(Model=name, Fold=i+1, MAE=-results["test_neg_mean_absolute_error"][i],
                             RMSE=-results["test_neg_root_mean_squared_error"][i],
                             R2=results["test_r2"][i]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    scores = compare()
    scores.to_csv(Path(__file__).with_name("benchmark.csv"), index=False)
    print(scores.groupby("Model")[["MAE", "RMSE", "R2"]].mean().sort_values("RMSE"))
