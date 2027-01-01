"""Log the saved benchmark locally, without uploading any customer records."""
import os
from pathlib import Path

import pandas as pd


def track(path=Path(__file__).with_name("benchmark.csv")):
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow

    scores = pd.read_csv(path)
    metrics = ["MAE", "RMSE", "R2"]
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Insurance regression")
    with mlflow.start_run(run_name="Nested cross-validation") as parent:
        mlflow.log_params({"outer_folds": 5, "inner_folds": 3, "outer_seed": 42, "inner_seed": 17})
        mlflow.log_artifact(str(path))
        for name, group in scores.groupby("Model"):
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_param("model", name)
                for _, row in group.iterrows():
                    mlflow.log_metrics(row[metrics].astype(float).to_dict(), step=int(row.Fold))
                mlflow.log_metrics(group[metrics].mean().add_prefix("mean_").to_dict())
        return parent.info.run_id


if __name__ == "__main__":
    print("Local run ID", track())
