from math import ceil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path(__file__).with_name("insurance_cost_model.joblib")
DATA_PATH = Path(__file__).with_name("insurance.csv")
SEX_VALUES = ("female", "male")
SMOKER_VALUES = ("no", "yes")
REGION_VALUES = ("northeast", "northwest", "southeast", "southwest")


def build_customer_features(
    age: int,
    sex: str,
    bmi: float,
    children: int,
    smoker: str,
    region: str,
) -> pd.DataFrame:
    if not 18 <= age <= 64:
        raise ValueError("Age must be between 18 and 64.")
    if not 10 <= bmi <= 70:
        raise ValueError("BMI must be between 10 and 70.")
    if not 0 <= children <= 5:
        raise ValueError("Children must be between 0 and 5.")
    if sex not in SEX_VALUES:
        raise ValueError("Choose a supported sex value.")
    if smoker not in SMOKER_VALUES:
        raise ValueError("Choose yes or no for smoking status.")
    if region not in REGION_VALUES:
        raise ValueError("Choose a supported region.")

    smoker_flag = int(smoker == "yes")
    obese = int(bmi >= 30)
    age_group = pd.cut(
        [age],
        bins=[17, 29, 39, 49, 64],
        labels=["18-29", "30-39", "40-49", "50-64"],
    )[0]
    bmi_category = pd.cut(
        [bmi],
        bins=[0, 18.5, 25, 30, 100],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
    )[0]

    features = pd.DataFrame(
        [
            {
                "age": age,
                "sex": sex,
                "bmi": bmi,
                "children": children,
                "region": region,
                "age_group": age_group,
                "bmi_category": bmi_category,
                "smoker_flag": smoker_flag,
                "smoker_obese": smoker_flag * obese,
                "smoker_age": smoker_flag * age,
                "smoker_bmi": smoker_flag * bmi,
            }
        ]
    )
    features["age_group"] = pd.Categorical(
        features["age_group"],
        categories=["18-29", "30-39", "40-49", "50-64"],
        ordered=True,
    )
    features["bmi_category"] = pd.Categorical(
        features["bmi_category"],
        categories=["Underweight", "Normal", "Overweight", "Obese"],
        ordered=True,
    )
    return features


def conformal_interval_radius(y_true, y_pred, coverage: float = 0.9) -> float:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if not 0 < coverage < 1:
        raise ValueError("Coverage must be between 0 and 1.")
    if y_true.size == 0 or y_true.shape != y_pred.shape:
        raise ValueError(
            "Calibration targets and predictions must have equal nonzero lengths."
        )
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Calibration targets and predictions must be finite.")

    scores = np.abs(y_true - y_pred)
    rank = ceil((scores.size + 1) * coverage)
    if rank > scores.size:
        return float("inf")
    return float(np.partition(scores, rank - 1)[rank - 1])


def load_model(model_path: Path = MODEL_PATH):
    bundle = joblib.load(model_path)
    required_keys = {
        "model",
        "interval_radius",
        "interval_coverage",
        "bmi_training_range",
    }
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise ValueError(
            "The saved artifact is outdated. Delete insurance_cost_model.joblib and "
            "restart the app, or run train_model.py to rebuild it."
        )
    if not callable(getattr(bundle["model"], "predict", None)):
        raise ValueError("The saved artifact does not contain a usable prediction model.")
    if not np.isfinite(bundle["interval_radius"]) or bundle["interval_radius"] < 0:
        raise ValueError("The saved prediction interval radius is invalid.")
    if not 0 < bundle["interval_coverage"] < 1:
        raise ValueError("The saved prediction interval coverage is invalid.")
    bmi_range = bundle["bmi_training_range"]
    if (
        not isinstance(bmi_range, (tuple, list))
        or len(bmi_range) != 2
        or not np.isfinite(bmi_range).all()
        or bmi_range[0] >= bmi_range[1]
    ):
        raise ValueError("The saved BMI training range is invalid.")
    return bundle


def load_or_train_model(
    model_path: Path = MODEL_PATH, data_path: Path = DATA_PATH
):
    if model_path.is_file():
        return load_model(model_path)

    from train_model import train_prediction_bundle

    bundle = train_prediction_bundle(data_path)
    joblib.dump(bundle, model_path)
    return load_model(model_path)


def main():
    import streamlit as st

    st.set_page_config(page_title="Insurance Cost Estimate")
    st.title("Medical Insurance Cost Estimate")
    st.write(
        "Enter the details below to get an estimate from the trained regression model."
    )
    st.warning(
        "This is an educational estimate based on a limited dataset, not a quote "
        "or a substitute for advice from an insurance provider."
    )

    try:
        with st.spinner("Loading or training the prediction model..."):
            bundle = load_or_train_model()
    except ValueError as error:
        st.error(str(error))
        st.stop()

    with st.form("customer_details"):
        left, right = st.columns(2)
        with left:
            age = st.number_input("Age", min_value=18, max_value=64, value=30)
            bmi = st.number_input(
                "BMI", min_value=10.0, max_value=70.0, value=25.0, step=0.1
            )
            children = st.number_input(
                "Number of children", min_value=0, max_value=5, value=0
            )
        with right:
            sex = st.selectbox("Sex", SEX_VALUES)
            smoker = st.selectbox("Smoking status", SMOKER_VALUES)
            region = st.selectbox("Region", REGION_VALUES)
        submitted = st.form_submit_button("Estimate insurance charges")

    if submitted:
        bmi_min, bmi_max = bundle["bmi_training_range"]
        if not bmi_min <= bmi <= bmi_max:
            st.warning(
                f"BMI is outside the model-training range "
                f"({bmi_min:.2f}-{bmi_max:.2f}); this prediction is an extrapolation "
                "and may be less reliable."
            )
        customer = build_customer_features(
            age=age,
            sex=sex,
            bmi=bmi,
            children=children,
            smoker=smoker,
            region=region,
        )
        estimate = float(bundle["model"].predict(customer)[0])
        st.metric("Estimated insurance charges", f"${estimate:,.2f}")
        radius = float(bundle["interval_radius"])
        coverage_pct = int(round(float(bundle["interval_coverage"]) * 100))
        st.write(
            f"{coverage_pct}% prediction interval: "
            f"${max(0.0, estimate - radius):,.2f} - "
            f"${estimate + radius:,.2f}"
        )
        st.caption(
            "This split-conformal interval targets marginal coverage on similar data; "
            "it is not a guarantee for an individual or an insurance quote."
        )


if __name__ == "__main__":
    main()
