from io import BytesIO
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

    customer = pd.DataFrame([{
        "age": age, "sex": sex, "bmi": bmi, "children": children,
        "smoker": smoker, "region": region,
    }])
    return add_customer_features(customer).drop(columns=["smoker", "obese"])


def add_customer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add the same derived columns to validated customer rows in every workflow."""
    features = data.copy()
    features["age_group"] = pd.cut(
        features["age"], bins=[17, 29, 39, 49, 64],
        labels=["18-29", "30-39", "40-49", "50-64"],
    )
    features["bmi_category"] = pd.cut(
        features["bmi"], bins=[0, 18.5, 25, 30, np.inf], right=False,
        labels=["Underweight", "Normal", "Overweight", "Obese"],
    )
    smoker = features["smoker"].eq("yes").astype(int)
    features["smoker_flag"] = smoker
    features["obese"] = features["bmi_category"].eq("Obese").astype(int)
    features["smoker_obese"] = smoker * features["obese"]
    features["smoker_age"] = smoker * features["age"]
    features["smoker_bmi"] = smoker * features["bmi"]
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


def load_model(model_path: Path | BytesIO = MODEL_PATH):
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


def predict_charges(bundle, person):
    value = float(bundle["model"].predict(build_customer_features(**person))[0])
    if not np.isfinite(value):
        raise ValueError("Model returned a non-finite prediction.")
    radius = bundle["interval_radius"]
    low, high = bundle["bmi_training_range"]
    return {
        "estimate_usd": value,
        "lower_usd": max(0.0, value - radius),
        "upper_usd": value + radius,
        "coverage_target": bundle["interval_coverage"],
        "bmi_extrapolation": not low <= person["bmi"] <= high,
    }


def main():
    import streamlit as st

    import plotly.express as px
    from report import prediction_pdf
    from explain import explain, reference_rows

    st.set_page_config(page_title="Insurance charges", layout="wide")
    st.title("Medical insurance charges")
    st.caption("Educational estimates in USD from historical data. These are not insurance quotes.")
    try:
        bundle = load_or_train_model()
        data = pd.read_csv(DATA_PATH).drop_duplicates()
    except (ValueError, OSError) as error:
        st.error(str(error))
        st.stop()

    def profile(key, defaults):
        return dict(
            age=st.number_input("Age", 18, 64, defaults["age"], key=key+"age"),
            bmi=st.number_input("BMI", 10., 70., defaults["bmi"], .1, key=key+"bmi"),
            children=st.number_input("Children", 0, 5, defaults["children"], key=key+"children"),
            **{field: st.selectbox(label, choices, index=choices.index(defaults[field]),
                                   key=key+field, format_func=str.title)
               for field, label, choices in [
                   ("sex", "Sex", SEX_VALUES), ("smoker", "Smoking status", SMOKER_VALUES),
                   ("region", "Region", REGION_VALUES)]},
        )

    def estimate(person, label, prior=None):
        result = predict_charges(bundle, person)
        value = result["estimate_usd"]
        delta = None if prior is None else f"{value-prior:+,.2f} USD vs current"
        st.metric(label, f"${value:,.2f}", delta, delta_color="inverse", border=True)
        st.caption(f'{bundle["interval_coverage"]:.0%} prediction interval  ?  '
                   f'USD {result["lower_usd"]:,.0f} to {result["upper_usd"]:,.0f}')
        low, high = bundle["bmi_training_range"]
        if result["bmi_extrapolation"]:
            st.warning(f"BMI is outside the training range ({low:.2f} to {high:.2f}). "
                       "This estimate may be less reliable.")
        return value

    with st.sidebar:
        st.header("Current profile")
        person = profile("base", dict(age=35, bmi=26., children=1, sex="female",
                                      smoker="no", region="northeast"))
        st.caption("Change any field to refresh the estimate.")
    prediction, scenario, analytics, comparison = st.tabs(
        ["Estimate", "Compare profiles", "Explore data", "Model comparison"])
    teal, orange = "#087F82", "#D56A34"
    with prediction:
        value = estimate(person, "Estimated charges")
        st.caption("Interval coverage applies across similar cases. Individual charges may fall outside it.")
        st.subheader("What influenced this estimate?")
        baseline, effects = explain(bundle["model"], person, reference_rows(data))
        st.write(f"The average prediction for 32 original reference profiles is USD {baseline:,.2f}. "
                 "Add the six contributions below to reach the current estimate.")
        st.download_button(
            "Download current estimate (PDF)",
            prediction_pdf(person, value, bundle, baseline, effects),
            file_name="insurance-estimate.pdf", mime="application/pdf", on_click="ignore",
        )
        effects = effects.rename(index={"bmi": "BMI", "smoker": "Smoking status"}).sort_values()
        fig = px.bar(x=effects.values, y=effects.index.str.capitalize().str.replace("Bmi", "BMI"),
                     orientation="h", text=effects.values, labels={"x": "Contribution (USD)", "y": ""})
        fig.update_traces(marker_color=[teal if v >= 0 else orange for v in effects],
                          texttemplate="%{text:+,.0f}", textposition="outside", cliponaxis=False)
        fig.update_layout(margin=dict(l=20, r=80, t=15, b=15), height=330)
        st.plotly_chart(fig)
        st.caption("Interventional SHAP values explain model behavior relative to the sample. "
                   "They do not establish cause and effect.")
    with scenario:
        st.subheader("Compare two profiles")
        st.write("Edit the alternative below. The sidebar controls the current profile.")
        if st.button("Copy current profile to alternative") or "initial_alt" not in st.session_state:
            st.session_state["initial_alt"] = person.copy()
            for field in person:
                st.session_state.pop("alt"+field, None)
        left, right = st.columns(2)
        with left:
            current = estimate(person, "Current")
            st.dataframe(pd.DataFrame([person]).T.rename(columns={0: "Current profile"}).astype(str))
        with right:
            result = st.container()
            alternative = profile("alt", st.session_state["initial_alt"])
            with result:
                estimate(alternative, "Alternative", current)
        st.caption("Differences are model predictions for hypothetical profiles.")
    with analytics:
        st.subheader("Observed charges")
        regions = st.multiselect("Regions", REGION_VALUES, default=list(REGION_VALUES))
        subset = data[data.region.isin(regions)]
        if subset.empty:
            st.info("Select a region to view records.")
        else:
            a, b, c = st.columns(3)
            a.metric("Records", f"{len(subset):,}")
            b.metric("Median charges", f"${subset.charges.median():,.0f}")
            c.metric("Smokers", f"{subset.smoker.eq('yes').mean():.1%}")
            axis = st.radio("Compare charges by", ["age", "bmi", "children"], horizontal=True)
            st.plotly_chart(px.scatter(subset, x=axis, y="charges", color="smoker",
                hover_data=["region", "age", "bmi"], opacity=.65,
                labels={"charges":"Charges (USD)", "smoker":"Smoker", "bmi":"BMI",
                        "age":"Age", "children":"Children"},
                color_discrete_map={"no":teal, "yes":orange}))
    with comparison:
        st.subheader("Nested cross-validation")
        st.caption("Five evaluation folds with three tuning folds each. Only training rows "
                   "are used. The app uses the notebook's SVR model.")
        path = DATA_PATH.with_name("benchmark.csv")
        if path.is_file():
            scores = pd.read_csv(path)
            means = scores.groupby("Model")[["RMSE", "MAE", "R2"]].mean().sort_values("RMSE")
            st.dataframe(means.round(3))
            metric = st.radio("Inspect fold results", ["RMSE", "MAE", "R2"], horizontal=True)
            st.plotly_chart(px.box(scores, x="Model", y=metric, points="all",
                                   hover_data=["Fold"], color_discrete_sequence=[teal]))
            st.caption("Lower RMSE and MAE are better. Higher R? is better. "
                       "Each point represents one validation fold.")
        else:
            st.info("Run python benchmark.py to generate comparison results.")


if __name__ == "__main__":
    main()
