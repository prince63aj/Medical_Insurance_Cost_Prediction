from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).with_name("insurance_cost_model.joblib")
SEX_VALUES = ("female", "male")
SMOKER_VALUES = ("no", "yes")
REGION_VALUES = ("northeast", "northwest", "southeast", "southwest")


def build_customer_features(
    age: int, sex: str, bmi: float, children: int, smoker: str, region: str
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

    return pd.DataFrame(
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


def load_model(model_path: Path = MODEL_PATH):
    return joblib.load(model_path)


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

    if not MODEL_PATH.is_file():
        st.error(
            "The trained model file was not found. Run all cells in "
            "Analysis.ipynb first to create insurance_cost_model.joblib."
        )
        st.stop()

    model = load_model()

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
        customer = build_customer_features(
            age=age,
            sex=sex,
            bmi=bmi,
            children=children,
            smoker=smoker,
            region=region,
        )
        estimate = float(model.predict(customer)[0])
        st.metric("Estimated insurance charges", f"${estimate:,.2f}")


if __name__ == "__main__":
    main()
