"""Exact interventional SHAP over the six original inputs."""
from math import comb

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app import add_customer_features

INPUTS = ["age", "sex", "bmi", "children", "smoker", "region"]


def reference_rows(data):
    development, _ = train_test_split(data.drop_duplicates(), test_size=.2, random_state=42)
    train, _ = train_test_split(development, test_size=.2, random_state=42)
    return train[INPUTS].sample(32, random_state=42)


def explain(model, customer, background):
    # Each bit selects a customer field. Rebuild interactions after mixing raw rows.
    n = len(INPUTS)
    masks = np.arange(2**n)
    mixed = pd.concat([background[INPUTS]] * len(masks), ignore_index=True)
    for i, field in enumerate(INPUTS):
        selected = np.repeat((masks & (1 << i)) != 0, len(background))
        mixed.loc[selected, field] = customer[field]
    features = add_customer_features(mixed).drop(columns=["smoker", "obese"])
    values = model.predict(features).reshape(len(masks), -1).mean(axis=1)
    contributions = {}
    for i, field in enumerate(INPUTS):
        bit = 1 << i
        contributions[field] = sum(
            (values[m | bit] - values[m]) / (n * comb(n - 1, m.bit_count()))
            for m in range(len(masks)) if not m & bit
        )
    return values[0], pd.Series(contributions)
