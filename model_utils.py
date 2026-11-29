import joblib
import pandas as pd

model = joblib.load("satisfaction_model.pkl")
model_columns = joblib.load("model_columns.pkl")

CATEGORICAL_COLS = ["Gender", "Customer Type", "Type of Travel", "Class"]


def encode(raw_input):
    """Turn one passenger's raw values into a row matching model_columns.

    Dummy columns are set directly (e.g. "Class_Economy") instead of using
    pd.get_dummies, which on a single row drops every category with drop_first=True.
    """
    row = dict.fromkeys(model_columns, 0)
    for key, value in raw_input.items():
        if key in CATEGORICAL_COLS:
            dummy = f"{key}_{value}"
            if dummy in row:
                row[dummy] = 1
        elif key in row:
            row[key] = value
    return pd.DataFrame([row], columns=model_columns)


def predict(raw_input):
    """Return (prediction, probability_satisfied) for one passenger."""
    encoded = encode(raw_input)
    prediction = int(model.predict(encoded)[0])
    probability = float(model.predict_proba(encoded)[0][1])
    return prediction, probability
