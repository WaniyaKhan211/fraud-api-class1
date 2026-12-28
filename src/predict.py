"""Prediction code only. The API imports this; it never imports the training code."""
import warnings

import joblib
import pandas as pd
import sklearn


def load_model(path):
    # SECURITY: joblib/pickle can run any code while loading. Load only your own files.
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run: python -m src.train")
    bundle = joblib.load(path)
    trained = bundle["metadata"]["versions"]["scikit-learn"]
    if trained != sklearn.__version__:
        warnings.warn(f"Model trained with scikit-learn {trained}, running {sklearn.__version__}")
    return bundle


def predict_one(bundle, record: dict, threshold: float):
    features = bundle["metadata"]["features"]
    row = pd.DataFrame([record])[features]          # same columns, same order as training
    proba = float(bundle["pipeline"].predict_proba(row)[0, 1])
    return proba, "fraud" if proba >= threshold else "legitimate"


def predict_many(bundle, records: list[dict], threshold: float):
    features = bundle["metadata"]["features"]
    df = pd.DataFrame(records)[features]            # same columns, same order as training
    probas = bundle["pipeline"].predict_proba(df)[:, 1]
    return [
        (float(p), "fraud" if float(p) >= threshold else "legitimate")
        for p in probas
    ]
