"""Train the fraud pipeline and save it.   Run:  python -m src.train"""
import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import load_config


def build_model(name: str, seed: int):
    # Replace these numbers with your best settings from Lab 5
    if name == "xgboost":
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             eval_metric="aucpr", random_state=seed, n_jobs=-1)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                      random_state=seed, n_jobs=-1)
    if name == "logreg":
        return LogisticRegression(max_iter=1000)
    raise ValueError(f"unknown model: {name}")


def take_sample(df: pd.DataFrame, rows, seed: int) -> pd.DataFrame:
    """Stratified sample: keeps the same fraud percentage as the full file."""
    if rows is None or rows >= len(df):
        return df
    sample, _ = train_test_split(df, train_size=rows, stratify=df["Class"], random_state=seed)
    return sample


def main() -> None:
    cfg = load_config()
    seed, features = cfg["seed"], cfg["features"]
    if not cfg["data_path"].exists():
        raise SystemExit(f"Dataset not found: {cfg['data_path']}\nDownload creditcard.csv from Kaggle into data/")

    df = take_sample(pd.read_csv(cfg["data_path"]), cfg["sample_rows"], seed)
    X, y = df[features], df["Class"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], stratify=y, random_state=seed)
    print(f"rows={len(df)}  frauds: train={y_train.sum()}  test={y_test.sum()}")

    # preprocessing and model travel together
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("model", build_model(cfg["model"], seed))])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision")

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= cfg["threshold"]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

    metrics = {
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "cv_pr_auc_mean": float(cv_scores.mean()),
        "cv_pr_auc_std": float(cv_scores.std()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": cfg["model"],
        "features": features,
        "threshold_used_for_metrics": cfg["threshold"],
        "rows": len(df),
        "seed": seed,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "joblib": joblib.__version__},
        "metrics": metrics,
    }

    cfg["model_path"].parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "metadata": metadata}, cfg["model_path"])
    cfg["metrics_path"].write_text(json.dumps(metadata, indent=2))

    # prove the saved file behaves exactly like the model in memory
    reloaded = joblib.load(cfg["model_path"])["pipeline"]
    # atol covers last-digit rounding from parallel Random Forest voting
    assert np.allclose(reloaded.predict_proba(X_test)[:, 1], proba, rtol=0, atol=1e-12), "reload mismatch"

    print(json.dumps(metrics, indent=2))
    print(f"saved {cfg['model_path'].name}; reload gives identical predictions")


if __name__ == "__main__":
    main()
