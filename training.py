"""Train candidate models. Use rebuild.py to regenerate the complete project."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)
from engine import FEATURES, NUMERIC, CATEGORIES, ADDONS, validate, scores


def synthetic(n=1800, seed=39):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {c: rng.choice(options[:2], n) for c, options in CATEGORIES.items()}
    )
    d["customerID"] = [f"SIM-{seed}-{i:04}" for i in range(n)]
    d["SeniorCitizen"] = rng.binomial(1, 0.17, n)
    d["tenure"] = rng.integers(1, 73, n)
    d.loc[d.PhoneService == "No", "MultipleLines"] = "No phone service"
    d["InternetService"] = rng.choice(
        CATEGORIES["InternetService"], n, p=[0.36, 0.45, 0.19]
    )
    d.loc[d.InternetService == "No", ADDONS] = "No internet service"
    d["Contract"] = rng.choice(CATEGORIES["Contract"], n, p=[0.56, 0.22, 0.22])
    d["PaymentMethod"] = rng.choice(CATEGORIES["PaymentMethod"], n)
    d["MonthlyCharges"] = (
        rng.uniform(17, 28, n)
        + d.InternetService.map({"DSL": 25, "Fiber optic": 45, "No": 0})
        + 5 * d[ADDONS].eq("Yes").sum(axis=1)
    ).round(2)
    d["TotalCharges"] = (d.MonthlyCharges * d.tenure * rng.uniform(0.9, 1.1, n)).round(
        2
    )
    z = (
        -2.1
        - 0.038 * d.tenure
        + 1.6 * d.Contract.eq("Month-to-month")
        + 0.016 * d.MonthlyCharges
        + 0.6 * d.TechSupport.eq("No")
    )
    d["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No")
    return d[["customerID", *FEATURES, "Churn"]]


def train(raw):
    if "Churn" not in raw:
        raise ValueError("Training data must include Churn.")
    if "customerID" in raw:
        ids = raw.customerID.astype("string").str.strip()
        if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
            raise ValueError("Use a unique ID for every customer.")
    x = validate(raw)
    y = (
        raw.Churn.astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0, "1": 1, "0": 0})
        .reset_index(drop=True)
    )
    if y.isna().any() or y.nunique() != 2 or y.value_counts().min() < 25:
        raise ValueError("Provide 25+ samples of each Churn class (Yes/No or 1/0).")
    a, b = train_test_split(x.index, test_size=0.2, random_state=42, stratify=y)
    fit, val = train_test_split(a, test_size=0.25, random_state=42, stratify=y.loc[a])
    candidates = []
    for name, model in [
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=140,
                max_depth=3,
                learning_rate=0.055,
                reg_lambda=2,
                n_jobs=2,
                random_state=42,
            ),
        ),
        ("Logistic regression", LogisticRegression(max_iter=1200)),
        (
            "Random forest",
            RandomForestClassifier(
                n_estimators=120, min_samples_leaf=5, random_state=42
            ),
        ),
    ]:
        prep = ColumnTransformer(
            [
                ("num", StandardScaler(), NUMERIC),
                ("cat", OneHotEncoder(handle_unknown="ignore"), list(CATEGORIES)),
            ]
        )
        pipe = make_pipeline(prep, model).fit(x.loc[fit], y.loc[fit])
        pred = pipe.predict_proba(x.loc[val])[:, 1]
        candidates.append(
            (float(average_precision_score(y.loc[val], pred)), name, pipe, pred)
        )
    _, name, pipe, pred = max(candidates, key=lambda v: v[0])
    curve = [
        {
            "Threshold": i / 100,
            "F1": float(f1_score(y.loc[val], pred >= i / 100, zero_division=0)),
            "Recall": float(recall_score(y.loc[val], pred >= i / 100, zero_division=0)),
            "Precision": float(
                precision_score(y.loc[val], pred >= i / 100, zero_division=0)
            ),
        }
        for i in range(1, 100)
    ]
    cutoff = max(curve, key=lambda c: c["F1"])["Threshold"]
    bundle = dict(model=pipe, features=FEATURES, threshold=cutoff)
    p = scores(bundle, x.loc[b])
    truth = y.loc[b]
    flags = p >= cutoff
    bundle["evaluation"] = dict(
        name=name,
        rows=[len(fit), len(val), len(b)],
        curve=curve,
        comparison={n: ap for ap, n, *_ in candidates},
        matrix=confusion_matrix(truth, flags, labels=[0, 1]).tolist(),
        metrics={
            "Precision": precision_score(truth, flags, zero_division=0),
            "Recall": recall_score(truth, flags, zero_division=0),
            "F1": f1_score(truth, flags, zero_division=0),
            "ROC AUC": roc_auc_score(truth, p),
        },
    )
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    args = parser.parse_args()
    bundle = train(pd.read_csv(args.csv, dtype={"customerID": str}))
    target = Path(__file__).parent / "models" / "experiment.pkl"
    target.parent.mkdir(exist_ok=True)
    with target.open("xb") as f:
        joblib.dump(bundle, f)
    print(
        target,
        bundle["evaluation"]["name"],
        bundle["threshold"],
        bundle["evaluation"]["metrics"],
    )
