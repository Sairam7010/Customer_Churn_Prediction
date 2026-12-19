"""Input contract shared by training, single-account and bulk scoring."""

import numpy as np
import pandas as pd

ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
CATEGORIES = {
    "gender": ["Male", "Female"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    **{c: ["Yes", "No", "No internet service"] for c in ADDONS},
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    *ADDONS,
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def validate(raw):
    if raw.empty:
        raise ValueError("CSV has no data rows.")
    missing = [c for c in FEATURES if c not in raw]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df = raw[FEATURES].reset_index(drop=True).copy()

    def check(bad, message):
        if bad.any():
            raise ValueError(f"Data row {int(np.flatnonzero(bad)[0])+1} · {message}")

    for key, options in CATEGORIES.items():
        df[key] = df[key].astype(str).str.strip()
        check(~df[key].isin(options), f"{key} must be one of {', '.join(options)}.")
    for key in NUMERIC:
        x = pd.to_numeric(df[key], errors="coerce").astype(float)
        if key == "TotalCharges":
            blank = df[key].isna() | df[key].astype(str).str.strip().eq("")
            x = x.mask(blank & df.tenure.eq(0), 0)
        check(~np.isfinite(x) | (x < 0), f"Invalid {key}. Use a nonnegative number.")
        if key in ("SeniorCitizen", "tenure"):
            limit = 1 if key == "SeniorCitizen" else 72
            check(
                (x % 1 != 0) | (x > limit),
                f"{key} must be an integer from 0 to {limit}.",
            )
            x = x.astype(int)
        df[key] = x
    check(
        df.PhoneService.eq("No") != df.MultipleLines.eq("No phone service"),
        "Check PhoneService and MultipleLines.",
    )
    for key in ADDONS:
        check(
            df.InternetService.eq("No") != df[key].eq("No internet service"),
            f"Check InternetService and {key}.",
        )
    return df


def scores(bundle, df):
    model = bundle["model"]
    order = list(bundle["features"])
    classes = [str(v).lower() for v in getattr(model, "classes_", [0, 1])]
    positive = [
        i for i, v in enumerate(classes) if v in ["yes", "1", "true", "1.0", "churn"]
    ]
    if len(classes) != 2 or len(positive) != 1:
        raise ValueError("Unsupported churn class labels.")
    p = np.asarray(model.predict_proba(df[order]))[:, positive[0]]
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("Invalid model probabilities.")
    return p


def batch(bundle, raw):
    if len(raw) > 25000:
        raise ValueError("Split files into batches of up to 25,000 accounts.")
    df = validate(raw)
    ids = (
        raw["customerID"].reset_index(drop=True).astype("string").str.strip()
        if "customerID" in raw
        else pd.Series([f"Row-{i+1}" for i in range(len(df))])
    )
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Supply one unique, nonblank customerID per row.")
    p = scores(bundle, df)
    return pd.DataFrame(
        dict(
            customerID=ids,
            Contract=df.Contract,
            MonthlyCharges=df.MonthlyCharges,
            Risk=p * 100,
            Prediction=np.where(p >= bundle["threshold"], "Churn", "Stay"),
            WeightedCharges=df.MonthlyCharges * p,
        )
    ).sort_values(["WeightedCharges", "Risk"], ascending=False)


def export_csv(df):
    df = df.copy()
    for c in df.select_dtypes(include=["object", "string"]):
        df[c] = df[c].astype("string").str.replace(r"^(?=\s*[=+@-])", "'", regex=True)
    return df.to_csv(index=False, float_format="%.6f").encode("utf-8-sig")
