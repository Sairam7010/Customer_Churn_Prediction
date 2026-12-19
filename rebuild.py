"""Reproduce the notebook baseline and evaluate the validation-selected challenger."""

from training import *
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
import json

root = Path(__file__).resolve().parent


def build():
    raw = pd.read_csv(root / "dataset/customer_churn.csv")
    x = validate(raw)
    y = raw.Churn.eq("Yes").astype(int)
    a, b = train_test_split(x.index, test_size=0.2, random_state=42, stratify=y)
    pipe = Pipeline(
        [
            (
                "preprocessor",
                ColumnTransformer(
                    [
                        ("num", StandardScaler(), NUMERIC),
                        (
                            "cat",
                            OneHotEncoder(handle_unknown="ignore"),
                            [c for c in FEATURES if c not in NUMERIC],
                        ),
                    ]
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    ).fit(x.loc[a], y.loc[a])
    baseline = dict(model=pipe, features=FEATURES, threshold=0.4)
    p = scores(baseline, x.loc[b])
    pred = p >= 0.4
    truth = y.loc[b]
    baseline["baseline_stats"] = dict(
        Accuracy=accuracy_score(truth, pred),
        Precision=precision_score(truth, pred),
        Recall=recall_score(truth, pred),
        F1=f1_score(truth, pred),
        AUC=roc_auc_score(truth, p),
    )
    baseline["matrix"] = confusion_matrix(truth, pred).tolist()
    candidate = train(raw)
    e = candidate["evaluation"]
    q = scores(candidate, x.loc[b])
    e["metrics"]["Accuracy"] = accuracy_score(truth, q >= candidate["threshold"])
    for filename, obj in [
        ("customer_churn_model.pkl", baseline),
        ("candidate.pkl", candidate),
    ]:
        joblib.dump(obj, root / "models" / filename, compress=3)
    report = {
        "baseline_40": baseline["baseline_stats"],
        "comparison": e["comparison"],
        "selected": e["name"],
        "threshold": candidate["threshold"],
        "test": e["metrics"],
        "matrix": e["matrix"],
    }
    (root / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    build()
