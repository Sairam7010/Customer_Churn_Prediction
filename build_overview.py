from pathlib import Path
import pandas as pd
import json
from engine import validate

root = Path(__file__).parent
raw = pd.read_csv(root / "dataset/customer_churn.csv")
d = validate(raw)
data = pd.DataFrame(
    dict(
        contract=d.Contract.map({"Month-to-month": 0, "One year": 1, "Two year": 2}),
        internet=d.InternetService.map({"DSL": 0, "Fiber optic": 1, "No": 2}),
        band=pd.cut(d.tenure, [-1, 6, 12, 24, 36, 48, 60, 72], labels=False),
        churn=raw.Churn.eq("Yes").astype(int),
        charge=d.MonthlyCharges,
    )
)
(root / "Dashboard.html").write_text(
    (root / "overview.template")
    .read_text(encoding="utf8")
    .replace("__DATA__", data.to_json(orient="values")),
    encoding="utf8",
)
