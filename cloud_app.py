import streamlit as st
import pandas as pd
import joblib
from engine import ADDONS, CATEGORIES, FEATURES, batch, export_csv, scores, validate
import numpy as np

from reports import summary


from pathlib import Path


import plotly.graph_objects as go

STRETCH = (
    {"width": "stretch"}
    if tuple(map(int, st.__version__.split(".")[:2])) >= (1, 60)
    else {"use_container_width": True}
)

st.set_page_config(page_title="Customer Churn", page_icon="📊", layout="wide")
st.markdown(
    """
<style>
.stApp, [data-testid="stHeader"] {background:color-mix(in srgb,var(--background-color,white) 96%,#3465cf);color:var(--text-color,#152745)}
.block-container {max-width:1490px;padding-top:4.1rem;padding-bottom:3rem}
[data-testid="stSidebar"] {background:#102341}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] small {color:#dae5ff}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:10px 14px;border-radius:10px;margin:3px 0;width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#1d385f}
[data-testid="stSidebar"] label:has(input:checked) {background:#265ce2}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child {display:none}
[data-testid="stSidebar"] label:has(input:checked) p {color:white;font-weight:600}
[data-testid="stMetric"],[data-testid="stForm"],[data-testid="stVerticalBlockBorderWrapper"]:has(>div>div>.panel) {background:var(--background-color,white);border-radius:15px}
[data-testid="stMetric"] {padding:16px 19px;border:1px solid #e0e7f1;box-shadow:0 4px 12px #1c387006}
[data-testid="stMetricValue"] {font-weight:700;letter-spacing:-1px;color:var(--text-color,#183454)}
[data-testid="stMetricLabel"] p {color:var(--text-color,#566982)}
[data-testid="stFormSubmitButton"] button,[data-testid="stDownloadButton"] button {background:#245be0;color:white;border:0;border-radius:9px}
[data-testid="stMain"] h1 {font-size:2rem;letter-spacing:-.8px;padding-top:0}
[data-testid="stMain"] h3 {font-size:1.06rem;padding:.15rem 0}
[data-testid="stMain"] [data-testid="stVerticalBlock"]:has(>div>div>div>.panel) {background:var(--background-color,white);border-radius:14px;padding:18px;border:1px solid #e0e7f1}
.eyebrow {font-size:11px;color:#285cd5;letter-spacing:1.8px;font-weight:750}
.brand {font-size:22px;font-weight:750;color:white;margin:8px 0 32px}
.brand b {display:inline-block;background:#326aff;padding:3px 10px;border-radius:9px;margin-right:8px}
@media(prefers-color-scheme:dark){.stApp,[data-testid="stHeader"]{background:var(--background-color);color:var(--text-color)} [data-testid="stForm"]{background:var(--secondary-background-color)}}
[data-testid="stSidebar"] [data-baseweb="select"] * {color:#19284c} .block-container{padding-top:3.6rem} </style>""",
    unsafe_allow_html=True,
)


ROOT = Path(__file__).resolve().parent
original = ROOT / "models" / "customer_churn_model.pkl"
candidate = ROOT / "models" / "candidate.pkl"

with st.sidebar:
    st.markdown(
        '<div class="brand"><b>↗</b> Churn Studio</div>', unsafe_allow_html=True
    )
    icons = {
        "Home": "▦   Overview",
        "Predict Churn": "◎   Predict churn",
        "Batch scoring": "⇅   Batch scoring",
        "Prediction History": "≡   Prediction history",
        "Analytics": "◫   Prediction analytics",
        "Model review": "◇   Model review",
        "Data audit": "◌   Data quality",
    }
    page = st.radio(
        "Navigation", list(icons), format_func=icons.get, label_visibility="collapsed"
    )
    st.divider()
    source = st.selectbox("Scoring model", ["XGBoost", "Logistic regression"])
    path = candidate if source == "XGBoost" else original
    db = 'this session'
    st.caption("Portfolio demo · Use example data only. History belongs to this browser session and resets on reload.")

def session_history():
    return pd.DataFrame(st.session_state.get("records", []))

def save_session(row,prob,result):
    records=st.session_state.get("records", [])
    entry=dict(id=records[0]["id"]+1 if records else 1,gender=row["gender"],tenure=row["tenure"],contract=row["Contract"],monthly_charges=row["MonthlyCharges"],total_charges=row["TotalCharges"],churn_probability=100*float(prob),prediction=result,created_at=pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None))
    st.session_state.records=[entry]+records[:499]

if page == "Home":
    st.iframe(ROOT / "Dashboard.html", height="content")
    st.stop()


@st.cache_resource(show_spinner=False)
def load(path, stamp):
    import warnings
    from sklearn.exceptions import InconsistentVersionWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        obj = joblib.load(path)
    # A successful unpickle does not guarantee the pipeline can score rows.
    probe = validate(pd.read_csv(ROOT / "sample_accounts.csv", nrows=1))
    scores(obj, probe)
    return obj


@st.cache_resource(show_spinner="Preparing a compatible model from the included Telco CSV…")
def recover(model_name, stamp):
    # Cache only in this process. Do not replace trained models or saved history.
    raw = pd.read_csv(ROOT / "dataset" / "customer_churn.csv")
    if model_name == "XGBoost":
        from training import train
        obj = train(raw)
        if obj["evaluation"]["name"] != "XGBoost":
            raise ValueError("Local validation selected a different classifier. Choose Logistic regression or restore the original environment.")
        return obj

    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
    from engine import NUMERIC

    x = validate(raw)
    y = raw.Churn.eq("Yes").astype(int)
    a, b = train_test_split(x.index, test_size=.2, random_state=42, stratify=y)
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [c for c in FEATURES if c not in NUMERIC])
    ])
    pipe = make_pipeline(prep, LogisticRegression(max_iter=1000)).fit(x.loc[a], y.loc[a])
    obj = dict(model=pipe, features=FEATURES, threshold=.4)
    p = scores(obj, x.loc[b])
    truth = y.loc[b]
    pred = p >= .4
    obj["baseline_stats"] = dict(Accuracy=accuracy_score(truth,pred),
        Precision=precision_score(truth,pred,zero_division=0),
        Recall=recall_score(truth,pred,zero_division=0),
        F1=f1_score(truth,pred,zero_division=0), AUC=roc_auc_score(truth,p))
    obj["matrix"] = confusion_matrix(truth,pred).tolist()
    return obj


if page in {"Predict Churn", "Batch scoring", "Model review"}:
    try:
        bundle = load(path, path.stat().st_mtime_ns)
    except Exception as initial:
        try:
            csv = ROOT / "dataset" / "customer_churn.csv"
            bundle = recover(source, csv.stat().st_mtime_ns)
        except Exception as failure:
            st.error(f"Could not prepare {source}. Your prediction history is still available.")
            if source == "XGBoost":
                st.info("Select Logistic regression in the sidebar to use the 40% baseline.")
            st.code(f"Bundled model: {type(initial).__name__}: {initial}\nLocal training: {type(failure).__name__}: {failure}",language=None)
            st.caption("Restart using Start.bat in the extracted ChurnPro folder to use the project environment.")
            st.stop()
        st.info(f"Using {source} retrained locally from the included CSV. Saved files are unchanged.")
        with st.expander("Why was local training needed?"):
            st.code(f"{type(initial).__name__}: {initial}",language=None)
    threshold = float(bundle["threshold"])
    with st.sidebar:
        st.write(f"Prediction cutoff · {threshold:.0%}")
        st.progress(threshold)

BLUE, RED, GREEN = "#3265ef", "#e54e67", "#069b82"
COLORS = {"Churn": RED, "Stay": GREEN}


def plot(fig, height=275):
    fig.update_layout(
        height=height,
        margin=dict(t=8, l=8, r=12, b=6),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#455876", family="Arial", size=13),
        legend=dict(orientation="h", y=-0.17, x=0.5, xanchor="center"),
        hoverlabel=dict(bgcolor="white", font_color="#152745"),
    )
    fig.update_yaxes(gridcolor="#edf1f7", zeroline=False)
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(fig, **STRETCH, theme=None, config={"displayModeBar": False})


def panel(title):
    st.markdown('<div class="panel"></div>', unsafe_allow_html=True)
    st.subheader(title)


def cards(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def table(df):
    shown = df.rename(
        columns={
            "id": "ID",
            "gender": "Gender",
            "tenure": "Months",
            "contract": "Contract",
            "monthly_charges": "Monthly charges",
            "total_charges": "Total charges",
            "churn_probability": "Risk",
            "prediction": "Prediction",
            "created_at": "Date",
        }
    )
    st.dataframe(
        shown[
            [
                "ID",
                "Date",
                "Prediction",
                "Risk",
                "Contract",
                "Months",
                "Monthly charges",
                "Total charges",
                "Gender",
            ]
        ],
        hide_index=True,
        **STRETCH,
        column_config={
            "Risk": st.column_config.ProgressColumn(
                "Risk", min_value=0, max_value=100, format="%.2f%%"
            ),
            "Monthly charges": st.column_config.NumberColumn(format="%.2f"),
            "Total charges": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def filters(df):
    left, mid, right = st.columns([1.3, 1, 1.7])
    contract = left.selectbox(
        "Contract", ["All contracts"] + sorted(df.contract.dropna().unique().tolist())
    )
    result = mid.selectbox("Prediction", ["All", "Churn", "Stay"])
    dates = df.created_at.dropna()
    if len(dates):
        start, end = dates.min().date(), dates.max().date()
        span = right.date_input(
            "Date range", (start, end), min_value=start, max_value=end
        )
        if len(span) == 2:
            df = df[
                df.created_at.dt.date.between(*span)
                | (df.created_at.isna() & (span == (start, end)))
            ]
    if contract != "All contracts":
        df = df[df.contract == contract]
    if result != "All":
        df = df[df.prediction == result]
    if page == "Prediction History":
        query = st.text_input(
            "Search", placeholder="Prediction ID, gender, contract or result"
        ).strip()
        if query:
            df = df[
                df[["id", "gender", "contract", "prediction"]]
                .astype(str)
                .apply(lambda col: col.str.contains(query, case=False, regex=False))
                .any(axis=1)
            ]
    return df


def dashboard():
    try:
        d = session_history()
    except Exception:
        st.warning(
            "History unavailable. Try a new session."
        )
        return
    if d.empty:
        st.info(
            "No saved predictions yet. Open Predict churn to score your first account."
        )
        return
    if page != "Home":
        d = filters(d)
    if d.empty:
        st.info("No matching predictions. Change the filters to see more records.")
        return
    count = int(d.prediction.eq("Churn").sum())
    rate = count / len(d)
    cards(
        [
            ("Predictions", f"{len(d):,}"),
            ("Predicted churn", f"{count:,}"),
            ("Predicted stay", f"{d.prediction.eq('Stay').sum():,}"),
            ("Predicted churn rate", f"{rate:.1%}"),
        ]
    )
    if page == "Prediction History":
        st.download_button(
            "Download PDF report",
            summary(d, db + " history"),
            "summary.pdf",
            "application/pdf",
        )
        st.download_button(
            "Download filtered CSV", export_csv(d), "predictions.csv", "text/csv"
        )
        table(d)
        return
    a, b = st.columns([1.7, 1])
    with a.container(border=True):
        panel("Prediction activity")
        daily = (
            d.groupby([d.created_at.dt.date, "prediction"]).size().unstack(fill_value=0)
        )
        if daily.empty:
            st.info("No dates available.")
        else:
            fig = go.Figure()
            for label, color in COLORS.items():
                if label in daily:
                    fig.add_bar(
                        x=[str(v) for v in daily.index],
                        y=daily[label].tolist(),
                        name=label,
                        marker_color=color,
                    )
            fig.update_layout(barmode="stack", bargap=0.35)
            fig.update_xaxes(type="category", nticks=7)
            plot(fig)
    with b.container(border=True):
        panel("Prediction mix")
        fig = go.Figure(
            go.Pie(
                labels=list(COLORS),
                values=[int(d.prediction.eq(v).sum()) for v in COLORS],
                hole=0.77,
                sort=False,
                marker_colors=list(COLORS.values()),
                textinfo="none",
            )
        )
        fig.add_annotation(
            text=f"<b>{rate:.1%}</b><br>Churn",
            x=0.5,
            y=0.5,
            showarrow=False,
            font_size=18,
        )
        plot(fig)
    if page == "Analytics":
        a, b = st.columns(2)
        with a.container(border=True):
            panel("Predictions by contract")
            fig = go.Figure()
            for label, color in COLORS.items():
                counts = d[d.prediction == label].contract.value_counts()
                fig.add_bar(
                    name=label,
                    x=counts.index.tolist(),
                    y=counts.tolist(),
                    marker_color=color,
                )
            plot(fig)
        with b.container(border=True):
            panel("Monthly charges by prediction")
            fig = go.Figure()
            for label, color in COLORS.items():
                values = d.loc[d.prediction == label, "monthly_charges"].dropna()
                if len(values):
                    fig.add_box(
                        y=values.tolist(), name=label, marker_color=color, boxmean=True
                    )
            plot(fig)
        st.metric("Average churn probability", f"{d.churn_probability.mean():.2f}%")
    else:
        st.subheader("Recent predictions")
        table(d.head(5))


def batch_page():
    st.caption(
        "Upload active accounts. Batch scores are not stored. Use pseudonymous IDs."
    )
    st.download_button(
        "Download example CSV",
        (ROOT / "sample_accounts.csv").read_bytes(),
        "sample_accounts.csv",
        "text/csv",
    )
    file = st.file_uploader("Telco accounts · up to 25,000 rows", type="csv")

    if file is None:
        st.caption("Showing 24 synthetic accounts from the example file.")
    try:
        raw = pd.read_csv(
            file if file is not None else ROOT / "sample_accounts.csv",
            dtype={"customerID": str},
        )
        ranked = batch(bundle, raw)
    except (ValueError, KeyError, TypeError) as err:
        st.error(str(err))
        return
    flagged = ranked[ranked.Prediction.eq("Churn")]
    cap = st.number_input("Maximum contacts", 1, len(raw), min(25, len(raw)))
    short = flagged.head(cap)
    cards(
        [
            ("Scored", len(raw)),
            ("Flagged", len(flagged)),
            ("Selected", len(short)),
            ("Weighted charges", f"{short.WeightedCharges.sum():,.2f}"),
        ]
    )
    st.caption(
        "Ranked by monthly charges × predicted probability. Weighted charges cover the shortlist in the input currency. This is a prioritization estimate, not proven lost revenue."
    )
    st.download_button(
        "Export all scores", export_csv(ranked), "scored.csv", "text/csv"
    )
    if short.empty:
        st.info("No accounts reached the threshold.")
        return
    st.subheader("Outreach shortlist")
    st.dataframe(
        short,
        hide_index=True,
        **STRETCH,
        column_config={
            "Risk": st.column_config.ProgressColumn(
                "Risk", format="%.2f%%", min_value=0, max_value=100
            ),
            "WeightedCharges": st.column_config.NumberColumn(
                "Weighted charges", format="%.2f"
            ),
        },
    )
    st.download_button(
        "Export shortlist", export_csv(short), "shortlist.csv", "text/csv"
    )


def review():
    ev = bundle.get("evaluation")
    st.write(
        f"Model · {type(bundle['model']).__name__}   /   {len(bundle['features'])} input fields   /   {threshold:.2%} cutoff"
    )
    with st.expander("Input columns"):
        st.write(list(bundle["features"]))
    if not ev:
        st.subheader("Notebook baseline · 40% cutoff")
        st.caption(
            "Rebuilt on 5,634 training records. Both models use the same 1,409 test records."
        )
        cards([(k, f"{v:.1%}") for k, v in bundle["baseline_stats"].items()])
        st.dataframe(
            pd.DataFrame(
                bundle["matrix"],
                index=["Actual stay", "Actual churn"],
                columns=["Predicted stay", "Predicted churn"],
            )
        )
        return
    st.subheader(ev["name"])
    a, b, c = ev["rows"]
    st.caption(
        f"Training {a:,}  /  Validation {b:,}  /  Test {c:,} · Highest validation average precision wins. The cutoff maximizes validation F1."
    )
    st.dataframe(
        pd.DataFrame(
            list(ev["comparison"].items()),
            columns=["Model", "Validation average precision"],
        ),
        hide_index=True,
    )
    st.subheader("Held-out test results")
    cards([(k, f"{v:.1%}") for k, v in ev["metrics"].items()])
    st.dataframe(
        pd.DataFrame(
            ev["matrix"],
            index=["Actual stay", "Actual churn"],
            columns=["Predicted stay", "Predicted churn"],
        )
    )
    st.subheader("Validation threshold trade-off")
    cutoff = st.slider(
        "Explore a validation cutoff (%)", 1, 99, int(round(threshold * 100))
    )
    point = ev["curve"][cutoff - 1]
    cards([(key, f"{point[key]:.1%}") for key in ["Precision", "Recall", "F1"]])
    st.caption("Exploration only. Scoring and test results keep the trained cutoff.")
    curve = pd.DataFrame(ev["curve"])
    fig = go.Figure()
    for name, color in zip(["Recall", "Precision", "F1"], [RED, GREEN, BLUE]):
        fig.add_scatter(
            x=curve.Threshold.tolist(),
            y=curve[name].tolist(),
            name=name,
            line_color=color,
        )
    fig.add_vline(x=cutoff / 100, line_dash="dot")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    plot(fig, 320)


def predict():
    st.caption("Choose the services first. Unavailable add-ons are set automatically.")
    a, b = st.columns(2)
    with a.container(border=True):
        panel("Customer profile")
        row = {}

        def choose(k, title):
            row[k] = st.selectbox(title, CATEGORIES[k])

        choose("gender", "Gender")
        row["SeniorCitizen"] = st.selectbox(
            "Senior citizen", [0, 1], format_func=lambda v: "Yes" if v else "No"
        )
        choose("Partner", "Partner")
        choose("Dependents", "Dependents")
        row["tenure"] = st.number_input("Tenure in months", 0, 72, 12)
        st.subheader("Billing")
        choose("Contract", "Contract")
        choose("PaperlessBilling", "Paperless billing")
        choose("PaymentMethod", "Payment method")
        row["MonthlyCharges"] = st.number_input("Monthly charges", 0.0, value=70.0)
        row["TotalCharges"] = st.number_input("Total charges", 0.0, value=840.0)
    with b.container(border=True):
        panel("Connected services")
        choose("PhoneService", "Phone service")
        row["MultipleLines"] = (
            st.selectbox("Multiple lines", ["Yes", "No"])
            if row["PhoneService"] == "Yes"
            else "No phone service"
        )
        choose("InternetService", "Internet service")
        for key, label in zip(
            ADDONS,
            [
                "Online security",
                "Online backup",
                "Device protection",
                "Technical support",
                "Streaming TV",
                "Streaming movies",
            ],
        ):
            row[key] = (
                st.selectbox(label, ["Yes", "No"])
                if row["InternetService"] != "No"
                else "No internet service"
            )
    save = st.checkbox("Save this score to " + db, value=True)
    if not st.button("Predict churn", type="primary", **STRETCH):
        return
    try:
        df = validate(pd.DataFrame([row]))
        prob = float(scores(bundle, df)[0])
    except Exception:
        st.error("Check model feature names and input encoding.")
        return
    result = "Churn" if prob >= threshold else "Stay"
    a, b = st.columns([1, 1.3])
    with a:
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "valueformat": ".2f"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": COLORS[result]},
                    "threshold": {
                        "value": threshold * 100,
                        "line": {"color": "#12254a", "width": 3},
                    },
                },
            )
        )
        plot(fig, 230)
    with b:
        st.subheader("Predicted outcome · " + result)
        (st.warning if result == "Churn" else st.success)(
            f"Risk {prob:.2%}  /  Cutoff {threshold:.2%}"
        )
        if save:
            try:
                save_session(row,prob,result)
                st.caption("Saved to " + db)
            except Exception:
                st.warning(
                    "Score calculated but not saved. Try again in this session."
                )
        else:
            st.caption("Not saved.")
    explain(df)
    st.subheader("Contract scenarios")
    variants = pd.concat([df] * 3, ignore_index=True)
    variants["Contract"] = CATEGORIES["Contract"]
    st.dataframe(
        pd.DataFrame(
            {
                "Contract": variants.Contract,
                "Model risk": [f"{v:.2%}" for v in scores(bundle, variants)],
            }
        ),
        hide_index=True,
    )
    st.caption(
        "Only contract type changes. These hypothetical scores do not prove that changing a contract will prevent churn."
    )


def explain(df):
    pipe = bundle["model"]
    x = pipe[0].transform(df[bundle["features"]])
    if hasattr(x, "toarray"):
        x = x.toarray()
    if source == "XGBoost":
        from xgboost import DMatrix

        values = pipe[-1].get_booster().predict(DMatrix(x), pred_contribs=True)[0, :-1]
        subtitle = "Tree SHAP contributions relative to the model baseline"
    else:
        values = x[0] * pipe[-1].coef_[0]
        subtitle = "Coefficient contributions relative to the intercept"
    impacts = {}
    offset = 0
    for name, trans, cols in pipe[0].transformers_:
        for i, col in enumerate(cols):
            size = len(trans.categories_[i]) if name == "cat" else 1
            impacts[col] = float(sum(values[offset : offset + size]))
            offset += size
    top = sorted(impacts, key=lambda k: abs(impacts[k]), reverse=True)[:6][::-1]
    st.subheader("What influenced this score?")
    st.caption(
        subtitle
        + ". Red increases the score, green decreases it. Values are log-odds, not percentage points or causes."
    )
    fig = go.Figure(
        go.Bar(
            x=[impacts[k] for k in top],
            y=top,
            orientation="h",
            marker_color=[RED if impacts[k] > 0 else GREEN for k in top],
        )
    )
    plot(fig)
    st.subheader("Follow-up checklist")
    if df.Contract.iloc[0] == "Month-to-month":
        st.write(
            "• Ask whether a longer plan fits the customer's preferences before offering a switch."
        )
    if df.TechSupport.iloc[0] == "No":
        st.write("• Check for unresolved service issues and offer technical support.")
    st.write(
        "• Review the latest bill and confirm any unexpected charges with the customer."
    )


def audit():
    raw = pd.read_csv(ROOT / "dataset/customer_churn.csv")
    clean = validate(raw)
    blanks = raw.TotalCharges.astype(str).str.strip().eq("")
    cards(
        [
            ("Rows", f"{len(raw):,}"),
            ("Unique IDs", f"{raw.customerID.nunique():,}"),
            ("Blank charges", int(blanks.sum())),
            ("Duplicate IDs", int(raw.customerID.duplicated().sum())),
        ]
    )
    st.info(
        f"{sum(blanks & raw.tenure.eq(0))} blank TotalCharges values occurred at zero months of tenure. These were set to zero for training. The original CSV is unchanged."
    )
    st.subheader("Model inputs")
    st.dataframe(
        pd.DataFrame(
            {
                "Field": clean.columns,
                "Type": clean.dtypes.astype(str).tolist(),
                "Distinct values": clean.nunique().tolist(),
                "Missing after cleaning": clean.isna().sum().tolist(),
            }
        ),
        hide_index=True,
    )
    st.download_button(
        "Export cleaned modeling data",
        export_csv(clean.assign(Churn=raw.Churn)),
        "clean_telco.csv",
        "text/csv",
    )


st.markdown('<div class="eyebrow">CUSTOMER RETENTION</div>', unsafe_allow_html=True)
st.title("Prediction analytics" if page == "Analytics" else page)
if page == "Data audit":
    audit()
elif page == "Predict Churn":
    predict()
elif page == "Batch scoring":
    batch_page()
elif page == "Model review":
    review()
else:
    st.caption(
        "Each saved score counts once. Customers can appear multiple times. Actual cancellations are not recorded."
    )
    dashboard()
