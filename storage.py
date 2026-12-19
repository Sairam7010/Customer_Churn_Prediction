from contextlib import closing
import pandas as pd
import psycopg2


def connect(settings):
    return psycopg2.connect(
        connect_timeout=5,
        **{k: settings[k] for k in ["host", "port", "database", "user", "password"]}
    )


def save(settings, row, prob, label):
    with closing(connect(settings)) as conn, conn, conn.cursor() as cur:
        cur.execute(
            """INSERT INTO predictions (gender,tenure,contract,monthly_charges,total_charges,churn_probability,prediction)
            VALUES (%s,%s,%s,%s,%s,%s,%s)""",
            (
                row["gender"],
                int(row["tenure"]),
                row["Contract"],
                float(row["MonthlyCharges"]),
                float(row["TotalCharges"]),
                float(prob) * 100,
                label,
            ),
        )


def history(settings):
    with closing(connect(settings)) as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT id, gender, tenure, contract, monthly_charges, total_charges,
            churn_probability, prediction, created_at FROM predictions ORDER BY created_at DESC NULLS LAST, id DESC"""
        )
        d = pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])
    for k in ["monthly_charges", "total_charges", "churn_probability"]:
        d[k] = pd.to_numeric(d[k], errors="coerce")
    d["created_at"] = pd.to_datetime(d.created_at, errors="coerce")
    return d


import sqlite3
from pathlib import Path

LOCAL = Path(__file__).parent / "history.sqlite3"


def local(row=None, prob=None, label=None):
    with closing(sqlite3.connect(LOCAL)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY,gender TEXT,tenure INTEGER,contract TEXT,
            monthly_charges REAL,total_charges REAL,churn_probability REAL,
            prediction TEXT,created_at TEXT DEFAULT (datetime('now','localtime')))""")
        if row is not None:
            db.execute(
                "INSERT INTO predictions(gender,tenure,contract,monthly_charges,total_charges,churn_probability,prediction) VALUES (?,?,?,?,?,?,?)",
                (
                    row["gender"],
                    int(row["tenure"]),
                    row["Contract"],
                    float(row["MonthlyCharges"]),
                    float(row["TotalCharges"]),
                    float(prob) * 100,
                    label,
                ),
            )
            return
        return pd.read_sql_query(
            "SELECT * FROM predictions ORDER BY id DESC", db, parse_dates=["created_at"]
        )
