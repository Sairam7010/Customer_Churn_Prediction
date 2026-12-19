# Churn Studio | Sairam R
Interactive Telco analytics, prediction and retention planning. The supplied CSV, both rebuilt models, dashboard and analysis notebook are included. Keep your original project folder separate.

## Quick start on Windows

1. Extract the entire ZIP to a writable folder such as Documents. Use Dashboard.html for a browser-only overview. It runs offline with the supplied customer data.
2. For all seven pages use 64-bit Python 3.12 and double-click Start.bat. First launch needs internet for package installation. The launcher builds .venv and starts Streamlit on localhost. Keep the terminal open. Stop with Ctrl+C. You do not need to activate PowerShell scripts.
3. Select Predict churn and try the example inputs. The default save destination is local SQLite. See Prediction history for the saved score and PDF export. Use sample_accounts.csv under Batch scoring for 24 synthetic examples. Uncheck save for test profiles if you want clean history.

For VS Code, open ChurnPro and run these commands in PowerShell.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost

If port 8501 is busy, append --server.port 8502. Use the local URL printed in the terminal. If an old package environment conflicts, create a fresh virtual environment. Only load trusted model bundles. If the packaged models fail to load, run rebuild.py with the installed environment to regenerate both.

## What the pages measure

- Overview uses the supplied 7,043 unique accounts and actual Churn labels. The contract, tenure and internet filters update together. The export reports each grouping separately, so do not sum across dimensions. The dashboard is a snapshot independent of saved predictions.
- Predict churn accepts 19 fields. The encoded inputs are grouped by original feature for the contribution chart. XGBoost uses its native Tree SHAP method. Logistic regression uses coefficient times transformed value. Red adds to the raw log-odds and green subtracts. Contract scenarios change just one input. Neither scenarios nor explanations establish causation.
- Batch scoring accepts up to 25,000 rows with sample_accounts.csv headers. Use unique pseudonymous IDs or omit customerID for generated row labels. It ranks positive predictions by risk times monthly charges in a common currency. This is a prioritization heuristic. No campaign, database write or contact is triggered by a batch.
- Prediction history offers search, date, label and contract filters plus CSV and PDF downloads. Prediction analytics charts saved scoring events. A customer can appear repeatedly. Both models share the selected history table. For compatibility the original table stores probabilities as percentages without model version or actual outcomes.
- Model review shows test results and validation curves for the challenger. Changing the validation slider never changes saved model cutoffs.
- Data quality checks duplicate IDs and missing charge totals. All 11 blank totals have zero tenure. The original CSV remains unchanged.

## Database options

SQLite creates history.sqlite3 beside app.py at first use. For PostgreSQL, keep the existing predictions table or run schema.sql in the intended new database. Copy .streamlit/secrets.example.toml to .streamlit/secrets.toml, edit locally, restart Streamlit and select PostgreSQL. Old PostgreSQL records stay there. Switching storage does not copy records. Protect database credentials, the dataset and exported records. Use locally only. No authentication is included. Never commit secrets, the local database or private account files.

## Evaluation

The shared 20% test split contains 1,409 accounts, including 374 churners, with stratification and seed 42. The baseline follows the supplied notebook on 80% of rows, with logistic regression and a fixed 40% cutoff. Candidate pipelines train on 60% of the original data, with 20% validation for selection and threshold tuning. Scaling and one-hot encoding fit on training records. The selection metric is validation average precision. XGBoost scored 0.6447, logistic regression 0.6424 and random forest 0.6365. The validation F1 peak chose 37%.

| Test result | Logistic 40% | XGBoost 37% |
|---|---:|---:|
| Recall | 66.84% | 71.39% |
| Precision | 56.82% | 57.92% |
| F1 | 0.6143 | 0.6395 |
| True positives | 250 | 267 |
| False positives | 190 | 194 |
| Missed churn | 124 | 107 |

This comparison covers two workflows with different cutoffs and training sizes. The test split was previously explored in the original project. Validate on new time periods before operational use. Assess calibration, group performance and intervention cost. Do not use demographic features to target offers without appropriate review.

## Reproducibility

From ChurnPro run the following with the project interpreter. Rebuild replaces both bundled models and metrics.json. Back up custom versions first. Build overview regenerates the offline snapshot from the input dataset. The Analysis notebook has saved outputs. To rerun in VS Code install ipykernel in the project environment and select that kernel.

    .\.venv\Scripts\python.exe -m unittest -v
    .\.venv\Scripts\python.exe rebuild.py
    .\.venv\Scripts\python.exe build_overview.py

The ZIP excludes original credentials, Git history and old model binaries. The model files in this version were trained from the supplied CSV. Training code is in training.py and rebuild.py. See metrics.json for unrounded scores.
