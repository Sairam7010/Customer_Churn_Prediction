# Customer Churn Prediction System

## Project Overview
A Machine Learning-based Customer Churn Prediction System that predicts whether a customer is likely to leave a company.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- PostgreSQL

## Machine Learning Models
- Logistic Regression
- Random Forest Classifier

## Features
- Customer churn prediction
- Churn probability calculation
- Prediction threshold tuning
- PostgreSQL prediction storage
- Prediction history dashboard
- Analytics and visualization

## Project Structure
```text
Customer_Churn_Prediction/
├── dataset/
├── notebooks/
├── models/
├── app.py
├── requirements.txt
└── README.md
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Streamlit:

```bash
streamlit run app.py
```

## Database Configuration
Configure PostgreSQL credentials in `.streamlit/secrets.toml`.

Never upload database passwords or secrets to GitHub.

## Machine Learning Performance
Logistic Regression achieved approximately 81% accuracy on the initial test split.

## Author
Sairam R