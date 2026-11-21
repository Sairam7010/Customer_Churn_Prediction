
import streamlit as st
import pandas as pd
import joblib
import psycopg2

from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# 2. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("📊 Customer Churn System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Predict Churn",
        "Prediction History",
        "Analytics"
    ]
)


# ==========================================
# 3. LOAD MACHINE LEARNING MODEL
# ==========================================

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "customer_churn_model.pkl"
)

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
threshold = bundle["threshold"]
features = bundle["features"]


# ==========================================
# 4. DATABASE CONNECTION
# ==========================================

def get_connection():

    return psycopg2.connect(
        host=st.secrets["postgres"]["host"],
        port=st.secrets["postgres"]["port"],
        database=st.secrets["postgres"]["database"],
        user=st.secrets["postgres"]["user"],
        password=st.secrets["postgres"]["password"]
    )


# ==========================================
# 5. SAVE PREDICTION TO DATABASE
# ==========================================

def save_prediction(input_df, probability, prediction):

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(
            """
            INSERT INTO predictions
            (
                gender,
                tenure,
                contract,
                monthly_charges,
                total_charges,
                churn_probability,
                prediction
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                input_df["gender"].iloc[0],
                int(input_df["tenure"].iloc[0]),
                input_df["Contract"].iloc[0],
                float(input_df["MonthlyCharges"].iloc[0]),
                float(input_df["TotalCharges"].iloc[0]),
                float(probability * 100),
                prediction
            )
        )

        conn.commit()

    finally:
        cursor.close()
        conn.close()


# ==========================================
# 6. GET PREDICTION HISTORY
# ==========================================

def get_prediction_history():

    conn = get_connection()

    try:
        query = """
            SELECT
                id,
                gender,
                tenure,
                contract,
                monthly_charges,
                total_charges,
                churn_probability,
                prediction,
                created_at
            FROM predictions
            ORDER BY created_at DESC
        """

        history_df = pd.read_sql_query(query, conn)

        return history_df

    finally:
        conn.close()


# ==========================================
# 7. HOME PAGE
# ==========================================

if page == "Home":

    st.title("📊 Customer Churn Prediction System")

    st.subheader(
        "Predict Customer Churn Using Machine Learning"
    )

    st.divider()

    st.write("""
    Welcome to the Customer Churn Prediction System.

    This application uses Machine Learning to predict
    whether a customer is likely to leave a company.

    **Technologies Used:**
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Streamlit
    - PostgreSQL
    """)

    st.info(
        f"Current Prediction Threshold: {threshold * 100:.0f}%"
    )

    st.success(
        "Select a page from the sidebar to get started."
    )


# ==========================================
# 8. PREDICT CHURN PAGE
# ==========================================

elif page == "Predict Churn":

    st.title("🔮 Customer Churn Prediction")

    st.write("Enter customer details below.")

    st.info(
        f"Prediction Threshold: {threshold * 100:.0f}%"
    )

    with st.form("customer_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1]
            )

            partner = st.selectbox(
                "Partner",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents",
                ["Yes", "No"]
            )

            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

        with col2:

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        with col3:

            contract = st.selectbox(
                "Contract",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "🔍 Predict Customer Churn",
            use_container_width=True
        )

    # Prediction Processing

    if submitted:

        customer_data = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }

        input_df = pd.DataFrame([customer_data])

        input_df = input_df[features]

        probability = model.predict_proba(
            input_df
        )[0][1]

        prediction = int(probability >= threshold)

        result = "Churn" if prediction == 1 else "Stay"

        st.divider()

        st.header("📊 Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Prediction Threshold",
                f"{threshold * 100:.0f}%"
            )

        if prediction == 1:

            st.error(
                "⚠️ Customer is likely to Churn!"
            )

            st.warning(
                "This customer may need retention attention."
            )

        else:

            st.success(
                "✅ Customer is likely to Stay!"
            )

        st.progress(float(probability))

        st.caption(
            "Prediction is based on the trained Machine Learning model."
        )

        # Save Prediction to PostgreSQL

        try:

            save_prediction(
                input_df,
                probability,
                result
            )

            st.success(
                "Prediction saved to PostgreSQL successfully!"
            )

        except Exception as e:

            st.error(
                f"Database Save Failed: {e}"
            )


# ==========================================
# 9. PREDICTION HISTORY PAGE
# ==========================================

elif page == "Prediction History":

    st.title("📋 Prediction History")

    try:

        history_df = get_prediction_history()

        if not history_df.empty:

            st.dataframe(
                history_df,
                use_container_width=True
            )

            st.divider()

            st.subheader("Prediction Summary")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Total Predictions",
                    len(history_df)
                )

            with col2:

                churn_count = (
                    history_df["prediction"] == "Churn"
                ).sum()

                st.metric(
                    "Churn Predictions",
                    int(churn_count)
                )

        else:

            st.info(
                "No prediction records found."
            )

    except Exception as e:

        st.error(
            f"Unable to load prediction history: {e}"
        )


# ==========================================
# 10. ANALYTICS PAGE
# ==========================================

elif page == "Analytics":

    st.title("📈 Customer Churn Analytics")

    try:

        history_df = get_prediction_history()

        if not history_df.empty:

            # Prediction Distribution

            st.subheader("Prediction Distribution")

            prediction_counts = (
                history_df["prediction"].value_counts()
            )

            st.bar_chart(prediction_counts)

            # Contract-wise Predictions

            st.subheader(
                "Contract-wise Churn Predictions"
            )

            contract_data = (
                history_df.groupby(
                    ["contract", "prediction"]
                )
                .size()
                .unstack(fill_value=0)
            )

            st.bar_chart(contract_data)

            # Average Churn Probability

            avg_probability = (
                history_df["churn_probability"].mean()
            )

            st.metric(
                "Average Churn Probability",
                f"{avg_probability:.2f}%"
            )

        else:

            st.info(
                "No prediction data available for analytics."
            )

    except Exception as e:

        st.error(
            f"Unable to load analytics: {e}"
        )
