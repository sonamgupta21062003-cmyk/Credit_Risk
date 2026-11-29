
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="💳",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "credit_risk_pipeline.pkl"
DB_PATH = BASE_DIR / "credit_risk.db"


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}"
        )

    return joblib.load(MODEL_PATH)


try:
    pipeline = load_model()
except Exception as error:
    st.error("The credit risk model could not be loaded.")
    st.exception(error)
    st.stop()


# =========================================================
# DATABASE FUNCTIONS
# =========================================================

def get_connection():
    return sqlite3.connect(DB_PATH)


def create_table():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                person_age INTEGER,

                person_income REAL,

                loan_amount REAL,

                loan_grade TEXT,

                loan_intent TEXT,

                risk_probability REAL,

                risk_level TEXT

            )
        """)


def save_prediction(
    age,
    income,
    amount,
    grade,
    intent,
    probability,
    risk
):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO predictions (

                person_age,
                person_income,
                loan_amount,
                loan_grade,
                loan_intent,
                risk_probability,
                risk_level

            )

            VALUES (?, ?, ?, ?, ?, ?, ?)

        """, (
            age,
            income,
            amount,
            grade,
            intent,
            probability,
            risk
        ))


def get_history():

    with get_connection() as conn:

        return pd.read_sql_query(
            "SELECT * FROM predictions ORDER BY id DESC",
            conn
        )


create_table()


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("💳 Credit Risk Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Prediction",
        "History",
        "Analytics"
    ]
)


# =========================================================
# PREDICTION PAGE
# =========================================================

if page == "Prediction":

    st.title("💳 Credit Risk Prediction System")

    st.write(
        "Enter applicant and loan details to estimate "
        "the probability of credit default."
    )

    # -----------------------------------------------------
    # INPUT FORM
    # -----------------------------------------------------

    with st.form("credit_risk_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Applicant Information")

            person_age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

            person_income = st.number_input(
                "Annual Income",
                min_value=1000,
                max_value=1000000,
                value=50000
            )

            person_emp_length = st.number_input(
                "Employment Length",
                min_value=0,
                max_value=50,
                value=5
            )

            person_home_ownership = st.selectbox(
                "Home Ownership",
                [
                    "RENT",
                    "OWN",
                    "MORTGAGE",
                    "OTHER"
                ]
            )

            cb_person_default_on_file = st.selectbox(
                "Previous Default",
                [
                    "N",
                    "Y"
                ]
            )

        with col2:

            st.subheader("Loan Information")

            loan_amnt = st.number_input(
                "Loan Amount",
                min_value=1000,
                max_value=500000,
                value=10000
            )

            loan_int_rate = st.number_input(
                "Interest Rate (%)",
                min_value=1.0,
                max_value=40.0,
                value=10.0
            )

            cb_person_cred_hist_length = st.number_input(
                "Credit History Length",
                min_value=1,
                max_value=50,
                value=5
            )

            loan_intent = st.selectbox(
                "Loan Intent",
                [
                    "EDUCATION",
                    "MEDICAL",
                    "VENTURE",
                    "PERSONAL",
                    "DEBTCONSOLIDATION",
                    "HOMEIMPROVEMENT"
                ]
            )

            loan_grade = st.selectbox(
                "Loan Grade",
                [
                    "A",
                    "B",
                    "C",
                    "D",
                    "E",
                    "F",
                    "G"
                ]
            )

        # Derived ratio is calculated automatically.
        loan_percent_income = loan_amnt / person_income

        st.info(
            f"Loan-to-income ratio: "
            f"{loan_percent_income:.2%}"
        )

        submitted = st.form_submit_button(
            "Predict Credit Risk",
            use_container_width=True
        )

    # -----------------------------------------------------
    # PREDICTION LOGIC
    # -----------------------------------------------------

    if submitted:

        # Engineered feature: Loan Burden
        loan_burden = loan_amnt / max(person_income, 1)

        # Engineered feature: Income Category
        if person_income <= 30000:
            income_category = "Low"

        elif person_income <= 70000:
            income_category = "Medium"

        elif person_income <= 150000:
            income_category = "High"

        else:
            income_category = "Very High"

        # Engineered feature: Age Group
        if person_age <= 25:
            age_group = "18-25"

        elif person_age <= 35:
            age_group = "26-35"

        elif person_age <= 50:
            age_group = "36-50"

        else:
            age_group = "50+"

        # -------------------------------------------------
        # MODEL INPUT DATAFRAME
        # -------------------------------------------------

        input_data = {

            "person_age": [person_age],

            "person_income": [person_income],

            "person_home_ownership": [
                person_home_ownership
            ],

            "person_emp_length": [
                person_emp_length
            ],

            "loan_intent": [loan_intent],

            "loan_grade": [loan_grade],

            "loan_amnt": [loan_amnt],

            "loan_int_rate": [loan_int_rate],

            "loan_percent_income": [
                loan_percent_income
            ],

            "cb_person_default_on_file": [
                cb_person_default_on_file
            ],

            "cb_person_cred_hist_length": [
                cb_person_cred_hist_length
            ],

            "LoanBurden": [loan_burden],

            "IncomeCategory": [income_category],

            "AgeGroup": [age_group]

        }

        input_df = pd.DataFrame(input_data)

        # -------------------------------------------------
        # VALIDATE MODEL FEATURE CONTRACT
        # -------------------------------------------------

        if hasattr(pipeline, "feature_names_in_"):

            expected_features = list(
                pipeline.feature_names_in_
            )

            missing_features = [
                col for col in expected_features
                if col not in input_df.columns
            ]

            if missing_features:

                st.error(
                    "The application inputs do not match "
                    "the model's trained features."
                )

                st.write(
                    "Missing model features:",
                    missing_features
                )

                st.stop()

            # Preserve the exact feature order used in training.
            input_df = input_df[expected_features]

        elif hasattr(pipeline, "n_features_in_"):

            if input_df.shape[1] != pipeline.n_features_in_:

                st.error(
                    "The number of input features does not "
                    "match the trained model."
                )

                st.write(
                    "Expected:",
                    pipeline.n_features_in_
                )

                st.write(
                    "Received:",
                    input_df.shape[1]
                )

                st.stop()

        # -------------------------------------------------
        # MODEL PREDICTION
        # -------------------------------------------------

        try:

            if not hasattr(pipeline, "predict_proba"):

                raise AttributeError(
                    "The loaded model does not support "
                    "predict_proba()."
                )

            if not hasattr(pipeline, "classes_"):

                raise AttributeError(
                    "The model does not expose its class labels."
                )

            classes = list(pipeline.classes_)

            if 1 not in classes:

                raise ValueError(
                    "The model does not contain class 1. "
                    "Verify which class represents credit default."
                )

            positive_class_index = classes.index(1)

            probabilities = pipeline.predict_proba(
                input_df
            )[0]

            probability = float(
                probabilities[positive_class_index]
            )

            if not 0 <= probability <= 1:

                raise ValueError(
                    "The model returned an invalid probability."
                )

        except Exception as error:

            st.error("Prediction could not be completed.")

            st.exception(error)

            st.stop()

        # -------------------------------------------------
        # RISK CLASSIFICATION
        # -------------------------------------------------

        if probability < 0.30:

            risk = "LOW"

            recommendation = "Approve Loan"

            st.success("Risk Level: LOW")

        elif probability < 0.70:

            risk = "MEDIUM"

            recommendation = "Manual Review Required"

            st.warning("Risk Level: MEDIUM")

        else:

            risk = "HIGH"

            recommendation = "Reject Loan"

            st.error("Risk Level: HIGH")

        # -------------------------------------------------
        # DISPLAY RESULTS
        # -------------------------------------------------

        st.subheader("Credit Risk Assessment")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Default Probability",
            f"{probability:.2%}"
        )

        c2.metric(
            "Risk Level",
            risk
        )

        c3.metric(
            "Loan Amount",
            f"₹{loan_amnt:,.0f}"
        )

        st.progress(probability)

        st.write(
            "**Recommendation:**",
            recommendation
        )

        # -------------------------------------------------
        # SAVE PREDICTION
        # -------------------------------------------------

        try:

            save_prediction(
                person_age,
                person_income,
                loan_amnt,
                loan_grade,
                loan_intent,
                probability,
                risk
            )

            st.success(
                "Prediction successfully saved to history."
            )

        except Exception as error:

            st.error(
                "Prediction was generated, but could not "
                "be saved to the database."
            )

            st.exception(error)


# =========================================================
# HISTORY PAGE
# =========================================================

elif page == "History":

    st.title("📋 Prediction History")

    history = get_history()

    if not history.empty:

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Total Predictions",
            len(history)
        )

    else:

        st.info(
            "No prediction history found. "
            "Generate your first prediction."
        )


# =========================================================
# ANALYTICS PAGE
# =========================================================

elif page == "Analytics":

    st.title("📊 Credit Risk Analytics")

    history = get_history()

    if not history.empty:

        # -------------------------------------------------
        # KPI METRICS
        # -------------------------------------------------

        total_predictions = len(history)

        average_probability = (
            history["risk_probability"].mean()
        )

        high_risk_count = (
            history["risk_level"] == "HIGH"
        ).sum()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Predictions",
            total_predictions
        )

        c2.metric(
            "Average Default Probability",
            f"{average_probability:.2%}"
        )

        c3.metric(
            "High Risk Applicants",
            int(high_risk_count)
        )

        # -------------------------------------------------
        # RISK DISTRIBUTION
        # -------------------------------------------------

        st.subheader("Risk Distribution")

        risk_distribution = (
            history["risk_level"]
            .value_counts()
            .reindex(
                ["LOW", "MEDIUM", "HIGH"],
                fill_value=0
            )
        )

        st.bar_chart(risk_distribution)

        # -------------------------------------------------
        # LOAN GRADE ANALYSIS
        # -------------------------------------------------

        st.subheader("Average Default Probability by Loan Grade")

        grade_df = (
            history.groupby("loan_grade")[
                "risk_probability"
            ]
            .mean()
            .sort_index()
        )

        st.bar_chart(grade_df)

        # -------------------------------------------------
        # LOAN INTENT ANALYSIS
        # -------------------------------------------------

        st.subheader("Average Default Probability by Loan Intent")

        intent_df = (
            history.groupby("loan_intent")[
                "risk_probability"
            ]
            .mean()
            .sort_values(ascending=False)
        )

        st.bar_chart(intent_df)

    else:

        st.info(
            "Analytics will appear after the first prediction."
        )
