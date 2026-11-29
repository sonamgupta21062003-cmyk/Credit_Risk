# 💳 Credit Risk Prediction System | Machine Learning + Streamlit

An interactive **Credit Risk Prediction System** that estimates the probability of loan default using a trained Machine Learning pipeline. The application transforms applicant and loan information into risk classifications, provides loan recommendations, stores prediction records, and presents portfolio-level analytics through an interactive Streamlit dashboard.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-8A2BE2?style=for-the-badge" />
  <img src="https://img.shields.io/badge/XGBoost-EC6B23?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white" />
  <img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" />
</p>

---

## 📌 Table of Contents

1. Project Overview
2. Business Problem
3. Project Objectives
4. Application Workflow
5. Application Features
6. Applicant Input Features
7. Feature Engineering
8. Machine Learning Prediction
9. Risk Classification Logic
10. Dashboard Visualizations
11. Detailed Application Code Walkthrough
12. SQLite Database Implementation
13. Technology Stack
14. Project Structure
15. Installation and Setup
16. Streamlit Deployment
17. Limitations
18. Future Improvements
19. Disclaimer

---

## 🎯 1. Project Overview

Credit risk assessment is an important process in lending institutions. Before approving a loan, financial organizations need to evaluate the likelihood that an applicant may fail to repay the borrowed amount.

This project implements a Machine Learning-powered application that accepts applicant and loan information, processes the input features, and generates a predicted default probability.

The predicted probability is translated into three risk categories:

- **LOW RISK:** Lower predicted probability of default.
- **MEDIUM RISK:** Requires additional assessment.
- **HIGH RISK:** Higher predicted probability of default.

The application also stores prediction records in an SQLite database and provides an analytics dashboard to examine the saved predictions.

### Main Application Components

| Component | Purpose |
|---|---|
| Machine Learning Pipeline | Generates default probability predictions |
| Feature Engineering | Creates additional applicant risk indicators |
| Streamlit Interface | Collects applicant information |
| Risk Classification | Converts probability into risk categories |
| SQLite Database | Stores prediction history |
| Analytics Dashboard | Summarizes historical prediction records |

---

## 🏦 2. Business Problem

Financial institutions face the challenge of evaluating loan applicants while managing the risk of potential defaults.

A manual assessment process can be time-consuming and may not consistently evaluate all relevant applicant characteristics.

The application demonstrates how Machine Learning can support an initial credit risk assessment by:

- Evaluating applicant demographic and financial information.
- Considering loan characteristics and credit history.
- Estimating the probability of default.
- Segmenting applicants into different risk levels.
- Providing a preliminary loan recommendation.
- Maintaining a historical record of predictions.

**Business objective:** Demonstrate a data-driven approach to credit risk assessment and provide an interactive interface for exploring applicant-level predictions and historical risk patterns.

---

## 🎯 3. Project Objectives

1. Build an interactive credit risk prediction application.
2. Integrate a previously trained Machine Learning pipeline.
3. Process numerical and categorical applicant information.
4. Create additional financial and demographic features.
5. Estimate the probability of loan default.
6. Convert predicted probabilities into risk categories.
7. Store predictions using SQLite.
8. Analyze saved predictions through dashboard visualizations.
9. Deploy the application using Streamlit Community Cloud.

---

## 🔄 4. Application Workflow

The application follows this sequence:

```text
        Applicant Information
                 |
                 v
          Loan Information
                 |
                 v
          Input Processing
                 |
                 v
          Feature Engineering
                 |
                 v
       Trained ML Pipeline
                 |
                 v
       Default Probability
                 |
                 v
        Risk Classification
                 |
          +------+------+
          |             |
          v             v
   Risk Assessment   Recommendation
          |
          v
     SQLite Database
          |
          v
    Prediction History
          |
          v
     Analytics Dashboard
```

The application uses the saved model artifact for inference. It does not retrain the model whenever a user submits a prediction.

## 📊 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand borrower characteristics, identify patterns in loan default behaviour, and examine relationships between financial variables before developing the Credit Risk Classification model.

The analysis focused on target distribution, loan-grade performance, and correlations among numerical features to identify potential risk indicators and support data-driven model development.

### 1. Loan Status Distribution

<img width="817" height="558" alt="image" src="https://github.com/user-attachments/assets/23dd635e-1d63-427f-8aed-87937d71ce1e" />


**Objective:** Analyze the distribution of default and non-default applicants to understand the target variable and identify class imbalance.

**Key Observations:**
- The dataset contains a considerably larger number of non-default applicants (`loan_status = 0`) than default applicants (`loan_status = 1`).
- The target variable exhibits class imbalance, indicating that the two classes are not equally represented.
- This imbalance is important when evaluating classification performance, as accuracy alone may not adequately reflect the model's ability to identify high-risk applicants.

**Business Insights:**

In credit risk assessment, incorrectly classifying a potential defaulter as a low-risk applicant can expose financial institutions to credit losses. Therefore, understanding the target distribution is essential when selecting evaluation metrics and assessing the model's ability to detect risky borrowers.

**Analytical Impact:** This analysis motivated the use of precision, recall, F1-score, and ROC-AUC alongside accuracy during model evaluation.

---

### 2. Loan Grade vs. Default Status

<img width="791" height="568" alt="image" src="https://github.com/user-attachments/assets/32f7680c-484a-440a-b7de-17705f0bfde3" />


**Objective:** Examine how loan grades (A–G) are distributed across default and non-default applicants.

**Key Observations:**
- Loan grades A, B, and C contain substantially more non-default applicants than default applicants.
- Grade D shows a higher count of default applicants than non-default applicants in the observed distribution.
- Grades E, F, and G have fewer observations, but their default distributions provide additional information about borrower risk.
- The distribution indicates that default behaviour varies across loan-grade categories.

**Business Insights:**

Loan grades can provide useful information for evaluating borrower creditworthiness. Understanding how default cases are distributed across grades can help lenders identify categories that may require additional verification, closer monitoring, or more careful lending decisions.

**Analytical Impact:** Loan grade was retained as a categorical predictor during model development and encoded through the preprocessing pipeline.

*Note: This visualization compares applicant counts, not default percentages. A separate default-rate analysis by loan grade would be needed to make a fair comparison of risk across categories.*

---

### 3. Numerical Feature Correlation Analysis

<img width="1206" height="851" alt="image" src="https://github.com/user-attachments/assets/d83cb2da-e150-47b3-8b77-f2c24e6b4a72" />


**Objective:** Investigate relationships among numerical features and identify variables associated with loan default behaviour.

**Key Observations:**

| Feature Relationship | Correlation | Interpretation |
|---|---:|---|
| Age vs. Credit History Length | 0.86 | Strong positive relationship |
| Loan Amount vs. LoanBurden | 0.58 | Moderate positive relationship |
| Loan Amount vs. Loan Percent Income | 0.57 | Moderate positive relationship |
| Interest Rate vs. Loan Status | 0.32 | Positive relationship |
| Loan Percent Income vs. Loan Status | 0.38 | Positive relationship |
| LoanBurden vs. Loan Status | 0.39 | Positive relationship |
| Person Income vs. Loan Status | -0.15 | Weak negative relationship |

**Business Insights:**

- **Credit History:** Age and credit history length show a strong positive relationship, suggesting that older applicants tend to have longer credit histories.
- **Loan Exposure:** Loan amount is positively associated with loan burden, highlighting the importance of assessing borrowing relative to income.
- **Interest Rate:** A positive correlation with loan status indicates an association between higher interest rates and default cases in this dataset.
- **Repayment Capacity:** Loan burden and loan percentage of income show positive associations with default status, making them relevant variables for further risk analysis.
- **Income:** The weak negative relationship suggests that higher income is associated with a slightly lower incidence of the positive target class.

**Analytical Impact:** Correlation analysis helped assess numerical feature relationships and provided insights for feature engineering and model development.

*Note: Correlation measures linear association and does not establish causation. LoanBurden and loan_percent_income are effectively equivalent ratio features in this project, so their redundancy should be considered during feature selection.*

---

### Overall EDA Findings

The EDA established several important observations relevant to credit risk assessment:

1. The target variable is imbalanced, making class-sensitive evaluation important.
2. Default distributions differ across loan-grade categories.
3. Loan burden, loan-to-income ratio, and interest rate show positive associations with the target variable.
4. Age and credit history length are strongly correlated.
5. Highly correlated engineered features require consideration during model optimization.

**Conclusion:** The EDA provided a foundation for feature engineering, preprocessing, and supervised classification. These findings informed the subsequent development of an end-to-end XGBoost-based Credit Risk Classification pipeline.
## 📝 5. Application Features

### A. Applicant Information

The application collects:

- Applicant age
- Annual income
- Employment length
- Home ownership
- Previous default history
- Credit history length

These inputs provide demographic, financial and credit-related information for the model.

### B. Loan Information

The user provides:

- Loan amount
- Interest rate
- Loan grade
- Loan intent

The application also calculates the loan-to-income ratio automatically.

### C. Automated Prediction

After form submission, the application:

1. Processes applicant inputs.
2. Calculates engineered features.
3. Constructs a Pandas DataFrame.
4. Sends the input to the saved ML pipeline.
5. Retrieves the predicted default probability.
6. Assigns a risk category.
7. Displays a recommendation.
8. Saves the prediction to SQLite.

### D. Prediction History

Every successfully generated prediction is stored in the database for later examination.

### E. Portfolio Analytics

The analytics page summarizes saved prediction records using KPI metrics and bar charts.

---

## 🧩 6. Applicant Input Features

The application constructs a model input containing 14 features.

| Feature | Description | Type |
|---|---|---|
| `person_age` | Applicant age | Numerical |
| `person_income` | Annual income | Numerical |
| `person_home_ownership` | Housing ownership status | Categorical |
| `person_emp_length` | Employment duration | Numerical |
| `loan_intent` | Purpose of the loan | Categorical |
| `loan_grade` | Loan grade | Categorical |
| `loan_amnt` | Requested loan amount | Numerical |
| `loan_int_rate` | Loan interest rate | Numerical |
| `loan_percent_income` | Loan amount relative to income | Numerical |
| `cb_person_default_on_file` | Previous default indicator | Categorical |
| `cb_person_cred_hist_length` | Credit history duration | Numerical |
| `LoanBurden` | Loan amount relative to annual income | Engineered |
| `IncomeCategory` | Income-based classification | Engineered |
| `AgeGroup` | Age-based classification | Engineered |

The categorical and numerical values are passed to the saved model pipeline. The pipeline's preprocessing must remain consistent with the preprocessing used during model training.

---

## ⚙️ 7. Feature Engineering

Feature engineering converts raw input values into additional indicators that can help represent an applicant's financial and demographic profile.

### A. Loan Burden

Formula:

```python
LoanBurden = loan_amnt / person_income
```

This represents the loan amount relative to annual income.

**Business interpretation:** A larger ratio indicates a larger requested loan relative to the applicant's income.

### B. Income Category

Applicants are classified using the following income ranges:

| Annual Income | Category |
|---|---|
| Up to ₹30,000 | Low |
| ₹30,001–₹70,000 | Medium |
| ₹70,001–₹150,000 | High |
| Above ₹150,000 | Very High |

### C. Age Group

Applicants are categorized into age segments:

| Age | Group |
|---|---|
| 18–25 | 18-25 |
| 26–35 | 26-35 |
| 36–50 | 36-50 |
| Above 50 | 50+ |

These features are calculated before passing the input DataFrame to the model.

**Important:** These engineered feature definitions must match the definitions used when training the serialized pipeline.

---

## 🤖 8. Machine Learning Prediction

The application loads the serialized model artifact:

```python
pipeline = joblib.load("credit_risk_pipeline.pkl")
```

The saved pipeline is used to generate predictions without retraining the model during application execution.

### Prediction Process

**Step 1 — Input preparation**

Applicant information is converted into a Pandas DataFrame.

**Step 2 — Feature validation**

The application checks the available model feature names or expected feature count when exposed by the pipeline.

**Step 3 — Probability prediction**

```python
probabilities = pipeline.predict_proba(input_df)
```

The application retrieves the probability associated with class `1`.

The current application treats class `1` as the default class. This interpretation must match the target encoding used during model training.

**Step 4 — Risk assessment**

The predicted probability is compared with the application's configured risk thresholds.

**Step 5 — Result generation**

The application displays:

- Default probability
- Risk level
- Loan amount
- Recommendation

No model accuracy or ROC-AUC value is reported here because a verified model evaluation report is not included with the current application files.

---

## 🚦 9. Risk Classification Logic

The application uses the following probability thresholds:

| Default Probability | Risk Category | Application Recommendation |
|---|---|---|
| Below 30% | LOW | Approve Loan |
| 30% to below 70% | MEDIUM | Manual Review Required |
| 70% or above | HIGH | Reject Loan |

### Business Interpretation

**LOW RISK**

The model estimates a lower probability of default. The application displays an approval recommendation.

**MEDIUM RISK**

The predicted probability falls within the intermediate range. The application recommends additional manual assessment.

**HIGH RISK**

The predicted probability exceeds the high-risk threshold. The application displays a rejection recommendation.

These are application-level decision rules, not a validated lending policy. Real credit decisions require additional validation, regulatory controls and human oversight.

---

## 📊 10. Dashboard Visualizations

The application includes prediction outputs, a historical records table and analytics visualizations.

### Visualization 1 — Credit Risk Assessment

**Visual type:** KPI metrics + probability progress bar + status message.

**Displayed metrics:**

- Default Probability
- Risk Level
- Loan Amount

**How it works:**

The model generates a probability, which is displayed as a percentage. The risk category is shown through a status message, and a progress bar visually represents the predicted probability.

**Business value:**

Allows users to review an individual applicant's predicted risk and recommendation without examining raw model output.

---

### Visualization 2 — Risk Distribution

**Visual type:** Bar chart.

**Metric:** Number of saved predictions by risk category.

**X-axis:** Risk category — LOW, MEDIUM, HIGH.

**Y-axis:** Prediction count.

**Business questions answered:**

- How many applicants fall into each risk category?
- Which risk category occurs most frequently?
- What proportion of saved predictions requires additional review?

**Business value:**

Provides a quick overview of the risk composition of the recorded prediction sample.

---

### Visualization 3 — Average Default Probability by Loan Grade

**Visual type:** Bar chart.

**Category:** Loan grade.

**Measure:** Average predicted default probability.

**X-axis:** Loan grade.

**Y-axis:** Average default probability.

**Calculation:**

```python
history.groupby("loan_grade")["risk_probability"].mean()
```

**Business questions answered:**

- How does predicted default probability vary across loan grades?
- Which loan grades have higher average predicted risk in the recorded sample?
- Are there differences in model predictions across grade categories?

**Business value:**

Helps users explore how predicted risk varies across loan-grade groups.

---

### Visualization 4 — Average Default Probability by Loan Intent

**Visual type:** Bar chart.

**Category:** Loan purpose.

**Measure:** Average predicted default probability.

**X-axis:** Loan intent.

**Y-axis:** Average default probability.

**Calculation:**

```python
history.groupby("loan_intent")["risk_probability"].mean()
```

The chart is sorted by average predicted probability in descending order.

**Business questions answered:**

- Which loan purposes have higher average predicted risk?
- How does predicted risk differ across loan purposes?
- Which categories may require closer examination?

**Business value:**

Supports exploratory comparison of predicted risk across different loan purposes.

**Important interpretation:** These charts summarize the application's saved predictions, not independently verified historical default outcomes. They should not be interpreted as actual default rates.

---

### Visualization 5 — Prediction History Table

**Visual type:** Interactive data table.

**Displayed columns:**

| Column | Description |
|---|---|
| `id` | Prediction record identifier |
| `person_age` | Applicant age |
| `person_income` | Annual income |
| `loan_amount` | Loan amount |
| `loan_grade` | Loan grade |
| `loan_intent` | Loan purpose |
| `risk_probability` | Predicted probability |
| `risk_level` | Assigned risk category |

**Business value:**

Maintains a record of previous predictions and allows users to examine applicant-level outputs.

---

## 🧠 11. Detailed Application Code Walkthrough

The application is organized into the following functional sections.

### Section 1 — Importing Libraries

```python
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
```

- `sqlite3`: Database creation, insertion and retrieval.
- `Path`: Reliable file-path management.
- `joblib`: Loading the saved ML pipeline.
- `pandas`: Creating and analyzing DataFrames.
- `streamlit`: Building the interactive web application.

### Section 2 — Page Configuration

```python
st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="💳",
    layout="wide"
)
```

Configures the application title, icon and wide layout.

### Section 3 — Model Loading

```python
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)
```

Loads and caches the serialized model to avoid unnecessary repeated loading.

### Section 4 — Database Connection

```python
def get_connection():
    return sqlite3.connect(DB_PATH)
```

Creates a reusable SQLite connection.

### Section 5 — Database Table Creation

```sql
CREATE TABLE IF NOT EXISTS predictions
```

Creates a prediction table containing applicant details, predicted probability and risk classification.

### Section 6 — Saving Predictions

```python
INSERT INTO predictions
```

Stores the prediction record using parameterized SQL values.

### Section 7 — Navigation

```python
page = st.sidebar.radio(
    "Navigation",
    ["Prediction", "History", "Analytics"]
)
```

Creates three application sections.

### Section 8 — Prediction Form

Uses `st.form()`, `st.number_input()` and `st.selectbox()` to collect applicant and loan information.

The form ensures the complete input is submitted together.

### Section 9 — Feature Engineering

Calculates:

- LoanBurden
- IncomeCategory
- AgeGroup
- Loan-to-income ratio

These values are added to the model input DataFrame.

### Section 10 — Model Feature Validation

Checks the model's expected feature names or feature count, where available.

This helps identify missing inputs and feature-order mismatches before prediction.

### Section 11 — Model Inference

```python
pipeline.predict_proba(input_df)
```

Generates the probability output using the saved model.

### Section 12 — Risk Classification

Applies the configured probability thresholds to determine LOW, MEDIUM or HIGH risk.

### Section 13 — Prediction Result

Uses Streamlit metrics, progress bars and status messages to present the result.

### Section 14 — Database Storage

Calls the database insertion function after a successful prediction.

### Section 15 — Prediction History

Retrieves saved records through:

```sql
SELECT * FROM predictions
ORDER BY id DESC
```

Displays the results in a Streamlit data table.

### Section 16 — Analytics Dashboard

Uses Pandas aggregation and Streamlit bar charts to summarize prediction records.

---

## 🗄️ 12. SQLite Database Implementation

The application uses SQLite for lightweight local prediction storage.

### Database Table: `predictions`

| Field | Data Type | Purpose |
|---|---|---|
| `id` | INTEGER | Primary key |
| `person_age` | INTEGER | Applicant age |
| `person_income` | REAL | Annual income |
| `loan_amount` | REAL | Loan amount |
| `loan_grade` | TEXT | Loan grade |
| `loan_intent` | TEXT | Loan purpose |
| `risk_probability` | REAL | Predicted probability |
| `risk_level` | TEXT | Risk classification |

### Database Operations

- `CREATE TABLE`: Initializes the prediction table.
- `INSERT INTO`: Saves a prediction.
- `SELECT`: Retrieves prediction history.
- Pandas `groupby()`: Aggregates saved records for analytics.

The application uses Python's SQLite interface rather than a separate MySQL database server.

---

## 🛠️ 13. Technology Stack

| Technology | Application |
|---|---|
| Python | Core application logic |
| Streamlit | Interactive web interface |
| Pandas | Input preparation and analytics |
| NumPy | Numerical computing dependency |
| Scikit-learn | ML pipeline compatibility |
| XGBoost | Model runtime dependency |
| Joblib | Serialized model loading |
| SQLite | Prediction record storage |
| SQL | Database operations |
| Git & GitHub | Version control |
| Streamlit Community Cloud | Application hosting |

---

## 📁 14. Project Structure

```text
Credit_Risk/
│
├── app.py
│   └── Main Streamlit application
│
├── credit_risk_pipeline.pkl
│   └── Serialized Machine Learning pipeline
│
├── credit_risk.db
│   └── SQLite database created at runtime
│
├── requirements.txt
│   └── Python dependencies
│
├── .gitignore
│   └── Git exclusion rules
│
└── basic_CNN.ipynb
    └── Separate notebook; not used by the credit risk application
```

---

## 🚀 15. Installation and Setup

### Step 1 — Clone Repository

```bash
git clone https://github.com/sonamgupta21062003-cmyk/Credit_Risk.git
```

### Step 2 — Navigate to Project

```bash
cd Credit_Risk
```

### Step 3 — Create Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5 — Run the Application

```bash
streamlit run app.py
```

The application will open locally in your browser.

---

## ☁️ 16. Streamlit Deployment

The application is configured for deployment through Streamlit Community Cloud.

Deployment requirements:

1. Connect the GitHub repository to Streamlit Community Cloud.
2. Select the repository and deployment branch.
3. Set `app.py` as the application entry point.
4. Install dependencies from `requirements.txt`.
5. Ensure `credit_risk_pipeline.pkl` is available at the repository root.
6. Deploy and verify the prediction workflow.

### Dependency Configuration

The current dependency file includes:

```text
streamlit
pandas
numpy
joblib
scikit-learn==1.8.0
xgboost
```

The Scikit-learn version is pinned to match the version recorded in the saved model artifact. XGBoost is required by the serialized model.

---

## ⚠️ 17. Limitations and Considerations

1. **Model evaluation:** Accuracy, precision, recall, F1-score and ROC-AUC should be documented from the actual held-out evaluation results before making performance claims.
2. **Training reproducibility:** The current application repository does not contain a verified end-to-end credit-risk model training notebook or documented dataset source.
3. **Risk thresholds:** The 30% and 70% thresholds are application rules and have not been established here as statistically optimized business thresholds.
4. **Target encoding:** Class `1` is interpreted as default by the application. This must be checked against the model's training target definition.
5. **Feature consistency:** Engineered features and input preprocessing must match the training pipeline.
6. **Database persistence:** The local SQLite database on Streamlit Cloud should not be treated as permanent storage. A persistent external database is preferable for production.
7. **Fairness and explainability:** A production lending system requires fairness evaluation, model explainability, monitoring and regulatory review.

---

## 🔮 18. Future Improvements

- Add a documented model-training and evaluation notebook.
- Include a verified dataset source and data dictionary.
- Report ROC-AUC, precision, recall, F1-score and confusion matrix.
- Add SHAP-based model explainability.
- Introduce probability calibration and threshold optimization.
- Add fairness assessment across relevant applicant groups.
- Integrate persistent cloud database storage.
- Add prediction filtering and downloadable reports.
- Add model monitoring and data-drift detection.
- Improve analytics with additional historical trend visualizations.

## 🌐 Live Application

**Live Demo:** [(https://creditrisk-xb2rqfnfefrvvgerqqgnfh.streamlit.app/)]

<img width="1912" height="816" alt="image" src="https://github.com/user-attachments/assets/6c962ef7-975f-407b-8ac1-ab0bc995df9e" />


**GitHub Repository:** https://github.com/sonamgupta21062003-cmyk/Credit_Risk

## ⚖️ 19. Disclaimer

This project is an educational Machine Learning demonstration. Its predictions and approval recommendations are not financial advice or a substitute for professional underwriting.

The displayed probabilities and risk categories should not be used to make real lending decisions without independent model validation, fairness testing, regulatory compliance and appropriate human oversight.



## 👩‍💻 Author

**Sonam Gupta**

Aspiring Data Analyst | Machine Learning | Python | Power BI | SQL

GitHub: https://github.com/sonamgupta21062003-cmyk

LinkedIn: https://www.linkedin.com/in/sonam-gupta-a5a9b6402/
