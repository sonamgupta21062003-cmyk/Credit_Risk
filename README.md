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

## 🌐 Live Application

**Live Demo:** Add your Streamlit Community Cloud URL here.

**GitHub Repository:** https://github.com/sonamgupta21062003-cmyk/Credit_Risk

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

EDA was performed to understand applicant characteristics, loan patterns, financial distributions, and relationships between important variables before applying machine learning.

### 1. Loan Default Distribution

![Loan Default Distribution](assets/eda_target_distribution.png)

**What this visualization shows:**  
The distribution of applicants across the target classes.

**Business interpretation:**  
This analysis helps identify whether the dataset has a class imbalance between default and non-default applicants.

**Why it matters:**  
Class imbalance can affect model performance and should be considered during model evaluation.

### 2. Loan Amount Distribution

![Loan Amount Distribution](assets/eda_loan_amount.png)

**What this visualization shows:**  
The distribution of loan amounts requested by applicants.

**Business interpretation:**  
This helps understand the range and concentration of loan requests.

**Why it matters:**  
Loan amount is an important financial variable when evaluating applicant risk.

### 3. Applicant Income Distribution

![Applicant Income Distribution](assets/eda_income_distribution.png)

**What this visualization shows:**  
The distribution of applicant income.

**Business interpretation:**  
This helps understand income variation across applicants and identify unusually high or low values.

**Why it matters:**  
Income is relevant when assessing an applicant's capacity to repay a loan.

### 4. Loan Grade Analysis

![Loan Grade Analysis](assets/eda_loan_grade.png)

**What this visualization shows:**  
The distribution of applicants across different loan grades.

**Business interpretation:**  
This provides an overview of the credit-grade composition of the dataset.

**Why it matters:**  
Loan grade can help the model identify patterns associated with different levels of credit risk.

### 5. Correlation Analysis

![Correlation Heatmap](assets/eda_correlation_heatmap.png)

**What this visualization shows:**  
The correlation between numerical variables.

**Business interpretation:**  
This helps identify linear relationships between financial and applicant-related variables.

**Why it matters:**  
Correlation analysis supports feature understanding and helps identify potentially related predictors.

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

---

## ⚖️ 19. Disclaimer

This project is an educational Machine Learning demonstration. Its predictions and approval recommendations are not financial advice or a substitute for professional underwriting.

The displayed probabilities and risk categories should not be used to make real lending decisions without independent model validation, fairness testing, regulatory compliance and appropriate human oversight.



## 👩‍💻 Author

**Sonam Gupta**

Aspiring Data Analyst | Machine Learning | Python | Power BI | SQL

GitHub: https://github.com/sonamgupta21062003-cmyk

LinkedIn: https://www.linkedin.com/in/sonam-gupta-a5a9b6402/
