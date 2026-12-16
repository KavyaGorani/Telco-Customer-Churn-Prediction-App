# 📉 Telco Customer Churn Prediction App

An end-to-end machine learning project that predicts customer churn probability and helps retention teams take action using an interactive **Streamlit** web application.

🔗 **Live Demo:** (https://telco-churn-ml-predictor.streamlit.app/)

![App Screenshot](app_image.png)


---

## 🎯 Business Problem
Acquiring a new telecom customer costs significantly more than retaining an existing one. Because churn datasets are imbalanced (~26.5% churn), optimizing for raw accuracy leads to missed churners (**False Negatives**).

This project focuses on:
1. Identifying key drivers of customer churn through Exploratory Data Analysis (EDA).
2. Building a leakage-free `scikit-learn` preprocessing and modeling pipeline.
3. Prioritizing **Recall** and **ROC-AUC** via **probability threshold tuning**, allowing business teams to adjust the sensitivity based on their retention budget.

---

## 🔍 Key EDA Insights
* **Contract Type:** Month-to-month customers churn at a drastically higher rate than 1-year or 2-year contract holders.
* **Tenure & Billing:** Customers with shorter tenure and higher monthly charges are significantly more likely to leave.
* **Services:** Customers using Fiber Optic internet or lacking Tech Support show elevated churn rates.

---

## 📊 Model Comparison
All models were evaluated using **5-fold Stratified Cross-Validation** (to preserve the ~26.5% churn ratio across folds) and tested on a 20% holdout set:

| Model | Test ROC-AUC | Churn Recall (0.50 Threshold) | Churn Precision |
| :--- | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **~0.84** | **~0.55** | **~0.65** |
| XGBoost | 0.8413 | 0.53 | 0.65 |
| Random Forest | 0.8170 | 0.48 | 0.61 |

### Why Logistic Regression + Threshold Tuning?
* **Simpler model, equal performance:** Logistic Regression matched XGBoost's ~0.84 ROC-AUC while being faster, easier to maintain, and directly interpretable for business stakeholders.
* **Threshold Tuning:** Lowering the decision threshold from the default `0.50` to `0.35` boosts Churn Recall significantly while keeping predicted probabilities well-calibrated.

---

## 🛠️ Tech Stack & Architecture
* **Data & Modeling:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `joblib`
* **Pipeline Design:** `ColumnTransformer` (`StandardScaler` for numeric features + `OneHotEncoder(drop="first", handle_unknown="ignore")` for categorical features) chained with `LogisticRegression` inside a single `Pipeline` to prevent data leakage.
* **Deployment:** `Streamlit`

---

## 📁 Project Structure
```text
├── eda_and_experiments.ipynb   # Data exploration & model benchmarking
├── train.py                    # Clean training script that exports the pipeline
├── app.py                      # Interactive Streamlit web application
├── churn_pipeline.joblib       # Saved preprocessing + model pipeline
├── dataset.csv                 # Telco customer churn dataset
├── requirements.txt            # Python dependencies
└── README.md