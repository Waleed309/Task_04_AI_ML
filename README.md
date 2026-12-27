# Task 04: End-to-End Loan Approval Prediction System

**Internship Program:** Devixo Solutions — AI/ML Internship Program  
**Intern Name:** Muhammad Waleed (`Group-B09`)  

## Project Objective
Build a complete, end-to-end machine learning web application that accepts real-world applicant inputs, processes them through a trained pipeline, predicts loan approval status with probability scores, and displays insights through an interactive **Streamlit** interface.

## Dataset Overview
* **Dataset:** Loan Approval Prediction Dataset (`45,000` rows × `14` columns, `0` duplicates)
* **Preprocessing:** Missing value imputation, duplicate removal, IQR outlier capping, feature engineering (`Loan_to_Income`, `Income_per_Exp`), `StandardScaler`, and `OneHotEncoder`
* **Split:** 80% Training (`36,000` rows) / 20% Testing (`9,000` rows) with stratification

## Model Comparison & Hyperparameter Tuning
| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Tuned)** *(Best)* | **0.9286** | **0.8979** | 0.7655 | **0.8265** | **0.9754** |
| **Random Forest** | 0.9282 | 0.8954 | **0.7665** | 0.8260 | 0.9752 |
| **Gradient Boosting** | 0.9252 | 0.8855 | 0.7620 | 0.8191 | 0.9727 |
| **Decision Tree** | 0.9208 | 0.8833 | 0.7415 | 0.8062 | 0.9580 |
| **Logistic Regression** | 0.8998 | 0.7889 | 0.7495 | 0.7687 | 0.9564 |

* **Tuning Method:** `RandomizedSearchCV` (3-fold CV, scoring = `f1`) on Random Forest
* **Best Parameters:** `{'n_estimators': 200, 'min_samples_split': 10, 'max_depth': None}`

## Features & Bonus Capabilities
* Interactive **Emerald & White** multi-page Streamlit UI (`app/app.py`)
* **Multiple Model Selection** directly from the sidebar
* **Prediction Probability** score with confidence progress bar
* **Data Visualizations Page** (target distribution, correlation heatmap, dataset preview)
* **Model Performance Page** (metrics table, confusion matrix, ROC curves, top 12 feature importances)
* Full preprocessing + model pipeline saved with **Joblib**

## Repository Structure
* `app/app.py` — Interactive Streamlit web application
* `dataset/` — Raw and cleaned loan approval datasets
* `models/` — Saved Joblib pipelines, metrics (`metrics.csv`), feature importance, and metadata (`meta.json`)
* `images/` — Confusion matrix, ROC curves, feature importance plot, and app screenshots
* `train_task4.py` — End-to-end training, tuning, evaluation, and artifact export script
* `requirements.txt` — Required Python packages

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app/app.py
