import os, json, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)

# 1. Load & Clean
df = pd.read_csv("dataset/dataset.csv")
print("Raw shape:", df.shape)
print("Duplicates removed:", df.duplicated().sum())
df = df.drop_duplicates().copy()

# Normalize column names cleanly
df.columns = [c.strip() for c in df.columns]
TARGET = "Loan Status" if "Loan Status" in df.columns else df.columns[-1]

# Handle missing values
for col in df.select_dtypes(include="number").columns:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())
for col in df.select_dtypes(exclude="number").columns:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

# Outlier capping (IQR) on numerical features
num_raw = [c for c in df.select_dtypes(include="number").columns if c != TARGET]
for col in num_raw:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    if iqr > 0:
        df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

# Feature Engineering
if "Loan Amount" in df.columns and "Person Income" in df.columns:
    df["Loan_to_Income"] = df["Loan Amount"] / (df["Person Income"] + 1)
if "Person Income" in df.columns and "Employee Experience" in df.columns:
    df["Income_per_Exp"] = df["Person Income"] / (df["Employee Experience"] + 1)

df.to_csv("dataset/cleaned_dataset.csv", index=False)

X = df.drop(columns=[TARGET])
y = df[TARGET]
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Train 4 Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = []
trained_pipes = {}

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]
    row = {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds), 4),
        "Recall": round(recall_score(y_test, preds), 4),
        "F1": round(f1_score(y_test, preds), 4),
        "ROC_AUC": round(roc_auc_score(y_test, probs), 4),
    }
    results.append(row)
    trained_pipes[name] = pipe
    joblib.dump(pipe, f"models/{name.lower().replace(' ', '_')}.joblib")

res_df = pd.DataFrame(results).sort_values("F1", ascending=False)
print("\n--- Model Comparison (Before Tuning) ---")
print(res_df.to_string(index=False))

# 3. Hyperparameter Tuning (RandomizedSearchCV on Random Forest)
rf_before = res_df[res_df["Model"] == "Random Forest"].iloc[0].to_dict()
param_dist = {
    "clf__n_estimators": [100, 150, 200],
    "clf__max_depth": [None, 12, 20],
    "clf__min_samples_split": [2, 5, 10],
}
rf_pipe = Pipeline([("prep", preprocessor), ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))])
search = RandomizedSearchCV(rf_pipe, param_dist, n_iter=6, cv=3, scoring="f1", random_state=42, n_jobs=-1)
search.fit(X_train, y_train)
best_model = search.best_estimator_
b_preds = best_model.predict(X_test)
b_probs = best_model.predict_proba(X_test)[:, 1]

rf_after = {
    "Model": "Random Forest (Tuned)",
    "Accuracy": round(accuracy_score(y_test, b_preds), 4),
    "Precision": round(precision_score(y_test, b_preds), 4),
    "Recall": round(recall_score(y_test, b_preds), 4),
    "F1": round(f1_score(y_test, b_preds), 4),
    "ROC_AUC": round(roc_auc_score(y_test, b_probs), 4),
}
print("\nBest Params:", search.best_params_)
print("Before Tuning:", rf_before)
print("After Tuning: ", rf_after)

# Save best model & metrics
joblib.dump(best_model, "models/best_model.joblib")
all_metrics = pd.concat([res_df, pd.DataFrame([rf_after])], ignore_index=True)
all_metrics.to_csv("models/metrics.csv", index=False)

meta = {
    "target": TARGET,
    "num_cols": num_cols,
    "cat_cols": cat_cols,
    "feature_cols": X.columns.tolist(),
    "best_params": search.best_params_,
    "cat_options": {c: sorted(df[c].astype(str).unique().tolist()) for c in cat_cols},
    "num_defaults": {c: float(df[c].median()) for c in num_cols},
}
with open("models/meta.json", "w") as f:
    json.dump(meta, f, indent=2)

# Save plots
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test, ax=ax, cmap="Blues")
plt.title("Confusion Matrix - Tuned Random Forest")
plt.tight_layout()
plt.savefig("images/confusion_matrix.png", dpi=200)
plt.close()

fig, ax = plt.subplots(figsize=(6, 4.5))
for name, pipe in trained_pipes.items():
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=name)
RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=ax, name="RF (Tuned)")
plt.title("ROC Curves Comparison")
plt.tight_layout()
plt.savefig("images/roc_curves.png", dpi=200)
plt.close()

# Feature Importance
ohe_names = best_model.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(cat_cols)
feat_names = np.concatenate([num_cols, ohe_names])
importances = best_model.named_steps["clf"].feature_importances_
fi = pd.DataFrame({"Feature": feat_names, "Importance": importances}).sort_values("Importance", ascending=False).head(12)
fi.to_csv("models/feature_importance.csv", index=False)

plt.figure(figsize=(8, 5))
sns.barplot(data=fi, x="Importance", y="Feature", palette="viridis")
plt.title("Top 12 Feature Importances")
plt.tight_layout()
plt.savefig("images/feature_importance.png", dpi=200)
plt.close()

print("\nDONE! Models, metrics, and plots saved.")
