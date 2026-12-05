import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    RocCurveDisplay
)
from sklearn.cluster import KMeans


# --------------------------------------------------
# 1. DATASET PATH
# --------------------------------------------------

DATA = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

if not os.path.exists(DATA):
    raise FileNotFoundError(
        f"Dataset not found at {DATA}. "
        "Upload the Telco Customer Churn CSV into the data folder."
    )

os.makedirs("artifacts", exist_ok=True)


# --------------------------------------------------
# 2. PREPROCESSING FUNCTION
# --------------------------------------------------

def preprocessor(X):

    nums = X.select_dtypes(include="number").columns.tolist()
    cats = X.select_dtypes(exclude="number").columns.tolist()

    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", num, nums),
        ("cat", cat, cats)
    ])


# --------------------------------------------------
# 3. MODEL EVALUATION FUNCTION
# --------------------------------------------------

def score(model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities))
    }


# --------------------------------------------------
# 4. LOAD AND CLEAN DATA
# --------------------------------------------------

df = pd.read_csv(DATA)

print("Original Dataset Shape:", df.shape)

if "customerID" in df.columns:
    df = df.drop(columns="customerID")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
}).astype(int)

X = df.drop(columns="Churn")
y = df["Churn"]

print("\nChurn Distribution:")
print(y.value_counts())


# --------------------------------------------------
# 5. TRAIN TEST SPLIT
# --------------------------------------------------

Xtr, Xte, ytr, yte = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


# --------------------------------------------------
# 6. MODEL COMPARISON
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}

results = {}

for name, estimator in models.items():

    pipe = Pipeline([
        ("prep", preprocessor(Xtr)),
        ("model", estimator)
    ])

    pipe.fit(Xtr, ytr)

    results[name] = score(pipe, Xte, yte)


# --------------------------------------------------
# 7. HYPERPARAMETER TUNING
# --------------------------------------------------

lr = Pipeline([
    ("prep", preprocessor(Xtr)),
    ("model", LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ))
])

grid = GridSearchCV(
    lr,
    {
        "model__C": [0.01, 0.1, 1, 10]
    },
    scoring="f1",
    cv=StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    ),
    n_jobs=-1
)

grid.fit(Xtr, ytr)

best = grid.best_estimator_

results["Tuned Logistic Regression"] = score(
    best, Xte, yte
)

results["Tuned Logistic Regression"]["best_params"] = grid.best_params_


# --------------------------------------------------
# 8. DISPLAY MODEL RESULTS
# --------------------------------------------------

print("\nMODEL COMPARISON RESULTS")

print(json.dumps(results, indent=4))

with open("artifacts/model_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        yte,
        best.predict(Xte),
        target_names=["No Churn", "Churn"]
    )
)


# --------------------------------------------------
# 9. SAVE BEST MODEL
# --------------------------------------------------

joblib.dump(
    best,
    "artifacts/tuned_logistic_regression.joblib"
)


# --------------------------------------------------
# 10. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    yte,
    best.predict(Xte)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix - Tuned Logistic Regression")
plt.tight_layout()

plt.savefig(
    "artifacts/confusion_matrix.png",
    dpi=160
)

plt.show()
plt.close()


# --------------------------------------------------
# 11. ROC CURVE
# --------------------------------------------------

y_prob = best.predict_proba(Xte)[:, 1]

fpr, tpr, thresholds = roc_curve(yte, y_prob)

auc_value = roc_auc_score(yte, y_prob)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {auc_value:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Tuned Logistic Regression")
plt.legend()

plt.tight_layout()

plt.savefig(
    "artifacts/roc_curve.png",
    dpi=160
)

plt.show()
plt.close()


# --------------------------------------------------
# 12. FEATURE IMPORTANCE
# --------------------------------------------------

feature_names = best.named_steps["prep"].get_feature_names_out()

coefficients = best.named_steps["model"].coef_[0]

importance_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients,
    "importance": np.abs(coefficients)
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

importance_df.to_csv(
    "artifacts/feature_importance.csv",
    index=False
)

top_features = importance_df.head(15).sort_values(
    by="importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["feature"],
    top_features["importance"]
)

plt.xlabel("Absolute Logistic Regression Coefficient")
plt.ylabel("Features")
plt.title("Top 15 Feature Importance - Customer Churn")

plt.tight_layout()

plt.savefig(
    "artifacts/feature_importance.png",
    dpi=160
)

plt.show()
plt.close()


# --------------------------------------------------
# 13. CUSTOMER SEGMENTATION USING K-MEANS
# --------------------------------------------------

numeric = X.select_dtypes(include="number")

if len(numeric.columns):

    arr = SimpleImputer(
        strategy="median"
    ).fit_transform(numeric)

    arr = StandardScaler().fit_transform(arr)

    labels = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    ).fit_predict(arr)

    summary = pd.DataFrame({
        "segment": labels,
        "churn": y.to_numpy()
    }).groupby("segment").agg(
        customers=("churn", "size"),
        churn_rate=("churn", "mean")
    ).reset_index()

    summary["churn_rate_percentage"] = (
        summary["churn_rate"] * 100
    ).round(2)

    summary.to_csv(
        "artifacts/segment_summary.csv",
        index=False
    )

    print("\nCUSTOMER SEGMENT SUMMARY")

    print(summary)


# --------------------------------------------------
# 14. FINAL OUTPUT
# --------------------------------------------------

print("\nPROJECT EXECUTION COMPLETED SUCCESSFULLY!")

print("\nGenerated Files:")

for file in sorted(os.listdir("artifacts")):
    print("-", file)
