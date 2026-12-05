# Customer Churn Prediction & Customer Segmentation

## Project Overview

This project focuses on predicting customer churn and identifying customer segments using Machine Learning techniques. It analyzes customer information, compares multiple classification algorithms, performs hyperparameter tuning, and applies K-Means clustering to identify customer groups with different churn patterns.

The project also includes model evaluation visualizations and feature importance analysis to understand factors associated with customer churn.

## Objectives

- Analyze customer data and understand churn distribution.
- Build and compare multiple Machine Learning classification models.
- Improve model performance using hyperparameter tuning.
- Identify important features associated with customer churn.
- Segment customers using K-Means clustering.
- Generate visualizations to evaluate model performance.

## Dataset

- **Dataset:** Telco Customer Churn
- **Total Records:** 7,043
- **Total Features:** 21
- **Target Variable:** Churn
- **Non-Churn Customers:** 5,174
- **Churn Customers:** 1,869

The dataset contains customer demographics, account information, subscribed services, billing details, and churn status.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib
- **Machine Learning:** Scikit-learn
- **Model Persistence:** Joblib
- **Development Environment:** Jupyter Notebook / VS Code
- **Version Control:** Git and GitHub

## Machine Learning Workflow

### 1. Data Preprocessing
- Removed unnecessary customer ID column.
- Converted TotalCharges into numeric format.
- Handled missing values using SimpleImputer.
- Applied StandardScaler to numerical features.
- Applied One-Hot Encoding to categorical features.
- Split data into 80% training and 20% testing sets using stratification.

### 2. Model Building and Comparison

The following classification algorithms were implemented:

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

### 3. Hyperparameter Tuning

Used GridSearchCV with Stratified 5-Fold Cross-Validation to optimize Logistic Regression.

- Parameter tuned: C
- Parameter values: 0.01, 0.1, 1, 10
- Evaluation metric: F1-score
- Best parameter: C = 0.1

### 4. Model Evaluation

Evaluated model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Classification Report
- Confusion Matrix
- ROC Curve

### 5. Feature Importance Analysis

Analyzed Logistic Regression coefficients to identify features associated with higher or lower predicted churn.

Generated:
- Feature importance CSV
- Top 15 feature importance visualization

### 6. Customer Segmentation

Applied K-Means clustering with 4 clusters using numerical customer attributes.

Calculated customer counts and churn rates for each segment to identify groups with comparatively higher churn.

## Model Performance

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 73.81% | 0.614 | 0.841 |
| Random Forest | 78.14% | 0.530 | 0.822 |
| Gradient Boosting | 80.62% | 0.589 | 0.843 |
| Tuned Logistic Regression | 74.24% | 0.618 | 0.841 |

**Key Results:**
- Highest Accuracy: Gradient Boosting – 80.62%
- Highest F1-Score: Tuned Logistic Regression – 0.618
- Highest ROC-AUC: Gradient Boosting – 0.843
- Tuned Logistic Regression Churn Recall: 78.61%

## Customer Segmentation Results

| Segment | Customers | Churn Rate |
|---|---:|---:|
| 0 | 1,972 | 10.70% |
| 1 | 1,754 | 13.28% |
| 2 | 2,175 | 43.63% |
| 3 | 1,142 | 41.68% |

**Business Insight:**

Segments 2 and 3 have comparatively higher churn rates. These customer groups could be prioritized for targeted customer retention strategies.

## Project Structure

```text
customer-churn-prediction-segmentation/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── artifacts/
│   ├── confusion_matrix.png
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── model_metrics.json
│   ├── roc_curve.png
│   ├── segment_summary.csv
│   └── tuned_logistic_regression.joblib
│
├── train.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/chandana-2407/customer-churn-prediction-segmentation.git
```

### 2. Navigate to the Project Directory

```bash
cd customer-churn-prediction-segmentation
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Place the Telco Customer Churn CSV file inside the `data/` directory.

Expected file path:

```text
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### 5. Run the Project

```bash
python train.py
```

The script trains and evaluates the models, performs customer segmentation, and saves the generated outputs in the `artifacts/` directory.

## Generated Outputs

| File | Description |
|---|---|
| confusion_matrix.png | Confusion matrix visualization |
| roc_curve.png | ROC curve for tuned Logistic Regression |
| feature_importance.png | Top 15 feature importance visualization |
| feature_importance.csv | Logistic Regression coefficient details |
| model_metrics.json | Model evaluation metrics |
| segment_summary.csv | Customer segment statistics |
| tuned_logistic_regression.joblib | Saved tuned Logistic Regression pipeline |

## Key Learnings

- Data preprocessing and feature transformation.
- Classification model development and comparison.
- Hyperparameter tuning using GridSearchCV.
- Model evaluation using classification metrics.
- Feature interpretation using Logistic Regression coefficients.
- Customer segmentation using K-Means clustering.
- Generating visualizations for analytical insights.

## Author

**Hari Chandana Rayani**

GitHub: [chandana-2407](https://github.com/chandana-2407)

