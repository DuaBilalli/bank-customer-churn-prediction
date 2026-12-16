# Bank Customer Churn Prediction

> ✨ **New:** this project now has a web app and a live demo. See [churn-predictor-app](https://github.com/DuaBilalli/churn-predictor-app).

A machine learning pipeline that predicts whether a bank customer will churn (leave the bank), built with Python.

## Project Overview

This project analyzes a bank's customer records to predict churn probability. It covers the full ML workflow:

- Data cleaning and preprocessing
- Exploratory data analysis (EDA)
- Feature engineering 
- Comparison of four classification algorithms (Logistic Regression, Decision Tree, Random Forest, XGBoost)
- Class imbalance handling with SMOTE
- Hyperparameter tuning via RandomizedSearchCV
- Full evaluation (ROC-AUC, confusion matrix, precision/recall threshold analysis)
- Model interpretability with SHAP
  
## Key EDA Findings

These are the concrete patterns found in notebooks/eda.ipynb, summarized here.

**1. Correlation with churn (Exited), excluding the leaky Complain column:**

| Feature          | Correlation |
|------------------|------------:|
| Age              | +0.29       |
| Balance          | +0.12       |
| IsActiveMember   | -0.16       |
| NumOfProducts    | -0.05       |
| CreditScore      | -0.03       |

No single numeric feature is strongly correlated with churn on its own. This is why a non-linear model (Random Forest/XGBoost) outperforms Logistic Regression.

**2. Churn by number of products held:**

| NumOfProducts    | Churn rate  |
|------------------|------------:|
| 1                | 27.7%       |
| 2                | 7.6%        |
| 3                | 82.7%       |
| 4                | 100%        |

Customers with 1 product churn at a moderate rate, customers with 2 products are the most loyal segment, but customers with 3 or 4 products churn almost universally. This is a non-linear signal, likely reflecting frustrated customers who were sold multiple products and are close to leaving, or already in the process of leaving. 

**3. Churn by geography:**

| Geography | Churn rate |
|-----------|------------|
| Germany   | 32.4%      |
| Spain     | 16.7%      |
| France    | 16.2%      |

German customers churn roughly twice as often as French or Spanish customers.

**4. Churn by gender:**

| Gender | Churn rate |
|--------|------------|
| Female | 25.1%      |
| Male   | 16.5%      |

**5. Churn by activity status:**

| IsActiveMember | Churn rate |
|----------------|------------|
| Inactiv (0)    | 26.9%      |
| Active (1)     | 14.3%      |

Inactive members churn at nearly double the rate of active ones.

**6. Churn by Age:**

Churned customers are older on average (44.8 years) than retained customers (37.4 years). Older customers are more likely to leave.

## Data Leakage

The raw dataset contains a Complain column with a 0.9957 correlation with the target Exited:

| Complain | Stayed | Churned |
|----------|--------|---------|
| 0        | 7952   | 4       |
| 1        | 10     | 2034    |

Almost every customer who filed a complaint churned, and almost every customer who didn't complain stayed. Training on this column would produce a model with near-perfect but meaningless accuracy, since Complain wouldn't realistically be available before the churn decision in a production setting. For this reason, Complain is dropped explicitly.

## Feature Engineering

**- BalanceSalaryRatio** - Balance / (EstimatedSalary + 1).

**- IsZeroBalance** - shows customers with a 0€ balance.

**- AgeGroup** - bins Age into 6 buckets (18-25, 26-35, ..., 65+).

**- InactiveWithManyProducts** - flags customers who are both inactive (IsActiveMember == 0) and hold 2+ products.

## Project Structure

```
bank-customer-churn-prediction/
├── data/
│   ├── raw/ 
│   └── processed/   
├── notebooks/
│   ├── eda.ipynb
│   ├── feature_engineering.ipynb 
│   └── interpretability_shap.ipynb 
├── src/
│   ├── data_preprocessing.py 
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py 
│   └── predict.py 
├── models/
│   └── best_model.pkl  
├── reports/
│   ├── images/           
│   ├── model_comparison.csv
│   └── threshold_analysis.csv
├── requirements.txt
├── requirements-notebook.txt
└── README.md
```

## Installation

```
git clone https://github.com/DuaBilalli/bank-customer-churn-prediction
cd bank-customer-churn-prediction
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**1. Train the model**

``` 
python src/train.py
```

**2. Evaluate the model**

``` 
python src/evaluate.py
```

**3. Predict on new customers**

``` 
python src/predict.py --input path/to/new_customers.csv
```

## Results

Random Forest and XGBoost outperform Logistic Regression and Decision Tree. 

Final tuned model (Random Forest) on the test set, at the default 0.5 threshold:

| Metric               | Value |
|----------------------|------------|
| ROC-AUC              | 0.857 |
| Precision            | 0.62 |
| Recall               | 0.63 |
| F1 score             | 0.62 |
| Accuracy             | 0.84 |

## Model Interpretability (SHAP)

- shap_feature_importance.png - global mean absolute SHAP value per feature (bar chart), showing which features drive predictions the most on average.

- shap_summary_plot.png - per-observation SHAP values, showing both the direction and magnitude of each feature's effect, and how the effect changes with the feature's value (e.g. whether high or low values push predictions toward churn).
