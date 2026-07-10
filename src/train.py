import os
import joblib
import pandas as pd
from scipy.stats import randint, uniform
 
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score, accuracy_score
)
 
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
 
import xgboost as xgb
 
import sys
sys.path.append(os.path.dirname(__file__))
from data_preprocessing import prepare_data
from feature_engineering import add_engineered_features, get_feature_lists, build_preprocessor

def build_model_pipeline(model, preprocessor, use_smote=True):
    steps = [("preprocessor", preprocessor)]

    if use_smote:
        steps.append(("smote", SMOTE(random_state=42)))

    steps.append(("model", model))
    pipeline = ImbPipeline(steps)

    return pipeline

def get_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1),
        "xgboost": xgb.XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1)
    }


def get_params(model_name):
    params = {
        "logistic_regression": {
            "model__C": uniform(0.01, 10),
            "model__solver": ["lbfgs"]
        },
        "decision_tree": {
            "model__max_depth": randint(3, 20),
            "model__min_samples_split": randint(2, 20),
            "model__min_samples_leaf": randint(1, 10),
            "model__criterion": ["gini", "entropy"]
        },
        "random_forest": {
            "model__n_estimators": randint(80, 250),
            "model__max_depth": randint(4, 16),
            "model__min_samples_split": randint(2, 20),
            "model__min_samples_leaf": randint(1, 10),
            "model__max_features": ["sqrt", "log2"]
        },
        "xgboost": {
            "model__n_estimators": randint(80, 250),
            "model__max_depth": randint(3, 8),
            "model__learning_rate": uniform(0.03, 0.27),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__min_child_weight": randint(1, 10)
        }
    }

    return params[model_name]

def evaluate_models(models, preprocessor, X_train, y_train, cv_folds=5):
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scores = {}

    for name, estimator in models.items():
        pipe = build_model_pipeline(estimator, preprocessor, use_smote=True)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        scores[name] = cv_scores.mean()
        print(f"[{name}] CV ROC-AUC: {cv_scores.mean():.4f}")

    return scores

def best_model(model_name, preprocessor, X_train, y_train):
    model = get_models()[model_name]
    params = get_params(model_name)
 
    pipeline = build_model_pipeline(model, preprocessor)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=params,
        n_iter=15,
        cv=5,
        scoring="roc_auc",
        random_state=42,
        n_jobs=1
    )

    search.fit(X_train, y_train)
    print(f"{model_name} best CV ROC-AUC after tuning: {search.best_score_:.4f}")
    print(f"{model_name} best params: {search.best_params_}")
    
    return search.best_estimator_, search.best_score_, search.best_params_
 
def evaluate_model(pipeline, X_test, y_test):
    y_probability = pipeline.predict_proba(X_test)[:, 1]
    y_prediction = (y_probability >= 0.5).astype(int)
 
    scores = {
        "roc_auc": roc_auc_score(y_test, y_probability),
        "f1": f1_score(y_test, y_prediction),
        "precision": precision_score(y_test, y_prediction),
        "recall": recall_score(y_test, y_prediction),
        "accuracy": accuracy_score(y_test, y_prediction),
    }
    return scores, y_prediction, y_probability

def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
 
    print("1. Data preprocessing)")
    X_train, X_test, y_train, y_test = prepare_data(
        "data/raw/Customer-Churn-Records.csv", encode=True, seed=42
    )
 
    X_train = add_engineered_features(X_train)
    X_test = add_engineered_features(X_test)
 
    numeric_features, categorical_features = get_feature_lists( pd.concat([X_train, y_train], axis=1))
    preprocessor = build_preprocessor(numeric_features, categorical_features)
 
    print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

    print("\n2. Model evaluation and comparison")
    baseline_models = get_models()
    baseline_scores = evaluate_models(baseline_models, preprocessor, X_train, y_train)
 
    best_model_name = max(baseline_scores, key=baseline_scores.get)
    print(f"\nBest baseline model: {best_model_name} ")
    print(f"ROC-AUC: ({baseline_scores[best_model_name]:.4f})")
 
    print(f"\n3. Hyperparameter tuning")
    best_pipe, best_cv_score, best_params = best_model(best_model_name, preprocessor, X_train, y_train)
 
    print("\n4. Final evaluation")
    metrics, y_pred, y_prob = evaluate_model(best_pipe, X_test, y_test)
    print(f"Test metrics ({best_model_name}): {metrics}")

    comparison_df = pd.DataFrame(
        baseline_scores.items(),
        columns=["model", "cv_roc_auc_default"]
    ).sort_values("cv_roc_auc_default", ascending=False)

    comparison_df["Tuned"] = (
        comparison_df["model"] == best_model_name
    )

    print("\nModel comparison:")
    print(comparison_df.to_string(index=False))
 
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
 
    joblib.dump(best_pipe, "models/best_model.pkl")
 
    X_test.assign(Exited=y_test.values).to_csv("data/processed/test.csv", index=False)
    X_train.assign(Exited=y_train.values).to_csv("data/processed/train.csv", index=False)
 
    comparison_df.to_csv("reports/model_comparison.csv", index=False)
 
    print("\nTest metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nFiles saved successfully!")
    print("- models/best_model.pkl")
    print("- data/processed/train.csv")
    print("- data/processed/test.csv")
    print("- reports/model_comparison.csv")

if __name__ == "__main__":
    main()
