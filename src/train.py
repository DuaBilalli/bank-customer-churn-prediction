import os
import json
import joblib
import pandas as pd
from scipy.stats import randint, uniform
 
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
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

def build_model_pipeline(model, preprocessor):
    pipeline = ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("model", model)
    ])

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
            "classifier__C": uniform(0.01, 10),
            "classifier__solver": ["lbfgs"]
        },
        "decision_tree": {
            "classifier__max_depth": randint(3, 20),
            "classifier__min_samples_split": randint(2, 20),
            "classifier__min_samples_leaf": randint(1, 10),
            "classifier__criterion": ["gini", "entropy"]
        },
        "random_forest": {
            "classifier__n_estimators": randint(80, 250),
            "classifier__max_depth": randint(4, 16),
            "classifier__min_samples_split": randint(2, 20),
            "classifier__min_samples_leaf": randint(1, 10),
            "classifier__max_features": ["sqrt", "log2"]
        },
        "xgboost": {
            "classifier__n_estimators": randint(80, 250),
            "classifier__max_depth": randint(3, 8),
            "classifier__learning_rate": uniform(0.03, 0.27),
            "classifier__subsample": uniform(0.6, 0.4),
            "classifier__colsample_bytree": uniform(0.6, 0.4),
            "classifier__min_child_weight": randint(1, 10)
        }
    }

    return params[model_name]

