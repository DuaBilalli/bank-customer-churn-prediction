import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve
)

def load_test_data():
    path="data/processed/test.csv"
    target="Exited"

    df = pd.read_csv(path)
    X_test = df.drop(columns=[target])
    y_test = df[target]

    return X_test, y_test

def plot_confusion_matrix(y_test, y_pred, save_path):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, 
                annot=True, 
                fmt="d", 
                cmap="Blues",
                xticklabels=["Stays", "Churns"], 
                yticklabels=["Stays", "Churns"]
            )
    plt.title("Confusion Matrix") 
    plt.xlabel("Predicted") 
    plt.ylabel("Actual") 
    plt.savefig(save_path) 
    plt.close()