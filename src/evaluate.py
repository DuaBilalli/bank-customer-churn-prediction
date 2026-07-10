import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, precision_score, recall_score, f1_score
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

def plot_curves(y_test, y_proba, save_path):
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, y_proba)
    roc_auc_val = auc(false_positive_rate, true_positive_rate)
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
 
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
 
    axes[0].plot(false_positive_rate, true_positive_rate, label=f"ROC-AUC = {roc_auc_val:.3f}", color="blue")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()
 
    axes[1].plot(recall, precision, color="green")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
 
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def threshold_analysis(y_test, y_prob):
    thresholds = np.arange(0.1,1.0, 0.1)
    results = []

    for threshold in thresholds:
        y_pred = (y_prob>= threshold).astype(int)

        results.append({
            "threshold": threshold,
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0)
        })
    
    return pd.DataFrame(results)

def main():
    None

if __name__ == "__main__":
    main()