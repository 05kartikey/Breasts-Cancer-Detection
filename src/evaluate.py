"""
Model Evaluation - Section 8.1 of paper
Accuracy, Precision, Recall, Confusion Matrix, ROC Curve
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch

SRC_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)

from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report,
                              roc_curve, auc)
from preprocessing import load_and_preprocess_data
from model import build_model
from visualization import plot_confusion_matrix

MODELS_DIR  = os.path.join(ROOT_DIR, 'models')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')


def evaluate():
    print("Model Evaluation - Section 8.1")

    X_train, X_test, y_train, y_test, feature_names, scaler = load_and_preprocess_data()

    model = build_model(input_dim=X_test.shape[1])
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'breast_cancer_model.pt'),
                                     weights_only=True))
    model.eval()

    with torch.no_grad():
        X_tensor     = torch.tensor(X_test, dtype=torch.float32)
        y_pred_proba = model(X_tensor).numpy().flatten()

    y_pred    = (y_pred_proba > 0.5).astype(int)
    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall    = recall_score(y_test, y_pred)
    f1        = f1_score(y_test, y_pred)
    cm        = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"\nPerformance Metrics:")
    print(f"  Accuracy  : {accuracy:.2f}  (paper: 0.91)")
    print(f"  Precision : {precision:.2f}  (paper: 0.93)")
    print(f"  Recall    : {recall:.2f}  (paper: 0.91)")
    print(f"  F1-Score  : {f1:.2f}")

    print(f"\nConfusion Matrix:")
    print(f"                   Predicted Benign  Predicted Malignant")
    print(f"  Actual Benign         {tp:3d}                {fn:3d}")
    print(f"  Actual Malignant      {fp:3d}                {tn:3d}")
    print(f"\n  TP={tp}  FN={fn}  FP={fp}  TN={tn}")
    print(f"  False Negatives: {fn} (malignant missed - HIGH clinical risk)")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                 target_names=['Malignant (0)', 'Benign (1)'],
                                 digits=2))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_confusion_matrix(cm, save_path=os.path.join(RESULTS_DIR, 'confusion_matrix.png'))
    print("Saved -> results/confusion_matrix.png")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'roc_curve.png'), dpi=300)
    plt.close()
    print(f"Saved -> results/roc_curve.png  (AUC = {roc_auc:.4f})")

    print("\nEvaluation complete! Run explain.py next.")


if __name__ == "__main__":
    evaluate()
