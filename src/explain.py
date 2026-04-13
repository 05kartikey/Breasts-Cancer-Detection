"""
SHAP Explainability - Section 7.4 of paper
Global and local interpretability using SHapley Additive exPlanations
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
import shap

SRC_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)

from preprocessing import load_and_preprocess_data
from model import build_model

MODELS_DIR  = os.path.join(ROOT_DIR, 'models')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')


def _get_shap_values(raw):
    return raw[0] if isinstance(raw, list) else raw


def explain_model():
    print("SHAP Explainability - Section 7.4")

    X_train, X_test, y_train, y_test, feature_names, scaler = load_and_preprocess_data()

    model = build_model(input_dim=X_train.shape[1])
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'breast_cancer_model.pt'),
                                     weights_only=True))
    model.eval()

    def model_predict(x):
        with torch.no_grad():
            return model(torch.tensor(x, dtype=torch.float32)).numpy()

    background = X_train[:100]
    explainer  = shap.KernelExplainer(model_predict, background)

    print("\nCalculating SHAP values (this may take a few minutes)...")
    shap_vals = _get_shap_values(explainer.shap_values(X_test[:50]))
    base_value = float(np.array(explainer.expected_value).flatten()[0])

    os.makedirs(RESULTS_DIR, exist_ok=True)

    def rpath(fname):
        return os.path.join(RESULTS_DIR, fname)

    # Global: beeswarm summary plot
    print("\nGenerating global summary plot...")
    plt.figure()
    shap.summary_plot(shap_vals, X_test[:50], feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(rpath('shap_summary_plot.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("  - shap_summary_plot.png saved")

    # Global: bar plot
    plt.figure()
    shap.summary_plot(shap_vals, X_test[:50], feature_names=feature_names,
                      plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(rpath('shap_feature_importance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("  - shap_feature_importance.png saved")

    # Local: force plot - malignant case
    print("\nGenerating local force plots...")
    malignant_indices = np.where(y_test[:50] == 0)[0]
    benign_indices    = np.where(y_test[:50] == 1)[0]

    if len(malignant_indices) > 0:
        idx = malignant_indices[0]
        shap.force_plot(base_value, shap_vals[idx].flatten(), X_test[idx],
                        feature_names=feature_names, matplotlib=True, show=False)
        plt.savefig(rpath('shap_force_plot_malignant.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  - shap_force_plot_malignant.png saved")

    if len(benign_indices) > 0:
        idx = benign_indices[0]
        shap.force_plot(base_value, shap_vals[idx].flatten(), X_test[idx],
                        feature_names=feature_names, matplotlib=True, show=False)
        plt.savefig(rpath('shap_force_plot_benign.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  - shap_force_plot_benign.png saved")

    # Dependence plot - top feature
    print("\nGenerating dependence plot...")
    top_idx = int(np.argmax(np.abs(shap_vals).mean(axis=0)))
    plt.figure()
    shap.dependence_plot(top_idx, shap_vals, X_test[:50],
                         feature_names=feature_names,
                         interaction_index=None, show=False)
    plt.tight_layout()
    plt.savefig(rpath('shap_dependence_plot.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("  - shap_dependence_plot.png saved")

    print("\nSHAP Analysis Complete!")
    print(f"\nMost important feature: {feature_names[top_idx]}")
    print("\nInterpretability achieved:")
    print("  - Global feature importance (summary + bar)")
    print("  - Local explanations (force plots)")
    print("  - Feature interaction (dependence plot)")


if __name__ == "__main__":
    explain_model()
