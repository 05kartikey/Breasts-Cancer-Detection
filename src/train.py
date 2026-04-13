"""
Model Training - Section 7 of paper
Adam lr=0.001, Binary Cross-Entropy, batch=20, epochs=100, val_split=20%
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

SRC_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)

from model import build_model
from preprocessing import load_and_preprocess_data, get_dataset_info
from visualization import (plot_training_history, plot_feature_correlation,
                            plot_feature_scatter, plot_hexbin,
                            plot_worst_texture, plot_pca_2d, plot_class_distribution)

MODELS_DIR  = os.path.join(ROOT_DIR, 'models')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')


def train():
    print("Breast Cancer Detection - Model Training")

    info = get_dataset_info()
    print(f"\nDataset: Breast Cancer Wisconsin Diagnostic")
    print(f"  Total samples : {info['total_samples']}")
    print(f"  Benign  (1)   : {info['benign']}")
    print(f"  Malignant (0) : {info['malignant']}")
    print(f"  Features      : {info['features']}")

    print("\nPreprocessing: StandardScaler + stratified split...")
    X_train, X_test, y_train, y_test, feature_names, scaler = load_and_preprocess_data()
    print(f"  Train samples : {len(X_train)}")
    print(f"  Test  samples : {len(X_test)}")

    # Convert to tensors
    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    # 80/20 train/val split
    dataset    = TensorDataset(X_tr, y_tr)
    val_size   = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size],
                                    generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=20, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=20)

    print("\nBuilding DNN (3 hidden layers, 128 neurons, Dropout 0.2)...")
    model     = build_model(input_dim=X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()

    history = {'accuracy': [], 'val_accuracy': [], 'loss': [], 'val_loss': []}

    print("\nTraining: 100 epochs, batch=20, Adam lr=0.001...")
    for epoch in range(100):
        # Training
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            t_loss    += loss.item() * len(y_batch)
            t_correct += ((preds > 0.5).float() == y_batch).sum().item()
            t_total   += len(y_batch)

        # Validation
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                preds     = model(X_batch)
                loss      = criterion(preds, y_batch)
                v_loss    += loss.item() * len(y_batch)
                v_correct += ((preds > 0.5).float() == y_batch).sum().item()
                v_total   += len(y_batch)

        history['accuracy'].append(t_correct / t_total)
        history['val_accuracy'].append(v_correct / v_total)
        history['loss'].append(t_loss / t_total)
        history['val_loss'].append(v_loss / v_total)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/100 | "
                  f"loss: {history['loss'][-1]:.4f} | acc: {history['accuracy'][-1]:.4f} | "
                  f"val_loss: {history['val_loss'][-1]:.4f} | val_acc: {history['val_accuracy'][-1]:.4f}")

    # Save model and scaler
    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'breast_cancer_model.pt'))
    np.save(os.path.join(MODELS_DIR, 'scaler_mean.npy'),  scaler.mean_)
    np.save(os.path.join(MODELS_DIR, 'scaler_scale.npy'), scaler.scale_)
    print(f"\nModel saved -> models/breast_cancer_model.pt")

    # Generate all paper figures
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("\nGenerating paper figures...")

    def rpath(fname):
        return os.path.join(RESULTS_DIR, fname)

    plot_training_history(history,  save_path=rpath('training_history.png'))
    print("  - Figure 1 - training_history.png")
    plot_hexbin(                    save_path=rpath('area_perimeter_hexbin.png'))
    print("  - Figure 2 - area_perimeter_hexbin.png")
    plot_worst_texture(             save_path=rpath('worst_texture_plot.png'))
    print("  - Figure 3 - worst_texture_plot.png")
    plot_feature_scatter(           save_path=rpath('mean_radius_texture.png'))
    print("  - Figure 4 - mean_radius_texture.png")
    plot_feature_correlation(       save_path=rpath('correlation_matrix.png'))
    print("  - correlation_matrix.png")
    variance = plot_pca_2d(         save_path=rpath('pca_2d_projection.png'))
    print(f"  - pca_2d_projection.png  (variance retained: {variance:.2%})")
    plot_class_distribution(        save_path=rpath('class_distribution.png'))
    print("  - class_distribution.png")

    print("\nTraining complete! Run evaluate.py next.")


if __name__ == "__main__":
    train()
