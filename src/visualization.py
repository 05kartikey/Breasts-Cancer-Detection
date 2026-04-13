"""
Visualization functions for data exploration and results
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.datasets import load_breast_cancer

def plot_feature_correlation(save_path='results/correlation_matrix.png'):
    """Plot correlation matrix of features"""
    data = load_breast_cancer()
    X = data.data
    feature_names = data.feature_names
    
    # Select mean features for clarity
    mean_features = [i for i, name in enumerate(feature_names) if 'mean' in name]
    X_mean = X[:, mean_features]
    mean_names = [feature_names[i] for i in mean_features]
    
    corr = np.corrcoef(X_mean.T)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, xticklabels=mean_names, yticklabels=mean_names, 
                cmap='coolwarm', center=0, annot=False)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_feature_scatter(save_path='results/mean_radius_texture.png'):
    """Scatter: Mean Radius vs Mean Texture colored by class - Figure 4 from paper
    Paper: benign=1 (orange), malignant=0 (blue)
    """
    data = load_breast_cancer()
    X = data.data
    y = data.target
    # index 0 = mean radius, index 1 = mean texture
    plt.figure(figsize=(8, 6))
    plt.scatter(X[y==1, 0], X[y==1, 1], c='orange', label='Benign (1)', alpha=0.6, edgecolors='none')
    plt.scatter(X[y==0, 0], X[y==0, 1], c='blue',   label='Malignant (0)', alpha=0.6, edgecolors='none')
    plt.xlabel('Mean Radius')
    plt.ylabel('Mean Texture')
    plt.title('Mean Radius vs Mean Texture by Class')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_hexbin(save_path='results/area_perimeter_hexbin.png'):
    """Hexbin plot: Mean Area (x) vs Mean Perimeter (y) - Figure 2 from paper"""
    data = load_breast_cancer()
    X = data.data
    # index 3 = mean area, index 2 = mean perimeter
    mean_area = X[:, 3]
    mean_perimeter = X[:, 2]

    fig = plt.figure(figsize=(8, 8))
    # Main hexbin
    ax_main = fig.add_axes([0.1, 0.1, 0.65, 0.65])
    hb = ax_main.hexbin(mean_area, mean_perimeter, gridsize=30, cmap='Blues')
    ax_main.set_xlabel('Mean Area')
    ax_main.set_ylabel('Mean Perimeter')
    ax_main.set_title('Mean Area vs Mean Perimeter')
    fig.colorbar(hb, ax=ax_main, label='Count')

    # Top histogram (mean area)
    ax_top = fig.add_axes([0.1, 0.76, 0.65, 0.15])
    ax_top.hist(mean_area, bins=30, color='steelblue', alpha=0.7)
    ax_top.set_xlim(ax_main.get_xlim())
    ax_top.axis('off')

    # Right histogram (mean perimeter)
    ax_right = fig.add_axes([0.76, 0.1, 0.15, 0.65])
    ax_right.hist(mean_perimeter, bins=30, color='steelblue', alpha=0.7,
                  orientation='horizontal')
    ax_right.set_ylim(ax_main.get_ylim())
    ax_right.axis('off')

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_training_history(history, save_path='results/training_history.png'):
    """Plot training and validation accuracy/loss - history is a plain dict"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history['accuracy'],     label='Train Accuracy')
    ax1.plot(history['val_accuracy'], label='Val Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.legend()

    ax2.plot(history['loss'],     label='Train Loss')
    ax2.plot(history['val_loss'], label='Val Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Model Loss')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_confusion_matrix(cm, save_path='results/confusion_matrix.png'):
    """Plot confusion matrix"""
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Malignant', 'Benign'],
                yticklabels=['Malignant', 'Benign'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_worst_texture(save_path='results/worst_texture_plot.png'):
    """Line plot of Worst Texture across all samples - Figure 3 from paper"""
    data = load_breast_cancer()
    X = data.data
    feature_names = list(data.feature_names)
    # Find correct index for 'worst texture'
    worst_texture_idx = feature_names.index('worst texture')
    worst_texture = X[:, worst_texture_idx]

    plt.figure(figsize=(12, 5))
    plt.plot(worst_texture, linewidth=0.8, color='steelblue')
    plt.xlabel('Sample Index')
    plt.ylabel('Worst Texture')
    plt.title('Worst Texture Across All Samples')
    plt.ylim(0, 55)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_pca_2d(save_path='results/pca_2d_projection.png'):
    """Plot 2D PCA projection (mentioned in paper)"""
    from sklearn.decomposition import PCA
    
    data = load_breast_cancer()
    X = data.data
    y = data.target
    
    # Apply PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[y==1, 0], X_pca[y==1, 1], c='orange', label='Benign', alpha=0.6)
    plt.scatter(X_pca[y==0, 0], X_pca[y==0, 1], c='blue', label='Malignant', alpha=0.6)
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.title('PCA 2D Projection of Feature Space')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    return pca.explained_variance_ratio_[:2].sum()

def plot_class_distribution(save_path='results/class_distribution.png'):
    """Plot class distribution bar chart"""
    data = load_breast_cancer()
    y = data.target
    
    benign = np.sum(y == 1)
    malignant = np.sum(y == 0)
    
    plt.figure(figsize=(6, 5))
    bars = plt.bar(['Malignant', 'Benign'], [malignant, benign], 
                   color=['#e74c3c', '#3498db'], alpha=0.7)
    plt.ylabel('Number of Samples')
    plt.title('Class Distribution in Dataset')
    plt.text(0, malignant + 10, str(malignant), ha='center', fontweight='bold')
    plt.text(1, benign + 10, str(benign), ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
