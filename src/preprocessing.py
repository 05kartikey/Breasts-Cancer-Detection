"""
Data preprocessing for Breast Cancer Wisconsin Dataset
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(test_size=0.2, random_state=42):
    """
    Load and preprocess the Breast Cancer Wisconsin dataset
    
    Returns:
        X_train, X_test, y_train, y_test, feature_names
    """
    # Load dataset
    data = load_breast_cancer()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    
    # Split data (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, feature_names, scaler

def get_dataset_info():
    """Get dataset statistics"""
    data = load_breast_cancer()
    benign = np.sum(data.target == 1)
    malignant = np.sum(data.target == 0)
    
    return {
        'total_samples': len(data.target),
        'benign': benign,
        'malignant': malignant,
        'features': len(data.feature_names)
    }
