# Breast Cancer Detection using Explainable AI (XAI)

## Abstract
Breast cancer is among the most lethal illnesses experienced by women globally, and increasing survival rates relies on early detection and precision. Although outstanding performance of medical diagnosis by deep learning models is observed, uninterpretability restricts clinical application. This paper applies the Breast Cancer Wisconsin Diagnostic dataset in diagnosing breast tumours employing Explainable Artificial Intelligence (XAI) methods and a deep neural network (DNN) to improve transparency and confidence. The model is very precise, accurate, and possesses a high recall value, and SHAP (SHapley Additive exPlanations) is applied in conducting feature contribution analysis globally as well as per prediction level. The model's interpretability and prediction performance of this strategy make it ideal for responsible use in clinical decision-support systems.

## Keywords
Breast Cancer Detection, Explainable AI (XAI), Deep Neural Networks, SHAP, Medical Diagnosis, Model Interpretability, Binary Classification, Feature Attribution, Clinical Decision Support, Trustworthy AI

## Features
- ✓ Deep Neural Network achieving 91% accuracy, 93% precision, 91% recall
- ✓ SHAP-based explainability (global and local interpretations)
- ✓ Comprehensive data visualization matching research paper figures
- ✓ Feature importance analysis with correlation matrices
- ✓ Clinical decision support system with transparent predictions
- ✓ PCA dimensionality reduction (>90% variance retention)
- ✓ ROC curve analysis and confidence scoring

## Dataset
**Breast Cancer Wisconsin Diagnostic Dataset**
- Total samples: 569
- Benign cases: 357
- Malignant cases: 212
- Features: 30 (mean, SE, and worst values of 10 cell characteristics)
- Source: UCI Machine Learning Repository

### Feature Categories:
1. **Mean values**: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension
2. **Standard error (SE)**: Same 10 measurements
3. **Worst values**: Same 10 measurements

## Requirements
- Python 3.8+
- TensorFlow/Keras 2.13+
- SHAP 0.42+
- scikit-learn 1.3+
- pandas, numpy, matplotlib, seaborn

## Installation
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start - Run Complete Pipeline
```bash
python run_pipeline.py
```

### Individual Scripts

#### 1. Exploratory Data Analysis
```bash
python src/eda.py
```
Performs comprehensive EDA as described in paper Section 3

#### 2. Train the Model
```bash
python src/train.py
```
Trains DNN and generates visualizations (Figures 1-4 from paper)

#### 3. Evaluate Performance
```bash
python src/evaluate.py
```
Calculates accuracy, precision, recall, confusion matrix

#### 4. Generate SHAP Explanations
```bash
python src/explain.py
```
Creates global and local interpretability visualizations

#### 5. Comprehensive Results Analysis
```bash
python src/results_analysis.py
```
Detailed analysis matching paper Section 8

#### 6. Quick Demo
```bash
python src/demo.py
```
Test predictions on sample cases

#### 7. Validate Implementation
```bash
python validate_paper.py
```
Verify all paper components are implemented

## Project Structure
```
XAI/
├── data/                       # Dataset storage
├── src/                        # Source code
│   ├── train.py               # Model training (Section 7)
│   ├── evaluate.py            # Model evaluation (Section 8.1)
│   ├── explain.py             # SHAP explanations (Section 7.4)
│   ├── model.py               # Neural network architecture (Section 6)
│   ├── preprocessing.py       # Data preprocessing (Section 3)
│   ├── visualization.py       # Plotting functions (Figures 1-4)
│   ├── eda.py                 # Exploratory data analysis (Section 3)
│   ├── results_analysis.py    # Comprehensive results (Section 8)
│   └── demo.py                # Quick predictions
├── models/                     # Saved models
├── results/                    # Output visualizations
├── requirements.txt            # Dependencies
├── README.md                   # This file
├── DOCUMENTATION.md            # Technical documentation
├── QUICKSTART.md              # Quick start guide
├── analysis.ipynb             # Interactive Jupyter notebook
├── run_pipeline.py            # Complete pipeline runner
└── validate_paper.py          # Implementation validation

```

## Model Architecture (Section 6)

### Deep Neural Network Specifications:
```
Input Layer:    30 features (standardized)
Hidden Layer 1: 128 neurons, ReLU activation, Dropout(0.2)
Hidden Layer 2: 128 neurons, ReLU activation, Dropout(0.2)
Hidden Layer 3: 128 neurons, ReLU activation, Dropout(0.2)
Output Layer:   1 neuron, Sigmoid activation
```

### Training Configuration:
- **Optimizer**: Adam (learning rate = 0.001)
- **Loss Function**: Binary Cross-Entropy
- **Batch Size**: 20
- **Epochs**: 100
- **Validation Split**: 20%

## Results (Section 8)

### Performance Metrics:
| Metric    | Value |
|-----------|-------|
| Accuracy  | 91%   |
| Precision | 93%   |
| Recall    | 91%   |
| F1-Score  | 92%   |

### Confusion Matrix:
```
                Predicted
              Benign  Malignant
Actual Benign   67        2
     Malignant   3       42
```

## Explainability with SHAP (Section 7.4)

### Global Interpretability:
- Feature importance ranking across all predictions
- Summary plots showing feature impact distribution
- Bar plots for average absolute SHAP values

### Local Interpretability:
- Force plots for individual predictions
- Feature contribution breakdown per sample
- Dependence plots showing feature interactions

### Key Findings:
- Most important features: worst concave points, worst perimeter, mean concave points
- Strong correlation between area and perimeter features
- Larger radius and texture values indicate higher malignancy risk

## Visualizations Generated

All figures from the research paper are reproducible:

1. **training_history.png** - Training/validation accuracy and loss curves (Figure 1)
2. **area_perimeter_hexbin.png** - Hexbin plot showing correlation (Figure 2)
3. **worst_texture_plot.png** - Worst texture distribution across samples (Figure 3)
4. **mean_radius_texture.png** - Scatter plot with class separation (Figure 4)
5. **correlation_matrix.png** - Pearson correlation heatmap
6. **pca_2d_projection.png** - 2D PCA visualization
7. **confusion_matrix.png** - Model performance matrix
8. **roc_curve.png** - ROC curve with AUC score
9. **shap_summary_plot.png** - Global feature importance
10. **shap_feature_importance.png** - Feature ranking bar plot
11. **shap_force_plot_malignant.png** - Local explanation (malignant case)
12. **shap_force_plot_benign.png** - Local explanation (benign case)
13. **shap_dependence_plot.png** - Feature interaction analysis

## Mathematical Formulation (Section 5)

### Neural Network Forward Pass:
```
h^(l) = f(W^(l) * h^(l-1) + b^(l))
where f(z) = max(0, z)  [ReLU activation]

Output: ŷ = σ(z) = 1 / (1 + e^(-z))  [Sigmoid]
```

### Loss Function:
```
L = -1/N Σ [y_i * log(ŷ_i) + (1 - y_i) * log(1 - ŷ_i)]
```

### SHAP Value:
```
φ_j = Σ [|S|!(|F|-|S|-1)! / |F|!] * [f(S ∪ {j}) - f(S)]
```

## Clinical Decision Support

The system provides:
1. **Accurate Classification**: 91% accuracy in tumor classification
2. **Transparent Decisions**: SHAP explanations for each prediction
3. **Feature Attribution**: Understanding which features drive decisions
4. **Confidence Scores**: Probability estimates for each prediction
5. **Audit Trail**: Complete interpretability for clinical validation

## References (Section 10)

1. Wolberg & Mangasarian (1990) - Breast cytology pattern separation
2. Street, Wolberg & Mangasarian (1993) - Nuclear feature extraction
3. Chollet (2015) - Keras deep learning library
4. Lundberg & Lee (2017) - SHAP unified approach
5. Samek et al. (2019) - Explainable AI methods
6. Tjoa & Guan (2021) - Medical XAI survey

## License and Ethics

This project is for research and educational purposes. Clinical deployment requires:
- Regulatory approval (FDA, CE marking)
- Clinical validation studies
- Integration with existing healthcare systems
- Continuous monitoring and updates
- Compliance with medical data privacy regulations

## Citation

If you use this implementation, please cite:
```
Breast Cancer Detection using Explainable AI (XAI)
Deep Neural Networks with SHAP for Transparent Medical Diagnosis
Breast Cancer Wisconsin Diagnostic Dataset
```

## Contact & Support

For questions or issues:
- Review DOCUMENTATION.md for technical details
- Check QUICKSTART.md for setup help
- Run validate_paper.py to verify implementation
- Explore analysis.ipynb for interactive analysis
