#  Advanced Machine Learning Engine

## Overview

Welcome to the **Advanced Machine Learning Engine**, an automated machine learning solution designed to simplify and accelerate the development of ML models. This comprehensive system automates preprocessing, model selection, hyperparameter optimization, ensembling, and deployment-ready exports, enabling both novice and experienced data scientists to rapidly develop high-performance models.

The engine features a sophisticated pipeline that includes data preprocessing, model competition, hyperparameter optimization, ensembling techniques, and comprehensive evaluation tools. It comes with advanced capabilities such as SHAP analysis, model explainability, and automated report generation.

---

## 🗂️ Project Structure

```
MACHINE_LEARNING_ENGINE/
├── machine_learning.ipynb                    # Main engine notebook
├── catboost_info/                           # CatBoost training logs
│   └── catboost_training.json
├── ml_export_[timestamp]/                    # Exported models and inference scripts
│   ├── MODEL_CARD.json
│   └── predict.py
├── ml_report_[timestamp]/                    # Generated reports
│   └── ML_REPORT.html
└── README.md                                # This file
```

---

## ✨ Key Features

### 1. Automated Data Preprocessing
- **Smart Feature Detection**: Automatically detects numeric, categorical, and datetime features
- **Outlier Detection & Removal**: Implements IQR, isolation forest, and other methods
- **Missing Value Imputation**: Handles missing values using various strategies (KNN, mean, median, mode)
- **Feature Engineering**: Polynomial features, interactions, datetime features, and text processing
- **Feature Selection**: Mutual information, recursive feature elimination, and other methods

### 2. Extensive Model Zoo
- **Tree-Based Models**: Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost, Extra Trees
- **Linear Models**: Logistic Regression, Ridge, Lasso, Elastic Net
- **Neural Networks**: Multi-layer Perceptron
- **Other Algorithms**: SVM, KNN, Naive Bayes, AdaBoost

### 3. Hyperparameter Optimization
- **Optuna Integration**: Advanced Bayesian optimization
- **Configurable Trials**: Adjustable number of optimization rounds
- **Time Budget Control**: Limits optimization time per model

### 4. Advanced Ensembling
- **Stacking**: Meta-learner approach combining multiple models
- **Voting**: Both hard and soft voting mechanisms
- **Blending**: Weighted combination of model predictions

### 5. Model Explainability
- **SHAP Analysis**: Local and global interpretability
- **Permutation Importance**: Feature impact assessment
- **Partial Dependence**: Understanding feature relationships
- **Calibration Analysis**: Probability estimation quality

### 6. Comprehensive Evaluation
- **Multiple Metrics**: Accuracy, precision, recall, F1, AUC, and others
- **Cross-Validation**: Robust performance estimation
- **Drift Detection**: Monitor for data distribution changes
- **Threshold Optimization**: Find optimal decision thresholds

---

## ⚙️ Configuration Hub

The engine uses a comprehensive configuration system that allows fine-tuning of every aspect:

### Data Configuration
- Target column detection (auto or manual)
- Task type detection (classification, regression, clustering)
- Train/validation/test splits
- Stratification options

### Preprocessing Settings
- Numeric handling (robust, standard, power transformations)
- Categorical encoding (one-hot, ordinal, target)
- Missing value strategies
- Outlier detection methods
- Feature engineering options

### Modeling Parameters
- Model selection criteria
- Cross-validation folds
- Scoring metrics
- Probability calibration

### Hyperparameter Optimization
- Trial count
- Time budgets
- Models to optimize

### Unsupervised Learning
- Clustering algorithms (K-means, DBSCAN, GMM, HDBSCAN)
- Dimensionality reduction (PCA, t-SNE, UMAP)
- Cluster count limits

### Output & Reporting
- Report generation
- Model saving formats
- Verbosity levels

---

## 🛠️ Technical Requirements

### Dependencies
- Python 3.7+
- Pandas, NumPy, SciPy
- scikit-learn
- XGBoost, LightGBM, CatBoost
- Optuna (hyperparameter optimization)
- SHAP (explainability)
- Plotly (visualization)
- Joblib (model serialization)

### Hardware Recommendations
- At least 8GB RAM (16GB+ recommended for large datasets)
- Multi-core processor for parallel processing
- GPU support available (configurable)

---

## 🚀 How to Use

1. **Prepare Your Data**: Place your dataset in a pandas DataFrame format
2. **Adjust Configuration**: Modify the [ML_CONFIG](file:///c:/Users/Lenovo/Desktop/PYTHON_ALL/MACHINE_LEARNING_ENGINE/machine_learning.ipynb#l440-578) dictionary to suit your needs
3. **Run the Notebook**: Execute the [machine_learning.ipynb](file:///c:/Users/Lenovo/Desktop/PYTHON_ALL/MACHINE_LEARNING_ENGINE/machine_learning.ipynb) cells sequentially
4. **Analyze Results**: Review the generated reports and model performance
5. **Export Model**: Use the exported files for deployment

### Quick Start Example:
```python
# Load your data
df = pd.read_csv("your_dataset.csv")

# Initialize the data loader
loader = MLDataLoader(df, ML_CONFIG)
X_train, X_val, X_test, y_train, y_val, y_test, TASK = loader.prepare()

# Build the preprocessor
preprocessor = SmartPreprocessor(X_train, y_train, TASK, ML_CONFIG).build()

# Run model competition
competition = ModelCompetition(TASK, ML_CONFIG)
SCORES = competition.run(X_train, y_train, X_val, y_val)
```

---

## 📊 Output Files

### Model Exports ([ml_export_*](file:///c:/Users/Lenovo/Desktop/PYTHON_ALL/MACHINE_LEARNING_ENGINE/ml_export_20260410_123538))
- **predict.py**: Ready-to-use inference script
- **MODEL_CARD.json**: Performance metrics and model details
- **Champion Pipeline**: Serialized model and preprocessor

### Reports ([ml_report_*](file:///c:/Users/Lenovo/Desktop/PYTHON_ALL/MACHINE_LEARNING_ENGINE/ml_report_20260410_123538))
- **ML_REPORT.html**: Comprehensive HTML report with visualizations
- Performance metrics and model comparisons
- Feature importance analyses
- Prediction distributions

---

## 🏆 Model Competition Engine

The engine automatically evaluates multiple algorithms and selects the best performer:

- **Leaderboard**: Ranked performance comparison of all models
- **Cross-Validation**: Robust performance estimates
- **Detailed Metrics**: Multiple evaluation criteria per model
- **Training Times**: Efficiency comparison

Example leaderboard output:
```
🏆 LEADERBOARD:
                     CV_mean    CV_std   roc_auc  training_time
XGBoost             0.504721  0.027568  0.502928       3.116800
GradientBoosting    0.517821  0.012312  0.502644       6.019258
LogisticRegression  0.475380  0.020081  0.501587       2.168106
```

---

## Example output image:

![Report Image](report_image.png)

This visualization represents the comprehensive analysis capabilities of the engine, showcasing various statistical properties and relationships within the dataset.

"# MACHINE_LEARNING_ENGINE" 
