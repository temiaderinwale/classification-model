# Kaggle Classification with 20 Models: Final Report (Exercise 2)

## 1. Title page and abstract
Project title:
Name:
Date:

Abstract (150-200 words): the problem, dataset, method (encoding, feature engineering, feature
selection, 20 models, validation tuning), the main metric, and the model you selected with its test F1 and AUC.

## 2. Introduction and dataset
- Why this is a **classification** problem: the target `Churn` is categorical (Yes / No).
- Business meaning: predicting which customers are about to leave so they can be retained.
- Kaggle source and link:
- Rows, columns, feature types (numeric, binary, multi-category):
- Class balance (from `outputs/eda/class_balance.png`):
- Missing values and data-quality issues found (for example blank `TotalCharges`):
- Two or three EDA insights (from `outputs/eda/category_rates.png`):

## 3. Methodology
### 3.1 Data cleaning
Blank strings, type conversion, ID removal, duplicates (from `run_details.json` → cleaning).

### 3.2 Feature engineering
List each engineered feature and why it might help.

### 3.3 Encoding
- Label encoding: the target and binary features (paste the mapping from `encoding_summary.json`).
- One-hot encoding: nominal features with 3+ categories, and why label-encoding them would be wrong.

### 3.4 Feature selection
- Correlation filter: threshold, the pairs removed (`feature_selection_report.json`).
- Feature-target correlation chart.
- PCA: components needed for 95% variance; the with/without-PCA comparison (`pca_comparison.csv`); your conclusion.

### 3.5 Data split
60 / 20 / 20, **stratified** on the target, random_state = 42. Row and class counts from `split_summary.json`.
Explain why stratified, not random.

### 3.6 Model architectures
One short paragraph per model: how it works, its key hyperparameters, one strength and one weakness.

### 3.7 Hyperparameter tuning
Candidate grid per model, the selection rule (highest **validation F1**), and why F1 rather than accuracy.

### 3.8 Evaluation metrics
Accuracy, precision, recall, sensitivity, specificity, F1, ROC-AUC and the confusion matrix. Give a formula and the meaning of each.

### 3.9 Timing
Final training time, batch inference time, per-row and single-row latency. Machine specs.

## 4. Results
- Main table from `model_comparison_results.csv` (all 20 rows)
- Selected hyperparameters table (`selected_hyperparameters.csv`)
- Confusion matrices figure, ROC curves figure, metrics heatmap
- Training-time and latency charts, F1-vs-latency trade-off chart

## 5. Discussion
- Which model had the highest validation F1, and how did it do on the test set?
- Which model had the best ROC-AUC? Is it the same model?
- Precision versus recall: which models catch the most churners, and at what cost?
- Did `class_weight="balanced"` get selected often? What does that tell you?
- Fastest to train, and fastest to predict. Best accuracy-versus-speed trade-off.
- Did complex ensembles clearly beat simple linear models?
- Did PCA help or hurt?

## 6. Limitations, conclusion and references
Limitations (single split, small grids, default 0.5 threshold, hardware), a summary, future work
(threshold tuning, cross-validation, SMOTE, CatBoost, SHAP), and references (Kaggle, scikit-learn, XGBoost, LightGBM docs).
