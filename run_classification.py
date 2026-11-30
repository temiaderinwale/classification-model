"""
Exercise 2 - Kaggle Classification with 20 Models
=================================================

Default dataset : Kaggle "Telco Customer Churn" (blastchar/telco-customer-churn)
Target          : Churn  (Yes / No)  -> a categorical dependent variable

What this script does, in order
-------------------------------
 1. Loads the CSV from data/ and cleans it (blank strings, wrong data types,
    duplicates, ID columns).
 2. Feature engineering: creates new, more informative columns from the
    existing ones (tenure band, number of services, average spend, ...).
 3. Stratified 60% train / 20% validation / 20% test split.
 4. Encoding, fitted on the TRAINING rows only:
      - Label encoding  -> the target, and every 2-category (binary) feature
      - One-hot encoding -> every nominal feature with 3+ categories
 5. Feature selection, fitted on the TRAINING rows only:
      - removes constant columns
      - correlation filter: when two features are almost duplicates
        (|r| > CORR_THRESHOLD) the one less related to the target is dropped
      - PCA analysis + a with/without-PCA experiment
 6. Scales features (StandardScaler, fitted on training rows only).
 7. Trains 20 classifiers. For each one, every candidate hyperparameter
    setting is trained on TRAIN and scored on VALIDATION. The best setting
    (highest validation F1 by default) is kept and recorded.
 8. Re-fits the selected setting on TRAIN and times it, then evaluates once
    on TEST: accuracy, precision, recall, sensitivity, specificity, F1,
    ROC-AUC, confusion matrix, ROC curve.
 9. Measures inference (prediction) time: whole-test-set batch time and
    single-row latency.
10. Saves every table, chart and fitted model into outputs/.

Run:  python run_classification.py
Fast test run (one setting per model):  python run_classification.py --quick
"""

from pathlib import Path
import argparse
import json
import platform
import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, auc, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve, classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.preprocessing import (
    LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler, label_binarize,
)

# ---- the 20 classifiers ------------------------------------------------------
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis,
)
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier,
)
from sklearn.neural_network import MLPClassifier

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None


# =============================================================================
# CONFIGURATION - change these if you use a different Kaggle dataset
# =============================================================================
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_FILE = DATA_DIR / "telco_churn.csv"     # any single .csv in data/ also works
OUT = ROOT / "outputs"
MODELS_DIR = OUT / "models"
CM_DIR = OUT / "confusion_matrices"

TARGET = "Churn"            # the categorical dependent variable
POSITIVE_LABEL = "Yes"      # the class you care about detecting (binary only)
ID_COLUMNS = ["customerID"] # identifiers carry no pattern - always drop them

RANDOM_STATE = 42
SELECTION_METRIC = "f1"     # validation metric used to choose hyperparameters
CORR_THRESHOLD = 0.90       # |r| above this = near-duplicate features
PCA_VARIANCE = 0.95         # keep components explaining 95% of variance
USE_PCA_IN_MAIN_RUN = False # True = all 20 models train on PCA components
PCA_TEST_MODELS = [         # models used in the with/without-PCA experiment
    "Logistic Regression", "K-Nearest Neighbours", "SVM (RBF Kernel)",
    "Gaussian Naive Bayes", "MLP Neural Network",
]
BATCH_REPEATS = 5           # repeated batch predictions; median is reported
SINGLE_ROW_REPEATS = 50     # repeated one-row predictions; median is reported


# =============================================================================
# 1. LOAD AND CLEAN
# =============================================================================
def find_data_file():
    if DATA_FILE.exists():
        return DATA_FILE
    csvs = sorted(DATA_DIR.glob("*.csv"))
    if len(csvs) == 1:
        return csvs[0]
    if not csvs:
        raise FileNotFoundError(
            "No CSV found in data/. Download the Kaggle Telco Customer Churn CSV "
            "and save it as data/telco_churn.csv"
        )
    raise FileNotFoundError(
        f"Several CSVs found in data/: {[c.name for c in csvs]}. "
        f"Keep one, or rename the one you want to {DATA_FILE.name}"
    )


def load_data():
    return pd.read_csv(find_data_file())


def clean_data(df):
    """Fix blanks, data types, duplicates and identifier columns."""
    df = df.copy()
    log = {"rows_loaded": int(len(df))}

    # strip spaces in text cells; turn empty strings into real missing values
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})

    # text columns that are really numbers (e.g. Telco TotalCharges)
    converted = []
    for col in df.select_dtypes(include="object").columns:
        if col == TARGET:
            continue
        as_num = pd.to_numeric(df[col], errors="coerce")
        if as_num.notna().sum() >= 0.95 * df[col].notna().sum() and df[col].notna().any():
            df[col] = as_num
            converted.append(col)
    log["text_columns_converted_to_numeric"] = converted

    dropped_ids = [c for c in ID_COLUMNS if c in df.columns]
    df = df.drop(columns=dropped_ids)
    log["id_columns_dropped"] = dropped_ids

    before = len(df)
    df = df.dropna(subset=[TARGET])
    log["rows_dropped_missing_target"] = int(before - len(df))

    before = len(df)
    df = df.drop_duplicates()
    log["duplicate_rows_dropped"] = int(before - len(df))

    log["missing_values_after_cleaning"] = {
        k: int(v) for k, v in df.isna().sum().items() if v > 0
    }
    log["rows_after_cleaning"] = int(len(df))
    return df, log


# =============================================================================
# 2. FEATURE ENGINEERING  (row-by-row only, so it cannot leak test information)
# =============================================================================
SERVICE_COLUMNS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]


def engineer_features(df):
    """Create new columns. Each block only runs if its source columns exist,
    so the script still works on other datasets (it just skips these)."""
    df = df.copy()
    created = []

    if "tenure" in df.columns:
        # ordinal band -> label-encoded as 0..4 because the order is meaningful
        df["tenure_band"] = pd.cut(
            df["tenure"], bins=[-1, 12, 24, 48, 60, np.inf], labels=False
        ).astype(float)
        df["is_new_customer"] = (df["tenure"] <= 6).astype(int)
        created += ["tenure_band", "is_new_customer"]

    present = [c for c in SERVICE_COLUMNS if c in df.columns]
    if present:
        df["num_services"] = (df[present] == "Yes").sum(axis=1)
        created.append("num_services")

    if {"InternetService"}.issubset(df.columns):
        df["has_internet"] = (df["InternetService"] != "No").astype(int)
        created.append("has_internet")

    if {"StreamingTV", "StreamingMovies"}.issubset(df.columns):
        df["streams_anything"] = (
            (df["StreamingTV"] == "Yes") | (df["StreamingMovies"] == "Yes")
        ).astype(int)
        created.append("streams_anything")

    if {"TotalCharges", "tenure"}.issubset(df.columns):
        df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
        created.append("avg_monthly_spend")
        if "MonthlyCharges" in df.columns:
            # positive = paying more now than their historical average
            df["charge_increase"] = df["MonthlyCharges"] - df["avg_monthly_spend"]
            created.append("charge_increase")

    if "PaymentMethod" in df.columns:
        df["is_auto_pay"] = df["PaymentMethod"].astype(str).str.contains(
            "automatic", case=False).astype(int)
        created.append("is_auto_pay")

    if {"Partner", "Dependents"}.issubset(df.columns):
        df["has_family"] = (
            (df["Partner"] == "Yes") | (df["Dependents"] == "Yes")
        ).astype(int)
        created.append("has_family")

    return df, created


# =============================================================================
# 3. STRATIFIED 60 / 20 / 20 SPLIT
# =============================================================================
def split_data(X, y):
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# =============================================================================
# 4. ENCODING  (label encoding + one-hot encoding, fitted on TRAIN only)
# =============================================================================
class Encoder:
    def fit(self, X):
        cat_cols = X.select_dtypes(exclude="number").columns.tolist()
        self.num_cols = X.select_dtypes(include="number").columns.tolist()
        self.binary_cols = [c for c in cat_cols if X[c].nunique(dropna=True) <= 2]
        self.onehot_cols = [c for c in cat_cols if c not in self.binary_cols]

        self.num_imputer = SimpleImputer(strategy="median").fit(X[self.num_cols]) \
            if self.num_cols else None
        self.cat_imputer = SimpleImputer(strategy="most_frequent").fit(X[cat_cols]) \
            if cat_cols else None
        self.cat_cols = cat_cols

        Xc = self._impute_cat(X)
        self.label_enc = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        ).fit(Xc[self.binary_cols]) if self.binary_cols else None
        self.onehot_enc = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False
        ).fit(Xc[self.onehot_cols]) if self.onehot_cols else None
        return self

    def _impute_cat(self, X):
        if not self.cat_cols:
            return X
        Xc = X.copy()
        Xc[self.cat_cols] = self.cat_imputer.transform(X[self.cat_cols])
        return Xc

    def transform(self, X):
        parts = []
        if self.num_cols:
            parts.append(pd.DataFrame(
                self.num_imputer.transform(X[self.num_cols]),
                columns=self.num_cols, index=X.index))
        Xc = self._impute_cat(X)
        if self.binary_cols:
            parts.append(pd.DataFrame(
                self.label_enc.transform(Xc[self.binary_cols]),
                columns=self.binary_cols, index=X.index))
        if self.onehot_cols:
            parts.append(pd.DataFrame(
                self.onehot_enc.transform(Xc[self.onehot_cols]),
                columns=self.onehot_enc.get_feature_names_out(self.onehot_cols),
                index=X.index))
        return pd.concat(parts, axis=1).astype(float)

    def summary(self):
        mapping = {}
        if self.label_enc is not None:
            for col, cats in zip(self.binary_cols, self.label_enc.categories_):
                mapping[col] = {str(v): i for i, v in enumerate(cats)}
        return {
            "numeric_features": self.num_cols,
            "label_encoded_binary_features": mapping,
            "one_hot_encoded_features": {
                c: [str(v) for v in cats]
                for c, cats in zip(self.onehot_cols,
                                   self.onehot_enc.categories_ if self.onehot_enc else [])
            },
        }


# =============================================================================
# 5. FEATURE SELECTION  (constant filter + correlation filter, TRAIN only)
# =============================================================================
def select_features(X_train, y_train_enc):
    report = {}
    constant = [c for c in X_train.columns if X_train[c].nunique() <= 1]
    Xs = X_train.drop(columns=constant)
    report["constant_features_dropped"] = constant

    target_corr = Xs.apply(lambda col: np.corrcoef(col, y_train_enc)[0, 1]) \
        if len(np.unique(y_train_enc)) == 2 else \
        Xs.apply(lambda col: abs(pd.Series(col).groupby(y_train_enc).mean()).std())
    target_corr = target_corr.fillna(0)

    corr = Xs.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    dropped, pairs = set(), []
    for a in upper.columns:
        for b in upper.index:
            r = upper.loc[b, a]
            if pd.notna(r) and r > CORR_THRESHOLD and a not in dropped and b not in dropped:
                weaker = a if abs(target_corr[a]) < abs(target_corr[b]) else b
                kept = b if weaker == a else a
                dropped.add(weaker)
                pairs.append({"feature_kept": kept, "feature_dropped": weaker,
                              "abs_correlation": round(float(r), 4)})
    report["correlation_threshold"] = CORR_THRESHOLD
    report["correlated_pairs_resolved"] = pairs
    kept_cols = [c for c in Xs.columns if c not in dropped]
    report["features_before"] = int(X_train.shape[1])
    report["features_after"] = len(kept_cols)
    return kept_cols, report, target_corr, corr


# =============================================================================
# 6. THE 20 MODELS + THEIR CANDIDATE HYPERPARAMETERS
# =============================================================================
def model_catalogue(n_classes, pos_weight):
    binary = n_classes == 2
    cw = [None, "balanced"]
    cat = [
        ("Logistic Regression", "Linear",
         LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
         {"C": [0.01, 0.1, 1, 10], "class_weight": cw}),
        ("Ridge Classifier", "Linear",
         RidgeClassifier(random_state=RANDOM_STATE),
         {"alpha": [0.1, 1, 10, 100], "class_weight": cw}),
        ("SGD Classifier", "Linear",
         SGDClassifier(max_iter=2000, random_state=RANDOM_STATE),
         {"loss": ["log_loss", "modified_huber"], "alpha": [1e-4, 1e-3, 1e-2],
          "class_weight": cw}),
        ("Linear Discriminant Analysis", "Probabilistic",
         LinearDiscriminantAnalysis(solver="lsqr"),
         {"shrinkage": [None, "auto", 0.1, 0.5]}),
        ("Quadratic Discriminant Analysis", "Probabilistic",
         QuadraticDiscriminantAnalysis(),
         {"reg_param": [0.1, 0.3, 0.6, 0.9]}),
        ("Gaussian Naive Bayes", "Probabilistic",
         GaussianNB(),
         {"var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}),
        ("Bernoulli Naive Bayes", "Probabilistic",
         BernoulliNB(),
         {"alpha": [0.1, 0.5, 1.0, 2.0], "binarize": [0.0]}),
        ("K-Nearest Neighbours", "Instance-based",
         KNeighborsClassifier(),
         {"n_neighbors": [5, 11, 21, 31], "weights": ["uniform", "distance"]}),
        ("SVM (RBF Kernel)", "Kernel",
         SVC(kernel="rbf", random_state=RANDOM_STATE),
         {"C": [0.5, 1, 5], "gamma": ["scale", 0.01], "class_weight": cw}),
        ("Linear SVM", "Kernel",
         LinearSVC(max_iter=10000, random_state=RANDOM_STATE),
         {"C": [0.01, 0.1, 1], "class_weight": cw}),
        ("Decision Tree", "Tree",
         DecisionTreeClassifier(random_state=RANDOM_STATE),
         {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 10, 30],
          "class_weight": cw}),
        ("Random Forest", "Bagging ensemble",
         RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
         {"n_estimators": [200, 400], "max_depth": [None, 10],
          "min_samples_leaf": [1, 5], "class_weight": [None, "balanced_subsample"]}),
        ("Extra Trees", "Bagging ensemble",
         ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=-1),
         {"n_estimators": [300], "max_depth": [None, 12],
          "min_samples_leaf": [1, 5], "class_weight": cw}),
        ("Bagging Classifier", "Bagging ensemble",
         BaggingClassifier(random_state=RANDOM_STATE, n_jobs=-1),
         {"n_estimators": [50, 150], "max_samples": [0.6, 1.0]}),
        ("AdaBoost", "Boosting ensemble",
         AdaBoostClassifier(random_state=RANDOM_STATE),
         {"n_estimators": [100, 300], "learning_rate": [0.1, 0.5, 1.0]}),
        ("Gradient Boosting", "Boosting ensemble",
         GradientBoostingClassifier(random_state=RANDOM_STATE),
         {"n_estimators": [100, 300], "learning_rate": [0.05, 0.1],
          "max_depth": [2, 3]}),
        ("Histogram Gradient Boosting", "Boosting ensemble",
         HistGradientBoostingClassifier(max_iter=300, random_state=RANDOM_STATE),
         {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31],
          "class_weight": cw}),
        ("MLP Neural Network", "Neural network",
         MLPClassifier(max_iter=500, early_stopping=True, random_state=RANDOM_STATE),
         {"hidden_layer_sizes": [(64,), (64, 32)], "alpha": [1e-4, 1e-2]}),
    ]

    if XGBClassifier is not None:
        grid = {"n_estimators": [200, 400], "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1]}
        if binary:
            grid["scale_pos_weight"] = [1.0, round(pos_weight, 3)]
        cat.append(("XGBoost", "Boosting ensemble",
                    XGBClassifier(subsample=0.8, colsample_bytree=0.8,
                                  eval_metric="logloss", random_state=RANDOM_STATE,
                                  n_jobs=-1, verbosity=0), grid))
    else:
        cat.append(("XGBoost", "Boosting ensemble", None, {}))

    if LGBMClassifier is not None:
        cat.append(("LightGBM", "Boosting ensemble",
                    LGBMClassifier(random_state=RANDOM_STATE, verbosity=-1, n_jobs=-1),
                    {"n_estimators": [200, 400], "num_leaves": [15, 31],
                     "learning_rate": [0.05], "class_weight": cw}))
    else:
        cat.append(("LightGBM", "Boosting ensemble", None, {}))
    return cat


ARCHITECTURE = {
    "Logistic Regression": "Weighted sum of features passed through the sigmoid (S-curve) to give a probability; C controls regularisation strength.",
    "Ridge Classifier": "Treats the classes as -1/+1 and fits a ridge (L2-penalised) linear regression; the sign of the output is the class.",
    "SGD Classifier": "A linear model trained by stochastic gradient descent - updates weights one small batch at a time; very fast on big data.",
    "Linear Discriminant Analysis": "Models each class as a Gaussian (bell curve) with a shared spread; the boundary between classes is a straight line/plane.",
    "Quadratic Discriminant Analysis": "Like LDA but each class gets its own spread, so the boundary can curve (quadratic).",
    "Gaussian Naive Bayes": "Applies Bayes' theorem assuming features are independent and bell-curve shaped within each class.",
    "Bernoulli Naive Bayes": "Naive Bayes for yes/no (0/1) features; counts how often each feature is 'on' in each class.",
    "K-Nearest Neighbours": "No training phase - a new row takes the majority class of its K closest training rows.",
    "SVM (RBF Kernel)": "Finds the widest-margin boundary between classes; the RBF kernel lets that boundary curve.",
    "Linear SVM": "Support vector machine with a straight-line boundary; fast and strong on many one-hot features.",
    "Decision Tree": "A flowchart of yes/no questions on feature values; each leaf gives a class.",
    "Random Forest": "Hundreds of trees, each on a bootstrap sample and random feature subsets; majority vote.",
    "Extra Trees": "Like Random Forest but split thresholds are chosen at random - even more variety, faster training.",
    "Bagging Classifier": "Trains many copies of a base tree on resampled data and averages their votes to reduce variance.",
    "AdaBoost": "Trains weak learners in sequence, giving more weight to rows the previous learners got wrong.",
    "Gradient Boosting": "Adds small trees one after another, each fitted to the remaining errors (gradients) of the ensemble.",
    "Histogram Gradient Boosting": "Gradient boosting that first bins features into histograms - much faster on larger data.",
    "MLP Neural Network": "Layers of connected neurons with non-linear activations, trained by backpropagation.",
    "XGBoost": "Regularised gradient-boosted trees with second-order optimisation and built-in handling of imbalance.",
    "LightGBM": "Histogram-based gradient boosting that grows trees leaf-wise (best leaf first) - very fast.",
}


# =============================================================================
# 7. METRICS AND TIMING HELPERS
# =============================================================================
def get_scores(model, X):
    """Probability (or confidence score) for ROC/AUC."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except Exception:
            pass
    return model.decision_function(X)


def positive_scores(scores):
    scores = np.asarray(scores)
    return scores[:, 1] if scores.ndim == 2 else scores


def specificity(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    specs = []
    for i in range(len(labels)):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        specs.append(tn / (tn + fp) if (tn + fp) else 0.0)
    return specs


def evaluate(model, X, y, labels, pos_idx):
    pred = model.predict(X)
    scores = get_scores(model, X)
    binary = len(labels) == 2
    if binary:
        kw = dict(pos_label=pos_idx, average="binary", zero_division=0)
        auc_val = roc_auc_score(y, positive_scores(scores))
        spec = specificity(y, pred, labels)[1 - pos_idx]
    else:
        kw = dict(average="macro", zero_division=0)
        s = np.asarray(scores)
        if s.ndim == 2 and not np.allclose(s.sum(axis=1), 1):
            s = np.exp(s - s.max(axis=1, keepdims=True))
            s = s / s.sum(axis=1, keepdims=True)
        auc_val = roc_auc_score(y, s, multi_class="ovr", average="macro")
        spec = float(np.mean(specificity(y, pred, labels)))
    rec = recall_score(y, pred, **kw)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, **kw),
        "Recall": rec,
        "Sensitivity": rec,  # sensitivity = recall = true positive rate
        "Specificity": spec,
        "F1": f1_score(y, pred, **kw),
        "ROC-AUC": auc_val,
    }, pred, scores


def time_inference(model, X):
    model.predict(X.iloc[:1] if hasattr(X, "iloc") else X[:1])  # warm-up
    batch = []
    for _ in range(BATCH_REPEATS):
        t = time.perf_counter(); model.predict(X); batch.append(time.perf_counter() - t)
    single = []
    for i in range(SINGLE_ROW_REPEATS):
        row = X[i % len(X): i % len(X) + 1]
        t = time.perf_counter(); model.predict(row); single.append(time.perf_counter() - t)
    return float(np.median(batch)), float(np.median(single))


def slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")


# =============================================================================
# 8. CHARTS
# =============================================================================
BURGUNDY = "#7A1F35"
PALETTE = ["#7A1F35", "#B8475F", "#DBA5B4", "#4A1220", "#C26A84", "#8C8C8C"]


def barh(df, col, title, xlabel, path, ascending=True, top=None):
    d = df.sort_values(col, ascending=ascending)
    if top:
        d = d.head(top)
    plt.figure(figsize=(10, max(4, 0.38 * len(d))))
    plt.barh(d["Model"], d[col], color=BURGUNDY)
    plt.gca().invert_yaxis()
    plt.xlabel(xlabel); plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=160); plt.close()


# =============================================================================
# MAIN
# =============================================================================
def main(quick=False):
    for d in (OUT, MODELS_DIR, CM_DIR):
        d.mkdir(parents=True, exist_ok=True)
    warn_log = []

    # ---- 1 load + clean ------------------------------------------------------
    raw = load_data()
    if TARGET not in raw.columns:
        raise ValueError(f"Target column '{TARGET}' not found. Columns: {list(raw.columns)}")
    df, clean_log = clean_data(raw)

    # ---- 2 feature engineering ----------------------------------------------
    df, created = engineer_features(df)
    clean_log["engineered_features"] = created

    X = df.drop(columns=[TARGET])
    y_raw = df[TARGET].astype(str)

    # ---- 3 stratified split --------------------------------------------------
    X_train, X_val, X_test, y_train_raw, y_val_raw, y_test_raw = split_data(X, y_raw)

    # ---- 4 encoding (label + one-hot), fitted on train only -----------------
    target_enc = LabelEncoder().fit(y_train_raw)
    y_train = target_enc.transform(y_train_raw)
    y_val = target_enc.transform(y_val_raw)
    y_test = target_enc.transform(y_test_raw)
    class_names = list(target_enc.classes_)
    labels = list(range(len(class_names)))
    n_classes = len(class_names)
    pos_idx = class_names.index(POSITIVE_LABEL) if POSITIVE_LABEL in class_names else n_classes - 1

    enc = Encoder().fit(X_train)
    Xtr, Xva, Xte = enc.transform(X_train), enc.transform(X_val), enc.transform(X_test)

    split_summary = {
        "split": "60% train / 20% validation / 20% test",
        "method": "stratified on the target (class proportions kept equal in every part)",
        "random_state": RANDOM_STATE,
        "rows": {"train": len(Xtr), "validation": len(Xva), "test": len(Xte)},
        "class_counts": {
            part: {class_names[k]: int(v) for k, v in zip(*np.unique(arr, return_counts=True))}
            for part, arr in (("train", y_train), ("validation", y_val), ("test", y_test))
        },
    }
    (OUT / "split_summary.json").write_text(json.dumps(split_summary, indent=2))

    enc_summary = enc.summary()
    enc_summary["target_label_encoding"] = {c: i for i, c in enumerate(class_names)}
    enc_summary["features_after_encoding"] = int(Xtr.shape[1])
    (OUT / "encoding_summary.json").write_text(json.dumps(enc_summary, indent=2))

    # ---- 5 feature selection: correlation ------------------------------------
    kept, sel_report, target_corr, corr = select_features(Xtr, y_train)
    Xtr, Xva, Xte = Xtr[kept], Xva[kept], Xte[kept]

    tc = target_corr[kept].sort_values(key=abs, ascending=False)
    tc.rename("correlation_with_target").to_csv(OUT / "feature_target_correlation.csv")
    top = tc.head(20)[::-1]
    plt.figure(figsize=(9, 7))
    plt.barh(top.index, top.values, color=[BURGUNDY if v > 0 else "#C26A84" for v in top.values])
    plt.axvline(0, color="black", lw=0.8)
    plt.title(f"Top 20 features by correlation with target ({class_names[pos_idx]})")
    plt.xlabel("Pearson correlation (training rows)")
    plt.tight_layout(); plt.savefig(OUT / "feature_target_correlation.png", dpi=160); plt.close()

    heat_cols = list(tc.head(15).index)
    plt.figure(figsize=(10, 8.5))
    plt.imshow(Xtr[heat_cols].corr(), cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(fraction=0.046)
    plt.xticks(range(len(heat_cols)), heat_cols, rotation=90, fontsize=7)
    plt.yticks(range(len(heat_cols)), heat_cols, fontsize=7)
    plt.title("Correlation heatmap - 15 strongest features")
    plt.tight_layout(); plt.savefig(OUT / "correlation_heatmap.png", dpi=160); plt.close()

    # ---- 6 scaling -------------------------------------------------------------
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = pd.DataFrame(scaler.transform(Xtr), columns=kept)
    Xva_s = pd.DataFrame(scaler.transform(Xva), columns=kept)
    Xte_s = pd.DataFrame(scaler.transform(Xte), columns=kept)

    # ---- 5b PCA analysis -------------------------------------------------------
    pca_full = PCA(random_state=RANDOM_STATE).fit(Xtr_s)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = int(np.searchsorted(cum, PCA_VARIANCE) + 1)
    sel_report["pca_components_for_%d%%_variance" % int(PCA_VARIANCE * 100)] = n_comp
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(cum) + 1), cum, marker="o", ms=3, color=BURGUNDY)
    plt.axhline(PCA_VARIANCE, ls="--", color="#C26A84")
    plt.axvline(n_comp, ls="--", color="#8C8C8C")
    plt.xlabel("Number of principal components"); plt.ylabel("Cumulative explained variance")
    plt.title(f"PCA - {n_comp} components explain {PCA_VARIANCE:.0%} of the variance")
    plt.tight_layout(); plt.savefig(OUT / "pca_explained_variance.png", dpi=160); plt.close()
    pca = PCA(n_components=n_comp, random_state=RANDOM_STATE).fit(Xtr_s)
    (OUT / "feature_selection_report.json").write_text(json.dumps(sel_report, indent=2))

    if USE_PCA_IN_MAIN_RUN:
        Xtr_m, Xva_m, Xte_m = (pd.DataFrame(pca.transform(a)) for a in (Xtr_s, Xva_s, Xte_s))
    else:
        Xtr_m, Xva_m, Xte_m = Xtr_s, Xva_s, Xte_s

    # ---- 7 train + tune the 20 models ----------------------------------------
    counts = np.bincount(y_train)
    pos_weight = counts[1 - pos_idx] / counts[pos_idx] if n_classes == 2 else 1.0
    catalogue = model_catalogue(n_classes, pos_weight)
    pd.DataFrame([(n, f, ARCHITECTURE[n]) for n, f, _, _ in catalogue],
                 columns=["Model", "Family", "Architecture"]
                 ).to_csv(OUT / "model_architecture_reference.csv", index=False)

    results, search_log, fitted = [], [], {}
    sel_name = {"f1": "F1", "accuracy": "Accuracy", "roc_auc": "ROC-AUC",
                "recall": "Recall", "precision": "Precision"}[SELECTION_METRIC]

    for i, (name, family, base, grid) in enumerate(catalogue, 1):
        if base is None:
            warn_log.append(f"{name}: package not installed - model skipped.")
            continue
        candidates = list(ParameterGrid(grid)) if grid else [{}]
        if quick:
            candidates = candidates[:1]
        print(f"[{i:2d}/20] {name:<32} {len(candidates):>2} candidate settings", flush=True)

        best, best_score, t_search = None, -np.inf, time.perf_counter()
        for params in candidates:
            try:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    m = clone(base).set_params(**params)
                    t = time.perf_counter(); m.fit(Xtr_m, y_train); fit_s = time.perf_counter() - t
                    val_metrics, _, _ = evaluate(m, Xva_m, y_val, labels, pos_idx)
                score = val_metrics[sel_name]
                search_log.append({"Model": name, "Hyperparameters": json.dumps(params, default=str),
                                   **{f"Val {k}": round(v, 4) for k, v in val_metrics.items()},
                                   "Fit time s": round(fit_s, 4)})
                if score > best_score:
                    best, best_score = params, score
                conv = [str(x.message)[:90] for x in w if "converge" in str(x.message).lower()]
                if conv:
                    warn_log.append(f"{name} {params}: {conv[0]}")
            except Exception as exc:
                warn_log.append(f"{name} {params}: FAILED - {type(exc).__name__}: {exc}")
        search_time = time.perf_counter() - t_search

        if best is None:
            warn_log.append(f"{name}: every candidate failed - model excluded.")
            continue

        # ---- 8 refit the selected setting, time it, evaluate -----------------
        model = clone(base).set_params(**best)
        t = time.perf_counter(); model.fit(Xtr_m, y_train); train_time = time.perf_counter() - t
        val_m, _, _ = evaluate(model, Xva_m, y_val, labels, pos_idx)
        test_m, test_pred, test_scores = evaluate(model, Xte_m, y_test, labels, pos_idx)
        batch_s, single_s = time_inference(model, Xte_m)

        fitted[name] = (model, test_pred, test_scores)
        joblib.dump(model, MODELS_DIR / f"{slug(name)}.joblib")

        cm = confusion_matrix(y_test, test_pred, labels=labels)
        row = {"Model": name, "Family": family, "Selected hyperparameters": json.dumps(best, default=str),
               "Candidates tried": len(candidates)}
        row.update({f"Val {k}": v for k, v in val_m.items()})
        row.update({f"Test {k}": v for k, v in test_m.items()})
        if n_classes == 2:
            neg = 1 - pos_idx
            row.update({"TN": int(cm[neg, neg]), "FP": int(cm[neg, pos_idx]),
                        "FN": int(cm[pos_idx, neg]), "TP": int(cm[pos_idx, pos_idx])})
        row.update({"Search time s": search_time, "Final training time s": train_time,
                    "Batch inference s (test set)": batch_s,
                    "Inference ms/row (batch)": batch_s / len(Xte_m) * 1000,
                    "Single-row latency ms": single_s * 1000})
        results.append(row)

        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Reds", colorbar=False)
        ax.set_title(name, fontsize=10)
        plt.tight_layout(); plt.savefig(CM_DIR / f"{slug(name)}.png", dpi=150); plt.close()

    res = pd.DataFrame(results).sort_values(f"Val {sel_name}", ascending=False)
    res.insert(0, "Rank (by validation)", range(1, len(res) + 1))
    res.round(6).to_csv(OUT / "model_comparison_results.csv", index=False)
    pd.DataFrame(search_log).to_csv(OUT / "hyperparameter_search_log.csv", index=False)
    res[["Model", "Selected hyperparameters", "Candidates tried"]].to_csv(
        OUT / "selected_hyperparameters.csv", index=False)

    # ---- 9 charts ---------------------------------------------------------------
    # all 20 confusion matrices on one page
    n = len(res); cols = 5; rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(cols * 3.4, rows_ * 3.2))
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    for ax, name in zip(np.ravel(axes), res["Model"]):
        cm = confusion_matrix(y_test, fitted[name][1], labels=labels)
        ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Reds", colorbar=False)
        ax.set_title(name, fontsize=8.5); ax.set_xlabel("Predicted", fontsize=7); ax.set_ylabel("Actual", fontsize=7)
    plt.suptitle("Confusion matrices on the TEST set (all models)", fontsize=13)
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrices_all_models.png", dpi=140); plt.close()

    # ROC curves
    def roc_points(scores):
        if n_classes == 2:
            return roc_curve(y_test, positive_scores(scores), pos_label=pos_idx)[:2]
        yb = label_binarize(y_test, classes=labels)
        s = np.asarray(scores)
        fpr, tpr, _ = roc_curve(yb.ravel(), s.ravel())
        return fpr, tpr

    for fname, names, title in (
        ("roc_curves_all_models.png", list(res["Model"]), "ROC curves - all models (test set)"),
        ("roc_curves_top5.png", list(res.sort_values("Test ROC-AUC", ascending=False)["Model"].head(5)),
         "ROC curves - top 5 by test AUC"),
    ):
        plt.figure(figsize=(8.5, 7.5))
        cmap = plt.get_cmap("tab20")
        for k, name in enumerate(names):
            fpr, tpr = roc_points(fitted[name][2])
            plt.plot(fpr, tpr, lw=1.6 if len(names) <= 5 else 1.1,
                     color=PALETTE[k] if len(names) <= 5 else cmap(k % 20),
                     label=f"{name} (AUC {auc(fpr, tpr):.3f})")
        plt.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random guess (AUC 0.5)")
        plt.xlabel("False positive rate (1 - specificity)"); plt.ylabel("True positive rate (sensitivity)")
        plt.title(title); plt.legend(fontsize=7 if len(names) > 5 else 9, loc="lower right")
        plt.tight_layout(); plt.savefig(OUT / fname, dpi=160); plt.close()

    barh(res, "Test F1", "Test F1 score - higher is better", "F1", OUT / "test_f1_comparison.png", ascending=False)
    barh(res, "Test ROC-AUC", "Test ROC-AUC - higher is better", "AUC", OUT / "test_auc_comparison.png", ascending=False)
    barh(res, "Final training time s", "Training time - lower is faster", "seconds", OUT / "training_time_comparison.png")
    barh(res, "Single-row latency ms", "Single-row prediction latency - lower is faster", "milliseconds",
         OUT / "inference_latency_comparison.png")

    # metric heatmap
    mcols = ["Test Accuracy", "Test Precision", "Test Recall", "Test Specificity", "Test F1", "Test ROC-AUC"]
    mat = res.set_index("Model")[mcols]
    plt.figure(figsize=(9, 0.42 * len(mat) + 1.5))
    plt.imshow(mat.values, cmap="Reds", aspect="auto", vmin=max(0, mat.values.min() - 0.05), vmax=1)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            plt.text(c, r, f"{mat.values[r, c]:.3f}", ha="center", va="center", fontsize=7)
    plt.xticks(range(len(mcols)), [c.replace("Test ", "") for c in mcols])
    plt.yticks(range(len(mat)), mat.index, fontsize=8)
    plt.title("Test-set metrics heatmap (rows ordered by validation rank)")
    plt.tight_layout(); plt.savefig(OUT / "metrics_heatmap.png", dpi=160); plt.close()

    # accuracy-vs-speed trade-off
    plt.figure(figsize=(9, 6.5))
    plt.scatter(res["Single-row latency ms"], res["Test F1"], s=60, color=BURGUNDY)
    for _, r in res.iterrows():
        plt.annotate(r["Model"], (r["Single-row latency ms"], r["Test F1"]), fontsize=7,
                     xytext=(4, 3), textcoords="offset points")
    plt.xscale("log"); plt.xlabel("Single-row latency, ms (log scale)"); plt.ylabel("Test F1")
    plt.title("Accuracy vs speed - top-left is best")
    plt.tight_layout(); plt.savefig(OUT / "f1_vs_latency_tradeoff.png", dpi=160); plt.close()

    # ---- 10 selected (best-on-validation) model extras ------------------------
    best_name = res.iloc[0]["Model"]
    best_model, best_pred, _ = fitted[best_name]
    (OUT / "best_model_classification_report.txt").write_text(
        f"Selected model (highest validation {sel_name}): {best_name}\n"
        f"Hyperparameters: {res.iloc[0]['Selected hyperparameters']}\n\n"
        + classification_report(y_test, best_pred, target_names=class_names, digits=4))
    pd.DataFrame({"Actual": target_enc.inverse_transform(y_test),
                  "Predicted": target_enc.inverse_transform(best_pred)}
                 ).to_csv(OUT / "best_model_test_predictions.csv", index=False)

    imp = getattr(best_model, "feature_importances_", None)
    if imp is None and hasattr(best_model, "coef_"):
        imp = np.abs(np.ravel(best_model.coef_[0] if np.ndim(best_model.coef_) > 1 else best_model.coef_))
    if imp is not None and not USE_PCA_IN_MAIN_RUN and len(imp) == len(kept):
        fi = pd.Series(imp, index=kept).sort_values(ascending=False).head(15)[::-1]
        plt.figure(figsize=(9, 6))
        plt.barh(fi.index, fi.values, color=BURGUNDY)
        plt.title(f"Top 15 features - {best_name}")
        plt.tight_layout(); plt.savefig(OUT / "best_model_feature_importance.png", dpi=160); plt.close()

    # ---- 11 PCA experiment: same models with vs without PCA -------------------
    pca_rows = []
    Xtr_p, Xva_p = pca.transform(Xtr_s), pca.transform(Xva_s)
    for name, family, base, _ in catalogue:
        if name not in PCA_TEST_MODELS or name not in fitted:
            continue
        params = json.loads(res.loc[res["Model"] == name, "Selected hyperparameters"].iloc[0])
        params = {k: tuple(v) if isinstance(v, list) else v for k, v in params.items()}
        for label, A, B in (("Without PCA", Xtr_s, Xva_s), (f"With PCA ({n_comp} comps)", Xtr_p, Xva_p)):
            m = clone(base).set_params(**params)
            t = time.perf_counter(); m.fit(A, y_train); tt = time.perf_counter() - t
            met, _, _ = evaluate(m, B, y_val, labels, pos_idx)
            pca_rows.append({"Model": name, "Setting": label, "Features": A.shape[1],
                             "Val F1": met["F1"], "Val ROC-AUC": met["ROC-AUC"], "Train time s": tt})
    pd.DataFrame(pca_rows).round(5).to_csv(OUT / "pca_comparison.csv", index=False)

    # ---- 12 run details + warnings -------------------------------------------
    import sklearn
    details = {
        "dataset_file": find_data_file().name, "target": TARGET, "classes": class_names,
        "positive_class": class_names[pos_idx], "selection_rule": f"highest validation {sel_name}",
        "quick_mode": quick, "pca_used_in_main_run": USE_PCA_IN_MAIN_RUN,
        "cleaning": clean_log, "selected_model": best_name,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "processor": platform.processor(), "pandas": pd.__version__, "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "models_completed": int(len(res)),
    }
    (OUT / "run_details.json").write_text(json.dumps(details, indent=2, default=str))
    (OUT / "model_warnings.txt").write_text(
        "\n".join(warn_log) if warn_log else "No warnings or failures recorded.")

    print(f"\nDone. {len(res)} of 20 models completed. Selected model: {best_name}")
    show = ["Model", f"Val {sel_name}", "Test Accuracy", "Test Precision", "Test Recall",
            "Test F1", "Test ROC-AUC", "Final training time s", "Single-row latency ms"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res[show].round(4).to_string(index=False))
    if len(res) < 20:
        print("\nWARNING: fewer than 20 models completed - read outputs/model_warnings.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one setting per model (fast test run)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    main(quick=args.quick)
