"""
Step 1 - Exploratory Data Analysis (EDA)
Run this BEFORE run_classification.py to understand the dataset.

    python explore_data.py

Creates outputs/eda/ with:
  - eda_summary.txt              shape, data types, missing values, class balance
  - class_balance.png            how many rows are in each class (imbalance check)
  - numeric_by_class.png         distribution of each numeric feature per class
  - category_rates.png           % of the positive class inside every category
"""
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_classification import (
    OUT, TARGET, POSITIVE_LABEL, load_data, clean_data, engineer_features,
)

BURGUNDY, GOLD = "#7A1F35", "#C26A84"


def main():
    eda = OUT / "eda"
    eda.mkdir(parents=True, exist_ok=True)

    raw = load_data()
    df, log = clean_data(raw)
    df, created = engineer_features(df)
    y = df[TARGET].astype(str)

    lines = [
        f"Raw shape: {raw.shape[0]} rows x {raw.shape[1]} columns",
        f"After cleaning + feature engineering: {df.shape[0]} rows x {df.shape[1]} columns",
        "", "Cleaning log:", *[f"  {k}: {v}" for k, v in log.items()],
        "", f"Engineered features: {created}",
        "", "Data types:", df.dtypes.astype(str).to_string(),
        "", "Missing values per column (raw file, after blanks -> NaN):",
        raw.replace(r"^\s*$", np.nan, regex=True).isna().sum().to_string(),
        "", "Class balance:", y.value_counts().to_string(),
        (y.value_counts(normalize=True) * 100).round(2).astype(str).add(" %").to_string(),
        "", "Numeric summary:", df.describe().T.round(3).to_string(),
    ]
    (eda / "eda_summary.txt").write_text("\n".join(lines))

    # class balance
    vc = y.value_counts()
    plt.figure(figsize=(6, 4))
    bars = plt.bar(vc.index, vc.values, color=[BURGUNDY, GOLD, "#B8475F", "#8C8C8C"][:len(vc)])
    for b, v in zip(bars, vc.values):
        plt.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / vc.sum():.1%})",
                 ha="center", va="bottom", fontsize=9)
    plt.title(f"Class balance of '{TARGET}'"); plt.ylabel("Rows")
    plt.ylim(0, vc.max() * 1.2)
    plt.tight_layout(); plt.savefig(eda / "class_balance.png", dpi=160); plt.close()

    # numeric distributions per class (only columns with many distinct values)
    num = [c for c in df.select_dtypes("number").columns if df[c].nunique() > 10][:9]
    if num:
        cols = 3; rows = int(np.ceil(len(num) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.2))
        for ax in np.ravel(axes)[len(num):]:
            ax.axis("off")
        for ax, c in zip(np.ravel(axes), num):
            for k, cls in enumerate(sorted(y.unique())):
                ax.hist(df.loc[y == cls, c].dropna(), bins=30, alpha=0.55,
                        color=[BURGUNDY, GOLD, "#8C8C8C", "#B8475F"][k % 4], label=cls, density=True)
            ax.set_title(c, fontsize=9); ax.legend(fontsize=7)
        plt.suptitle("Numeric features by class"); plt.tight_layout()
        plt.savefig(eda / "numeric_by_class.png", dpi=150); plt.close()

    # positive-class rate per category
    pos = POSITIVE_LABEL if POSITIVE_LABEL in set(y) else sorted(y.unique())[-1]
    cats = [c for c in df.select_dtypes(exclude="number").columns if c != TARGET][:12]
    if cats:
        cols = 3; rows = int(np.ceil(len(cats) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.6, rows * 3))
        for ax in np.ravel(axes)[len(cats):]:
            ax.axis("off")
        for ax, c in zip(np.ravel(axes), cats):
            rate = (y == pos).groupby(df[c]).mean().sort_values() * 100
            ax.barh(rate.index.astype(str), rate.values, color=BURGUNDY)
            ax.axvline((y == pos).mean() * 100, color=GOLD, ls="--", lw=1)
            ax.set_title(f"{c}: % {pos}", fontsize=9); ax.tick_params(labelsize=7)
        plt.suptitle(f"Rate of '{pos}' inside each category (dashed = overall rate)")
        plt.tight_layout(); plt.savefig(eda / "category_rates.png", dpi=150); plt.close()

    print("\n".join(lines[:12]))
    print(f"\nEDA charts saved in {eda}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
