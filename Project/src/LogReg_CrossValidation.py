import numpy as np
import pandas as pd
from dataLoader import train
from helper import make_folds
from sklearn.metrics import accuracy_score
from sklearn import linear_model
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from pathlib import Path

plots_dir = Path(__file__).resolve().parent.parent / "plots"
BASE_FEATURES = ["ASL", "AWL", "LC"]
feature_sets = {"Base + NW": ["ASL", "AWL", "NW", "LC"],
                "Base": BASE_FEATURES,
                "Base + MATTR + DW": BASE_FEATURES + ["MATTR", "DW"]}
features_dir = Path(__file__).resolve().parent.parent / "features"

with open(features_dir / "features.csv") as f:
    df = pd.read_csv(f)

train_df = df[df["text_id"].isin(train.keys())].reset_index(drop=True)
train_folds = make_folds(train_df["text_id"])

C_values = [0.001, 0.01, 0.1, 1, 10]

if __name__ == "__main__":
    all_results = {}
    for fs_name, fs in feature_sets.items():
        results_per_fs = {}
        for C in C_values:
            scores = []
            for train_ids, val_ids in train_folds:
                tr = train_df[train_df["text_id"].isin(train_ids)]
                va = train_df[train_df["text_id"].isin(val_ids)]
                X_tr, y_tr = tr[fs], tr["level"]
                X_va, y_va = va[fs], va["level"]

                model = make_pipeline(StandardScaler(), linear_model.LogisticRegression(C=C, max_iter=1000))
                model.fit(X_tr, y_tr,)

                y_pred = model.predict(X_va)
                scores.append(accuracy_score(y_va, y_pred))

            results_per_fs[C] = scores
        scores_df = pd.DataFrame(results_per_fs).T
        scores_df.columns = [f"fold {i}" for i in range(scores_df.shape[1])]
        scores_df.index.name = "C"
        cols = list(scores_df.columns)
        scores_df["mean"] = scores_df[cols].mean(axis=1)
        scores_df["std"] = scores_df[cols].std(axis=1, ddof=0)
        print(scores_df.round(3))
        all_results[fs_name] = scores_df
    
    features_plot = pd.concat(all_results, names =["features", "C"])
    print(features_plot["mean"].unstack("features").round(3))

    fig, ax = plt.subplots(figsize=(6,4))
    for name, res in all_results.items():
        ax.errorbar(res.index, res["mean"], yerr=res["std"], marker="o", capsize=3, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("C (log scale)")
    ax.set_ylabel("CV accuracy")
    ax.legend()
    fig.savefig(plots_dir / "lr_cv_features.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    all_val = []
    for train_ids, val_ids in train_folds:
        assert set(train_ids).isdisjoint(val_ids)
        all_val.extend(val_ids)
    assert sorted(all_val) == sorted(train_df["text_id"].unique())

