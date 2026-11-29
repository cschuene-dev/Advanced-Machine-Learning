import pandas as pd
from dataLoader import train, test, levels
from helper import save_results
from baseline import display_cm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn import linear_model
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from pathlib import Path
import joblib as jb

plots_dir = Path(__file__).resolve().parent.parent / "plots"
BASE_FEATURES = ["ASL","AWL","LC"]
feature_sets = {"Base_NW": ["ASL","AWL","NW","LC"],
                "Base_MATTR_DW": BASE_FEATURES + ["MATTR","DW"]}
features_dir = Path(__file__).resolve().parent.parent / "features"
models_dir = Path(__file__).resolve().parent.parent / "models"
with open(features_dir / "features.csv") as f:
    df = pd.read_csv(f)
C_values = [0.01, 1]

predictions = {}
if __name__ == "__main__":
    train_df = df[df["text_id"].isin(train.keys())]
    test_df = df[df["text_id"].isin(test.keys())]
    rows = []
    for fs_name, fs in feature_sets.items():
        for C in C_values:
            model = make_pipeline(StandardScaler(), linear_model.LogisticRegression(C=C, max_iter=1000))
            X_train, Y_train = train_df[fs], train_df["level"]
            model.fit(X_train, Y_train)
            y_pred = model.predict(test_df[fs])
            y_test = test_df["level"]
            name = f"lr_{fs_name}_C{C}"
            jb.dump(model, models_dir / f"{name}.joblib")
            predictions[name] = y_pred

            rows.append({"features": fs_name, "C": C, 
                         "accuracy": accuracy_score(y_test, y_pred), 
                         "macro_f1": f1_score(y_test, y_pred, average="macro")})
            save_results(name, "test", rows)

    results = pd.DataFrame(rows)
    print(results.round(3))

    pivot = results.pivot(columns="features", index = "C", values = "accuracy")
    ax = pivot.plot(kind="bar", rot=0, figsize=(6, 4))
    ax.set_xlabel("feature set")
    ax.set_ylabel("test accuracy")
    ax.legend(title="C")
    plt.savefig(plots_dir / "lr_results.png", dpi=200, bbox_inches="tight")
    plt.close()

for name, y_pred in predictions.items():
    cm = confusion_matrix(y_test, y_pred, labels=levels)
    display_cm(cm, title=name, filename=plots_dir / f"confusion_matrix_{name}.png")
    print(name, classification_report(y_test, y_pred, labels=levels, target_names=["Elementary", "Intermediate", "Advanced"], digits=3, zero_division=0))

