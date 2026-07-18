"""
STEP 2 — Model Training & Evaluation
====================================
Machine Learning pipeline:

  1. Load the dataset (symptoms one-hot encoded, target = disease)
  2. Encode the target labels (LabelEncoder)
  3. Train/test split (80/20, stratified)
  4. Train & compare 3 classifiers:
        - Random Forest
        - Naive Bayes (MultinomialNB)
        - Support Vector Machine (linear)
  5. Evaluate: accuracy, 5-fold cross-validation, classification report
  6. Save the best model + label encoder + symptom list to models/

Run:  python train_model.py
"""

import os
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

DATASET_PATH = "dataset/disease_dataset.csv"
MODELS_DIR = "models"
REPORTS_DIR = "reports"


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------------
    df = pd.read_csv(DATASET_PATH)
    X = df.drop(columns=["disease"])
    y_raw = df["disease"]
    symptom_list = list(X.columns)
    print(f"Loaded dataset: {X.shape[0]} samples, {X.shape[1]} symptoms, "
          f"{y_raw.nunique()} diseases\n")

    # ------------------------------------------------------------------
    # 2. Encode target labels (disease names -> integers)
    # ------------------------------------------------------------------
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # ------------------------------------------------------------------
    # 3. Train/test split (stratified keeps class balance)
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # ------------------------------------------------------------------
    # 4. Train and compare models
    # ------------------------------------------------------------------
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Naive Bayes": MultinomialNB(),
        "SVM (linear)": SVC(kernel="linear", probability=True, random_state=42),
    }

    results = {}
    print(f"{'Model':<15} {'Test Accuracy':>13} {'CV Accuracy (5-fold)':>22}")
    print("-" * 52)
    for name, model in models.items():
        model.fit(X_train, y_train)
        test_acc = accuracy_score(y_test, model.predict(X_test))
        cv_acc = cross_val_score(model, X_train, y_train, cv=5).mean()
        results[name] = {"model": model, "test_acc": test_acc, "cv_acc": cv_acc}
        print(f"{name:<15} {test_acc:>12.4f} {cv_acc:>21.4f}")

    # ------------------------------------------------------------------
    # 5. Pick the best model (by cross-validation accuracy)
    # ------------------------------------------------------------------
    best_name = max(results, key=lambda k: results[k]["cv_acc"])
    best_model = results[best_name]["model"]
    print(f"\nBest model: {best_name}")

    # Detailed evaluation of the best model
    y_pred = best_model.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=le.classes_)
    with open(f"{REPORTS_DIR}/classification_report.txt", "w") as f:
        f.write(f"Best model: {best_name}\n\n{report}")
    print("Classification report saved to reports/classification_report.txt")

    # Confusion matrix figure
    fig, ax = plt.subplots(figsize=(16, 14))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=le.classes_,
        xticks_rotation=90, ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}/confusion_matrix.png", dpi=120)
    print("Confusion matrix saved to reports/confusion_matrix.png")

    # Model comparison bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(results.keys())
    ax.bar(names, [results[n]["test_acc"] for n in names], color="#4C72B0")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Model Comparison")
    for i, n in enumerate(names):
        ax.text(i, results[n]["test_acc"] + 0.01,
                f"{results[n]['test_acc']:.3f}", ha="center")
    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}/model_comparison.png", dpi=120)
    print("Model comparison chart saved to reports/model_comparison.png")

    # ------------------------------------------------------------------
    # 6. Save artifacts for the web app
    # ------------------------------------------------------------------
    joblib.dump(best_model, f"{MODELS_DIR}/disease_model.joblib")
    joblib.dump(le, f"{MODELS_DIR}/label_encoder.joblib")
    with open(f"{MODELS_DIR}/symptom_list.json", "w") as f:
        json.dump(symptom_list, f, indent=2)

    print(f"\nSaved: {MODELS_DIR}/disease_model.joblib, "
          f"label_encoder.joblib, symptom_list.json")


if __name__ == "__main__":
    main()
