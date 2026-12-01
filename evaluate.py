
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from data import load_mnist
from preprocess import preprocess_image
from features import extract_features


MODEL_DIR = Path("models")
RESULT_DIR = Path("results")

RESULT_DIR.mkdir(exist_ok=True)


def preprocess_dataset(images):
    """Preprocess all test images."""

    processed = []

    for i, image in enumerate(images):
        processed.append(preprocess_image(image))

        if (i + 1) % 1000 == 0:
            print(f"Preprocessed: {i + 1}/{len(images)}")

    return np.array(processed, dtype=np.uint8)


def evaluate_model(name, model, X, y):
    """Evaluate a model and save its results."""

    print(f"\nEvaluating {name}...")

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)

    print(f"{name} Accuracy: {accuracy * 100:.2f}%")

    # Classification metrics
    report = classification_report(
        y,
        predictions,
        labels=list(range(10)),
        output_dict=True,
        zero_division=0
    )

    # Save per-class metrics
    class_metrics = []

    for digit in range(10):
        metrics = report[str(digit)]

        class_metrics.append({
            "Digit": digit,
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1-Score": metrics["f1-score"],
            "Support": metrics["support"]
        })

    pd.DataFrame(class_metrics).to_csv(
        RESULT_DIR / f"{name.lower()}_per_class_metrics.csv",
        index=False
    )

    # Save confusion matrix
    cm = confusion_matrix(y, predictions, labels=range(10))

    np.savetxt(
        RESULT_DIR / f"{name.lower()}_confusion_matrix.csv",
        cm,
        delimiter=",",
        fmt="%d"
    )

    # Plot confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=range(10)
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / f"{name.lower()}_confusion_matrix.png",
        dpi=200
    )

    plt.close()

    return accuracy


def main():

    # 1. Load test data
    _, _, X_test, y_test = load_mnist()

    print("\nPreprocessing test images...")
    X_processed = preprocess_dataset(X_test)

    # 2. Prepare raw pixels for KNN
    X_pixels = (
        X_processed.reshape(len(X_processed), -1).astype(np.float32) / 255.0
    )

    # 3. Extract HOG features for SVM
    print("\nExtracting HOG features...")
    X_hog = extract_features(X_processed)

    # 4. Load trained models
    print("\nLoading models...")

    knn = joblib.load(MODEL_DIR / "knn_model.pkl")
    svm = joblib.load(MODEL_DIR / "svm_model.pkl")

    # 5. Evaluate both models
    knn_accuracy = evaluate_model(
        "KNN", knn, X_pixels, y_test
    )

    svm_accuracy = evaluate_model(
        "SVM", svm, X_hog, y_test
    )

    # 6. Save comparison
    comparison = pd.DataFrame({
        "Model": ["KNN", "SVM"],
        "Accuracy": [knn_accuracy, svm_accuracy]
    })

    comparison.to_csv(
        RESULT_DIR / "metrics.csv",
        index=False
    )

    print("\n========== FINAL RESULTS ==========")
    print(comparison.to_string(index=False))

    print("\nAll evaluation results saved in the results folder!")


if __name__ == "__main__":
    main()
