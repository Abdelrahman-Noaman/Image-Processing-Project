
import numpy as np
import joblib
from pathlib import Path

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from data import load_mnist
from preprocess import preprocess_image
from features import extract_features


# True = 10,000 training images
# False = all 60,000 training images
QUICK_MODE = True

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


def preprocess_dataset(images):
    """Apply preprocessing to all images."""

    processed = []

    for i, image in enumerate(images):
        processed.append(preprocess_image(image))

        if (i + 1) % 1000 == 0:
            print(f"Preprocessed: {i + 1}/{len(images)}")

    return np.array(processed, dtype=np.uint8)


def main():

    # 1. Load dataset
    X_train, y_train, X_test, y_test = load_mnist()

    if QUICK_MODE:
        X_train = X_train[:10000]
        y_train = y_train[:10000]

    print("\nTraining images:", len(X_train))

    # 2. Preprocess training images
    print("\nPreprocessing training images...")
    X_processed = preprocess_dataset(X_train)

    # 3. Prepare raw pixel features for KNN
    X_pixels = X_processed.reshape(len(X_processed), -1).astype(np.float32) / 255.0

    # 4. Extract HOG features for SVM
    print("\nExtracting HOG features...")
    X_hog = extract_features(X_processed)

    # 5. Train KNN
    print("\nTraining KNN...")

    knn = KNeighborsClassifier(
        n_neighbors=3,
        n_jobs=-1
    )

    knn.fit(X_pixels, y_train)

    joblib.dump(knn, MODEL_DIR / "knn_model.pkl")

    print("KNN model saved!")

    # 6. Train Linear SVM
    print("\nTraining Linear SVM...")

    svm = LinearSVC(
        C=1.0,
        max_iter=10000,
        dual="auto",
        random_state=42
    )

    svm.fit(X_hog, y_train)

    joblib.dump(svm, MODEL_DIR / "svm_model.pkl")

    print("SVM model saved!")

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
