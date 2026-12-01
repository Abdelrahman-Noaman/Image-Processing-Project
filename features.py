
import numpy as np


def extract_hog(image):
    """
    Extract 324 HOG features from a 28x28 image.
    """

    image = image.astype(np.float32) / 255.0

    # 1. Calculate gradients
    padded = np.pad(image, 1, mode="edge")

    gx = padded[1:-1, 2:] - padded[1:-1, :-2]
    gy = padded[2:, 1:-1] - padded[:-2, 1:-1]

    # 2. Calculate magnitude and orientation
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    angle = np.degrees(np.arctan2(gy, gx)) % 180

    # 3. Divide image into 4x4 cells (each cell is 7x7)
    cell_histograms = np.zeros((4, 4, 9), dtype=np.float32)

    bin_width = 20

    for row in range(4):
        for col in range(4):

            y1 = row * 7
            y2 = y1 + 7

            x1 = col * 7
            x2 = x1 + 7

            cell_magnitude = magnitude[y1:y2, x1:x2]
            cell_angle = angle[y1:y2, x1:x2]

            # Find orientation bins
            bins = cell_angle / bin_width

            lower = np.floor(bins).astype(int) % 9
            upper = (lower + 1) % 9

            weight = bins - np.floor(bins)

            # Vote using gradient magnitude
            hist = np.zeros(9, dtype=np.float32)

            np.add.at(
                hist,
                lower.ravel(),
                (cell_magnitude * (1 - weight)).ravel()
            )

            np.add.at(
                hist,
                upper.ravel(),
                (cell_magnitude * weight).ravel()
            )

            cell_histograms[row, col] = hist

    # 4. Create 2x2 blocks with 50% overlap
    features = []

    for row in range(3):
        for col in range(3):

            block = cell_histograms[
                row:row+2,
                col:col+2,
                :
            ]

            vector = block.flatten()

            # 5. L2-Hys normalization
            norm = np.sqrt(np.sum(vector ** 2) + 1e-6)
            vector = vector / norm

            vector = np.clip(vector, 0, 0.2)

            norm = np.sqrt(np.sum(vector ** 2) + 1e-6)
            vector = vector / norm

            features.extend(vector)

    return np.array(features, dtype=np.float32)


def extract_features(images):
    """Extract HOG features from multiple images."""

    features = []

    total = len(images)

    for i, image in enumerate(images):

        features.append(extract_hog(image))

        if (i + 1) % 1000 == 0:
            print(f"Extracted: {i + 1}/{total}")

    return np.array(features, dtype=np.float32)


if __name__ == "__main__":

    from data import load_mnist
    from preprocess import preprocess_image

    X_train, y_train, _, _ = load_mnist()

    # Test one image
    processed = preprocess_image(X_train[0])

    features = extract_hog(processed)

    print("\nHOG Feature Extraction Test")
    print("Feature shape:", features.shape)
    print("Number of features:", len(features))
    print("Expected features: 324")
