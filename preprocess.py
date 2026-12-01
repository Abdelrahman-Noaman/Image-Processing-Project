
import cv2
import numpy as np


def preprocess_image(image, return_stages=False):
    """
    Prepare a digit image for recognition.

    Input: grayscale or color image
    Output: 28x28 image with white digit on black background
    """

    stages = {}

    # 1. Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = gray.astype(np.uint8)
    stages["Grayscale"] = gray

    # 2. Detect foreground polarity and apply Otsu threshold
    border = np.concatenate([
        gray[0, :], gray[-1, :],
        gray[:, 0], gray[:, -1]
    ])

    if np.median(border) > np.median(gray):
        threshold_type = cv2.THRESH_BINARY_INV
    else:
        threshold_type = cv2.THRESH_BINARY

    _, binary = cv2.threshold(
        gray, 0, 255,
        threshold_type + cv2.THRESH_OTSU
    )

    stages["Otsu Threshold"] = binary

    # 3. Remove noise using median filter
    filtered = cv2.medianBlur(binary, 3)
    stages["Median Filter"] = filtered

    # 4. Remove connected components smaller than 5 pixels
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        filtered, connectivity=8
    )

    clean = np.zeros_like(filtered)

    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= 5:
            clean[labels == i] = 255

    stages["Noise Removal"] = clean

    # 5. Crop around the digit
    points = cv2.findNonZero(clean)

    if points is None:
        result = np.zeros((28, 28), dtype=np.uint8)
        return (result, stages) if return_stages else result

    x, y, w, h = cv2.boundingRect(points)
    cropped = clean[y:y+h, x:x+w]

    stages["Crop"] = cropped

    # 6. Resize while preserving aspect ratio
    scale = 20.0 / max(w, h)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )

    stages["Resize"] = resized

    # 7. Pad to 28x28
    canvas = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[
        y_offset:y_offset+new_h,
        x_offset:x_offset+new_w
    ] = resized

    stages["Padding"] = canvas

    # 8. Center by center of mass
    moments = cv2.moments(canvas)

    if moments["m00"] != 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        shift_x = int(round(13.5 - cx))
        shift_y = int(round(13.5 - cy))

        matrix = np.float32([
            [1, 0, shift_x],
            [0, 1, shift_y]
        ])

        centered = cv2.warpAffine(
            canvas,
            matrix,
            (28, 28),
            borderValue=0
        )
    else:
        centered = canvas

    stages["Center of Mass"] = centered

    if return_stages:
        return centered, stages

    return centered


def show_stages(image):
    """Display all preprocessing stages for one image."""

    import matplotlib.pyplot as plt

    result, stages = preprocess_image(image, return_stages=True)

    plt.figure(figsize=(12, 6))

    for i, (name, stage) in enumerate(stages.items()):
        plt.subplot(2, 4, i + 1)
        plt.imshow(stage, cmap="gray")
        plt.title(name)
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    return result


if __name__ == "__main__":

    # Test using the first MNIST image
    from data import load_mnist

    X_train, y_train, _, _ = load_mnist()

    image = X_train[0]

    result = show_stages(image)

    print("Original label:", y_train[0])
    print("Processed image shape:", result.shape)
