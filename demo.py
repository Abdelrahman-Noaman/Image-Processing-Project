
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
import joblib

from preprocess import preprocess_image
from features import extract_hog


# Load trained models
try:
    knn = joblib.load("models/knn_model.pkl")
    svm = joblib.load("models/svm_model.pkl")
except FileNotFoundError:
    raise SystemExit(
        "Models not found! Run train.py first."
    )


# Drawing settings
CANVAS_SIZE = 280
BRUSH_SIZE = 18

drawing = np.zeros(
    (CANVAS_SIZE, CANVAS_SIZE),
    dtype=np.uint8
)

last_x = None
last_y = None


def start_drawing(event):
    global last_x, last_y

    last_x = event.x
    last_y = event.y

    cv2.circle(
        drawing,
        (event.x, event.y),
        BRUSH_SIZE // 2,
        255,
        -1
    )

    canvas.create_oval(
        event.x - BRUSH_SIZE // 2,
        event.y - BRUSH_SIZE // 2,
        event.x + BRUSH_SIZE // 2,
        event.y + BRUSH_SIZE // 2,
        fill="white",
        outline="white"
    )


def draw(event):
    global last_x, last_y

    x = max(0, min(event.x, CANVAS_SIZE - 1))
    y = max(0, min(event.y, CANVAS_SIZE - 1))

    if last_x is not None:
        cv2.line(
            drawing,
            (last_x, last_y),
            (x, y),
            255,
            BRUSH_SIZE
        )

        canvas.create_line(
            last_x, last_y, x, y,
            fill="white",
            width=BRUSH_SIZE,
            capstyle=tk.ROUND,
            smooth=True
        )

    last_x = x
    last_y = y


def stop_drawing(event):
    global last_x, last_y

    last_x = None
    last_y = None


def clear_canvas():
    global drawing

    drawing[:] = 0
    canvas.delete("all")
    result_label.config(text="Draw a digit and click Predict")


def predict(image):

    # Preprocess image
    processed = preprocess_image(image)

    # KNN prediction using raw pixels
    pixels = processed.reshape(1, -1).astype(np.float32) / 255.0
    knn_prediction = knn.predict(pixels)[0]

    # SVM prediction using HOG
    hog_features = extract_hog(processed).reshape(1, -1)
    svm_prediction = svm.predict(hog_features)[0]

    result_label.config(
        text=(
            f"KNN Prediction: {knn_prediction}\n"
            f"SVM Prediction: {svm_prediction}"
        )
    )


def predict_drawing():

    if not np.any(drawing):
        messagebox.showwarning(
            "Empty Canvas",
            "Please draw a digit first."
        )
        return

    predict(drawing.copy())


def load_image():

    file_path = filedialog.askopenfilename(
        filetypes=[
            ("Image Files", "*.png *.jpg *.jpeg *.bmp")
        ]
    )

    if not file_path:
        return

    image = cv2.imread(file_path)

    if image is None:
        messagebox.showerror(
            "Error",
            "Could not open this image."
        )
        return

    predict(image)


# Create application window
root = tk.Tk()
root.title("Handwritten Digit Recognition")
root.geometry("500x700")
root.resizable(False, False)
root.configure(bg="#202124")


# Title
title = tk.Label(
    root,
    text="Digit Recognition",
    font=("Arial", 22, "bold"),
    fg="white",
    bg="#202124"
)
title.pack(pady=15)


# Drawing canvas
canvas = tk.Canvas(
    root,
    width=CANVAS_SIZE,
    height=CANVAS_SIZE,
    bg="black",
    highlightthickness=2,
    highlightbackground="#777777"
)
canvas.pack(pady=10)

canvas.bind("<Button-1>", start_drawing)
canvas.bind("<B1-Motion>", draw)
canvas.bind("<ButtonRelease-1>", stop_drawing)


# Buttons
button_frame = tk.Frame(root, bg="#202124")
button_frame.pack(pady=10)


tk.Button(
    button_frame,
    text="Predict Drawing",
    command=predict_drawing,
    width=16,
    bg="#4CAF50",
    fg="white",
    font=("Arial", 10, "bold")
).grid(row=0, column=0, padx=5)


tk.Button(
    button_frame,
    text="Clear",
    command=clear_canvas,
    width=10,
    bg="#555555",
    fg="white"
).grid(row=0, column=1, padx=5)


tk.Button(
    root,
    text="Load Image",
    command=load_image,
    width=20,
    bg="#2878C8",
    fg="white",
    font=("Arial", 10, "bold")
).pack(pady=5)


# Prediction result
result_label = tk.Label(
    root,
    text="Draw a digit and click Predict",
    font=("Arial", 14, "bold"),
    fg="white",
    bg="#202124",
    justify="center"
)
result_label.pack(pady=20)


root.mainloop()
