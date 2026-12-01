
import time

from data import load_mnist
from train import main as train_model
from evaluate import main as evaluate_model


# True = Faster experiment using 10,000 training images
# False = Full training using 60,000 images
QUICK_MODE = True


def main():

    start_time = time.time()

    print("=" * 45)
    print(" HANDWRITTEN DIGIT RECOGNITION PROJECT")
    print("=" * 45)

    # Stage 1: Load Dataset
    print("\n[1/3] Loading MNIST Dataset...")

    X_train, y_train, X_test, y_test = load_mnist()

    print("Dataset ready!")

    # Stage 2: Train Models
    print("\n[2/3] Training Models...")

    import train

    train.QUICK_MODE = QUICK_MODE
    train_model()

    # Stage 3: Evaluate Models
    print("\n[3/3] Evaluating Models...")

    evaluate_model()

    # Final Summary
    elapsed_time = time.time() - start_time

    print("\n" + "=" * 45)
    print(" PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 45)

    print(f"Training mode: {'Quick' if QUICK_MODE else 'Full'}")
    print(f"Training images: {len(X_train) if not QUICK_MODE else 10000}")
    print(f"Testing images: {len(X_test)}")
    print(f"Execution time: {elapsed_time / 60:.2f} minutes")

    print("\nGenerated folders:")
    print("- models/")
    print("- results/")

    print("\nTo launch the GUI, run:")
    print("python demo.py")


if __name__ == "__main__":
    main()
