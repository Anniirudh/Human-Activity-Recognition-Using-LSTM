import argparse
import joblib
import numpy as np

from tensorflow.keras.models import load_model

from src.data_loader import  load_dataset, ACTIVITY_NAMES

def predict_activity(index=0):

    # Load test dataset
    _, _, _, X_test, y_test, _ = load_dataset()

    if not 0 <= index < len(X_test):
        raise ValueError("Invalid sample index")

    # Load scaler and model
    scaler = joblib.load("models/scaler.pkl")
    model = load_model("models/har_lstm.keras")

    # Select one sample
    sample = X_test[index]

    # Normalize
    sample = scaler.transform(sample)

    # Add batch dimension
    sample = np.expand_dims(sample, axis=0)

    # Predict
    probabilities = model.predict(sample, verbose=0)[0]

    predicted_class = np.argmax(probabilities)

    print("\nPredicted activity:",
          ACTIVITY_NAMES[predicted_class])

    print("Actual activity:",
          ACTIVITY_NAMES[y_test[index]])

    print("\nClass probabilities:")

    for name, probability in zip(
        ACTIVITY_NAMES, probabilities
    ):
        print(f"{name}: {probability:.4f}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--index",
        type=int,
        default=0
    )

    args = parser.parse_args()

    predict_activity(args.index)
