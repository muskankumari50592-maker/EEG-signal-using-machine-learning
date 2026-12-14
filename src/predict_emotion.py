
import os
import joblib
import pandas as pd

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(PROJECT_ROOT, "results", "models")
DATA_PATH = os.path.join(PROJECT_ROOT, "results", "eeg_features.csv")


def load_models():
    """Load all three trained emotion prediction models."""

    models = {}

    targets = ["valence", "arousal", "dominance"]

    for target in targets:

        model_path = os.path.join(
            MODEL_DIR,
            f"best_{target}_model.joblib"
        )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        models[target] = joblib.load(model_path)

    return models


def predict_emotion(input_features, models):
    """Predict Valence, Arousal and Dominance."""

    predictions = {}

    for target, model_data in models.items():

        trained_model = model_data["model"]
        feature_columns = model_data["feature_columns"]

        # Arrange input features in the training column order
        input_data = input_features[feature_columns]

        prediction = trained_model.predict(input_data)[0]

        predictions[target] = int(prediction)

    return predictions


def main():

    print("=" * 55)
    print(" EEG EMOTION RECOGNITION - PREDICTION SYSTEM")
    print("=" * 55)

    # Load trained models
    print("\n[1] Loading trained models...")

    models = load_models()

    print("All three models loaded successfully!")

    # Load EEG feature dataset
    print("\n[2] Loading EEG feature dataset...")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)

    # Select one EEG segment for testing
    print("\n[3] Selecting one EEG segment...")

    feature_columns = models["valence"]["feature_columns"]

    input_features = df[feature_columns].iloc[[0]]

    print("Number of input features:", len(feature_columns))

    # Predict emotions
    print("\n[4] Predicting emotions...")

    predictions = predict_emotion(input_features, models)

    # Display results
    print("\n" + "=" * 55)
    print("          EEG EMOTION PREDICTION RESULT")
    print("=" * 55)

    print("Valence   :", predictions["valence"])
    print("Arousal   :", predictions["arousal"])
    print("Dominance :", predictions["dominance"])

    print("\nPrediction completed successfully!")


if __name__ == "__main__":
    main()
