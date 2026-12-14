import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def evaluate_models(X, y):

    # Create results folder
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=1.0
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=5
            ))
        ]),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ])
    }

    results = []

    for name, model in models.items():

        print("\n" + "=" * 50)
        print("Model:", name)
        print("=" * 50)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        print("Accuracy :", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall   :", round(recall, 4))
        print("F1 Score :", round(f1, 4))

        # Confusion matrix
        cm = confusion_matrix(
            y_test,
            predictions
        )

        print("\nConfusion Matrix:")
        print(cm)

        # Save confusion matrix image
        display = ConfusionMatrixDisplay(
            confusion_matrix=cm
        )

        display.plot()

        plt.title(
            f"Confusion Matrix - {name}"
        )

        safe_name = name.replace(
            " ",
            "_"
        )

        plt.savefig(
            f"results/confusion_matrix_{safe_name}.png",
            bbox_inches="tight"
        )

        plt.close()

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

    # Create comparison table
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "results/model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)

    print(
        results_df.to_string(
            index=False
        )
    )

    print(
        "\nResults saved to results/model_comparison.csv"
    )

    print(
        "Confusion matrices saved in results folder."
    )


if __name__ == "__main__":

    print("EEG Model Evaluation Test")
    print("-------------------------")

    # Temporary test data only.
    # Replace with real EEG feature data later.

    rng = np.random.default_rng(42)

    X = rng.normal(
        size=(300, 12)
    )

    y = np.array(
        [0] * 100 +
        [1] * 100 +
        [2] * 100
    )

    evaluate_models(
        X,
        y
    )