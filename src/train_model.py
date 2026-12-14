
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "results",
    "eeg_features.csv"
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results"
)

MODEL_DIR = os.path.join(
    RESULTS_DIR,
    "models"
)


# -----------------------------------------
# TARGET EMOTION SCORES
# -----------------------------------------

TARGETS = [
    "valence",
    "arousal",
    "dominance"
]


# -----------------------------------------
# CREATE MACHINE LEARNING MODELS
# -----------------------------------------

def create_models():

    models = {

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearSVC(
                random_state=42,
                max_iter=5000
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(
                n_neighbors=5,
                n_jobs=-1
            ))
        ]),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                random_state=42
            ))
        ])
    }

    return models


# -----------------------------------------
# TRAIN AND EVALUATE ALL MODELS
# -----------------------------------------

def train_and_evaluate(X, y, target, groups,
                       train_indices, test_indices):

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    print("\n" + "=" * 60)
    print("TARGET:", target.upper())
    print("=" * 60)

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print(
        "Training subjects:",
        len(np.unique(groups[train_indices]))
    )

    print(
        "Testing subjects:",
        len(np.unique(groups[test_indices]))
    )

    if y_train.nunique() < 2:
        raise ValueError(
            f"Training data has insufficient classes for {target}."
        )

    results = []
    best_model = None
    best_f1 = -1
    best_model_name = ""

    models = create_models()

    for name, model in models.items():

        print("\nTraining:", name)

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

        results.append({
            "Target": target,
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        # Save confusion matrix
        labels = sorted(y.unique())

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=labels
        )

        cm_df = pd.DataFrame(
            cm,
            index=labels,
            columns=labels
        )

        cm_path = os.path.join(
            RESULTS_DIR,
            f"confusion_matrix_{target}_{name.replace(' ', '_')}.csv"
        )

        cm_df.to_csv(cm_path)

        # Select best model using weighted F1 score
        if f1 > best_f1:

            best_f1 = f1
            best_model = model
            best_model_name = name

    # Save best model for this target
    model_path = os.path.join(
        MODEL_DIR,
        f"best_{target}_model.joblib"
    )

    joblib.dump(
        {
            "model": best_model,
            "target": target,
            "best_model_name": best_model_name,
            "best_f1_score": best_f1,
            "feature_columns": list(X.columns)
        },
        model_path
    )

    print("\nBest model for", target, ":", best_model_name)
    print("Best F1 Score:", round(best_f1, 4))
    print("Saved model:", model_path)

    return results


# -----------------------------------------
# MAIN FUNCTION
# -----------------------------------------

def main():

    print("=" * 60)
    print(" EEG EMOTION RECOGNITION - MODEL TRAINING")
    print("=" * 60)

    # STEP 1: Load dataset

    print("\n[1] Loading EEG feature dataset...")

    if not os.path.exists(DATA_PATH):

        print("ERROR: Feature dataset not found!")
        print("Expected location:", DATA_PATH)
        return

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)

    # STEP 2: Select features

    feature_columns = [
        column for column in df.columns
        if column.startswith("channel_")
    ]

    if len(feature_columns) != 168:

        raise ValueError(
            f"Expected 168 features, found {len(feature_columns)}."
        )

    print("Number of EEG features:", len(feature_columns))

    # STEP 3: Clean dataset

    print("\n[2] Checking dataset...")

    required_columns = (
        feature_columns
        + TARGETS
        + ["subject"]
    )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=required_columns
    ).reset_index(drop=True)

    print("Clean dataset shape:", df.shape)

    # STEP 4: Prepare features and subjects

    X = df[feature_columns].astype(float)

    groups = df["subject"].to_numpy()

    # STEP 5: Subject-wise train-test split

    print("\n[3] Splitting dataset by subjects...")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(
            X,
            groups=groups
        )
    )

    train_subjects = set(groups[train_indices])
    test_subjects = set(groups[test_indices])

    if train_subjects.intersection(test_subjects):

        raise ValueError(
            "Subject leakage detected!"
        )

    print("Training subjects:", sorted(train_subjects))
    print("Testing subjects:", sorted(test_subjects))
    print("No subject overlap detected.")

    # STEP 6: Create output folders

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    all_results = []

    # STEP 7: Train three emotion prediction models

    for target in TARGETS:

        print("\nPreparing", target.upper(), "prediction...")

        y = df[target].astype(int)

        target_results = train_and_evaluate(
            X,
            y,
            target,
            groups,
            train_indices,
            test_indices
        )

        all_results.extend(target_results)

    # STEP 8: Save comparison results

    results_df = pd.DataFrame(all_results)

    results_path = os.path.join(
        RESULTS_DIR,
        "model_comparison.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n" + "=" * 60)
    print(" FINAL MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.to_string(index=False)
    )

    print("\nModel comparison saved:", results_path)

    print("\nAll three emotion prediction tasks completed!")

    print("\nSaved models:")
    print("1. best_valence_model.joblib")
    print("2. best_arousal_model.joblib")
    print("3. best_dominance_model.joblib")

    print("\nModel training completed successfully!")


if __name__ == "__main__":

    main()
