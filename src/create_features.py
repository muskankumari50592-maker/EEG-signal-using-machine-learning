import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing import preprocess_eeg
from feature_extraction import extract_features
from segmentation import segment_signal


def create_test_signal(fs=128, duration=20):
    """
    Create a temporary EEG-like signal for pipeline testing.
    This is NOT a real EEG dataset.
    """

    time = np.arange(0, duration, 1 / fs)

    signal = (
        np.sin(2 * np.pi * 10 * time)
        + 0.5 * np.sin(2 * np.pi * 20 * time)
        + 0.2 * np.random.randn(len(time))
    )

    return signal


def create_feature_table():

    print("=" * 60)
    print("EEG SEGMENTATION + FEATURE EXTRACTION")
    print("=" * 60)

    fs = 128

    # -------------------------------------------------
    # 1. Create temporary EEG-like signal
    # -------------------------------------------------

    print("\n[1] Creating test EEG signal...")

    signal = create_test_signal(
        fs=fs,
        duration=20
    )

    print("Original samples:", len(signal))
    print("Sampling frequency:", fs, "Hz")

    # -------------------------------------------------
    # 2. Segment EEG signal
    # -------------------------------------------------

    print("\n[2] Segmenting EEG signal...")

    segments = segment_signal(
        signal,
        fs=fs,
        window_seconds=4,
        overlap=0.5
    )

    print("Window length: 4 seconds")
    print("Overlap: 50%")
    print("Number of segments:", len(segments))

    if len(segments) == 0:
        print("No segments created.")
        return

    print("Samples per segment:", segments.shape[1])

    # -------------------------------------------------
    # 3. Preprocess each segment
    # -------------------------------------------------

    print("\n[3] Preprocessing EEG segments...")

    feature_rows = []

    for i, segment in enumerate(segments):

        processed_segment = preprocess_eeg(
            segment,
            fs=fs
        )

        # -------------------------------------------------
        # 4. Extract features
        # -------------------------------------------------

        features = extract_features(
            processed_segment,
            fs=fs
        )

        # Add segment number
        features["segment"] = i + 1

        feature_rows.append(features)

    # -------------------------------------------------
    # 5. Create feature table
    # -------------------------------------------------

    print("\n[4] Creating feature table...")

    feature_table = pd.DataFrame(feature_rows)

    # Put segment column first
    columns = ["segment"] + [
        column for column in feature_table.columns
        if column != "segment"
    ]

    feature_table = feature_table[columns]

    # -------------------------------------------------
    # 6. Save feature table
    # -------------------------------------------------

    os.makedirs("results", exist_ok=True)

    output_file = "results/test_eeg_features.csv"

    feature_table.to_csv(
        output_file,
        index=False
    )

    print("\n[5] Feature table saved successfully.")

    print("File:", output_file)

    # -------------------------------------------------
    # 7. Display table
    # -------------------------------------------------

    print("\nFeature Table:")
    print("-" * 60)

    print(feature_table.to_string(index=False))

    print("\nFeature table shape:", feature_table.shape)

    print("\n" + "=" * 60)
    print("EEG FEATURE PIPELINE COMPLETED")
    print("=" * 60)

    print("\nPipeline:")
    print("EEG Signal")
    print("    ↓")
    print("Segmentation")
    print("    ↓")
    print("Preprocessing")
    print("    ↓")
    print("Feature Extraction")
    print("    ↓")
    print("Feature Table")
    print("    ↓")
    print("Machine Learning")


if __name__ == "__main__":
    create_feature_table()