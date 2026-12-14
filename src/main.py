
import os
import csv
import numpy as np
from scipy.io import loadmat

from preprocessing import preprocess_eeg
from segmentation import segment_signal
from feature_extraction import extract_multichannel_features


# Project folder location
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# DREAMER dataset location
DATASET_PATH = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "DREAMER",
    "DREAMER.mat"
)

# Output CSV location
OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "results",
    "eeg_features.csv"
)


def main():

    print("=" * 60)
    print(" EEG EMOTION RECOGNITION USING DREAMER DATASET")
    print("=" * 60)

    fs = 128

    # -----------------------------------------
    # STEP 1: Load DREAMER dataset
    # -----------------------------------------

    print("\n[1] Loading DREAMER dataset...")

    if not os.path.exists(DATASET_PATH):
        print("ERROR: DREAMER.mat file not found!")
        print("Expected location:", DATASET_PATH)
        return

    mat = loadmat(
        DATASET_PATH,
        squeeze_me=True,
        struct_as_record=False
    )

    dreamer = mat["DREAMER"]
    subjects = np.atleast_1d(dreamer.Data)

    print("Dataset loaded successfully.")
    print("Number of subjects:", len(subjects))
    print("Sampling rate:", fs, "Hz")

    # -----------------------------------------
    # STEP 2: Prepare output CSV
    # -----------------------------------------

    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True
    )

    feature_names = [
        "mean",
        "std",
        "variance",
        "minimum",
        "maximum",
        "median",
        "rms",
        "delta_power",
        "theta_power",
        "alpha_power",
        "beta_power",
        "gamma_power"
    ]

    fieldnames = [
        "subject",
        "video",
        "segment",
        "valence",
        "arousal",
        "dominance"
    ]

    for channel in range(1, 15):
        for name in feature_names:
            fieldnames.append(
                f"channel_{channel}_{name}"
            )

    total_segments = 0

    # -----------------------------------------
    # STEP 3: Process all subjects and videos
    # -----------------------------------------

    print("\n[2] Processing EEG signals...")

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for subject_index, subject in enumerate(subjects):

            subject_number = subject_index + 1

            print(
                f"\nProcessing Subject "
                f"{subject_number}/{len(subjects)}"
            )

            eeg_videos = subject.EEG.stimuli

            valence_scores = np.atleast_1d(
                subject.ScoreValence
            )

            arousal_scores = np.atleast_1d(
                subject.ScoreArousal
            )

            dominance_scores = np.atleast_1d(
                subject.ScoreDominance
            )

            for video_index, eeg_signal in enumerate(eeg_videos):

                video_number = video_index + 1

                eeg_signal = np.asarray(
                    eeg_signal,
                    dtype=float
                )

                # Preprocessing
                processed_signal = preprocess_eeg(
                    eeg_signal,
                    fs=fs
                )

                # Segmentation
                segments = segment_signal(
                    processed_signal,
                    fs=fs,
                    window_seconds=4,
                    overlap=0.5
                )

                # Emotion scores for this video
                valence = int(
                    valence_scores[video_index]
                )

                arousal = int(
                    arousal_scores[video_index]
                )

                dominance = int(
                    dominance_scores[video_index]
                )

                # Feature extraction for each segment
                for segment_index, segment in enumerate(segments):

                    features = extract_multichannel_features(
                        segment,
                        fs=fs
                    )

                    row = {
                        "subject": subject_number,
                        "video": video_number,
                        "segment": segment_index + 1,
                        "valence": valence,
                        "arousal": arousal,
                        "dominance": dominance
                    }

                    row.update(features)

                    writer.writerow(row)

                    total_segments += 1

            print(
                f"Subject {subject_number} completed."
            )

    # -----------------------------------------
    # STEP 4: Final result
    # -----------------------------------------

    print("\n" + "=" * 60)
    print(" EEG PROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nTotal subjects:", len(subjects))
    print("Total EEG segments:", total_segments)
    print("Features per segment:", len(feature_names) * 14)

    print("\nSaved feature dataset:")
    print(OUTPUT_PATH)

    print("\nProcessing pipeline:")
    print("DREAMER Dataset")
    print("      |")
    print("Preprocessing")
    print("      |")
    print("Segmentation")
    print("      |")
    print("Feature Extraction")
    print("      |")
    print("168 EEG Features + Emotion Scores")
    print("      |")
    print("eeg_features.csv")


if __name__ == "__main__":
    main()
