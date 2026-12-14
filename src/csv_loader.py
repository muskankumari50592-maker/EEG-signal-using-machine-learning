import os
import pandas as pd


def find_csv_files(dataset_folder="dataset"):
    if not os.path.exists(dataset_folder):
        print("Dataset folder does not exist.")
        return []

    csv_files = []

    for file in os.listdir(dataset_folder):
        if file.lower().endswith(".csv"):
            csv_files.append(os.path.join(dataset_folder, file))

    return csv_files


def inspect_dataset(file_path):

    print("=" * 60)
    print("EEG DATASET INSPECTION")
    print("=" * 60)

    print("\nFile:", file_path)

    data = pd.read_csv(file_path)

    print("\nDataset shape:")
    print("Rows   :", data.shape[0])
    print("Columns:", data.shape[1])

    print("\nColumn names:")
    for column in data.columns:
        print(" -", column)

    print("\nFirst 5 rows:")
    print(data.head())

    print("\nMissing values:")
    missing = data.isnull().sum()

    print(missing)

    print("\nData types:")
    print(data.dtypes)

    print("\nPossible label columns:")

    possible_labels = []

    for column in data.columns:

        column_name = column.lower()

        if any(word in column_name for word in [
            "label",
            "emotion",
            "class",
            "target",
            "valence",
            "arousal"
        ]):
            possible_labels.append(column)

    if len(possible_labels) == 0:
        print("No obvious emotion/label column found.")
    else:
        for column in possible_labels:
            print(" -", column)

    print("\n" + "=" * 60)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 60)

    return data


if __name__ == "__main__":

    dataset_folder = "dataset"

    print("=" * 60)
    print("EEG CSV DATASET LOADER")
    print("=" * 60)

    files = find_csv_files(dataset_folder)

    if len(files) == 0:

        print("\nNo CSV dataset found.")
        print("Dataset folder is currently empty.")

        print("\nPlease place your real EEG dataset CSV file inside:")

        print(os.path.abspath(dataset_folder))

    else:

        print("\nCSV files found:")

        for file in files:
            print(" -", file)

        print("\nInspecting first CSV file...")

        inspect_dataset(files[0])