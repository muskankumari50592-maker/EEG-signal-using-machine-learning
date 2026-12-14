import os
import numpy as np


def check_dataset_folder(dataset_path="dataset"):
    """
    Check whether the dataset folder exists
    and contains files.
    """

    if not os.path.exists(dataset_path):
        print("Dataset folder does not exist.")
        return False

    files = os.listdir(dataset_path)

    if len(files) == 0:
        print("Dataset folder is empty.")
        return False

    print("Dataset folder found.")
    print("Files available:")

    for file in files:
        print(" -", file)

    return True


def load_numpy_file(file_path):
    """
    Load EEG data stored in a NumPy .npy file.
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    data = np.load(file_path)

    print("Dataset loaded successfully.")
    print("Data shape:", data.shape)

    return data


def load_npz_file(file_path):
    """
    Load EEG data stored in a NumPy .npz file.
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    data = np.load(file_path)

    print("NPZ dataset loaded successfully.")
    print("Available arrays:")

    for key in data.files:
        print(" -", key, data[key].shape)

    return data


if __name__ == "__main__":

    print("EEG Dataset Loader")
    print("------------------")

    check_dataset_folder("dataset")