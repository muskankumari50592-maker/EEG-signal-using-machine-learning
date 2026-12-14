import os
import sys

print("=" * 50)
print("EEG EMOTION RECOGNITION - PROJECT CHECK")
print("=" * 50)

print("\nPython:")
print(sys.version)

print("\nProject folders:")

folders = [
    "dataset",
    "models",
    "results",
    "src"
]

for folder in folders:
    if os.path.isdir(folder):
        print(f"[OK] {folder}")
    else:
        print(f"[MISSING] {folder}")

print("\nSource files:")

files = [
    "src/main.py",
    "src/data_loader.py",
    "src/preprocessing.py",
    "src/feature_extraction.py",
    "src/train_model.py",
    "src/create_features.py"
]

for file in files:
    if os.path.isfile(file):
        print(f"[OK] {file}")
    else:
        print(f"[MISSING] {file}")

print("\nDataset status:")

dataset_files = os.listdir("dataset")

if len(dataset_files) == 0:
    print("[WAITING] Dataset folder is empty.")
else:
    for file in dataset_files:
        print("[FOUND]", file)

print("\n" + "=" * 50)
print("PROJECT CHECK COMPLETED")
print("=" * 50)