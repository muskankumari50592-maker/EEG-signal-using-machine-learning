
from scipy.io import loadmat
import numpy as np

print("Loading DREAMER dataset...")

data = loadmat(
    "dataset/DREAMER/DREAMER.mat",
    squeeze_me=True,
    struct_as_record=False
)

dreamer = data["DREAMER"]

print("\nDataset Loaded Successfully!")

print("\nEEG Sampling Rate:")
print(dreamer.EEG_SamplingRate)

print("\nECG Sampling Rate:")
print(dreamer.ECG_SamplingRate)

print("\nNumber of Subjects:")
print(dreamer.noOfSubjects)

print("\nNumber of Video Sequences:")
print(dreamer.noOfVideoSequences)

print("\nEEG Electrodes:")
print(dreamer.EEG_Electrodes)

# First subject inspection
subject = dreamer.Data[0]

print("\nFirst Subject Fields:")
print(subject._fieldnames)

# EEG inspection
print("\nEEG Details:")

eeg = subject.EEG

print("EEG Fields:", eeg._fieldnames)

for field in eeg._fieldnames:
    value = getattr(eeg, field)
    print(field, "Type:", type(value),
          "Shape:", getattr(value, "shape", None))

# ECG inspection
print("\nECG Details:")

ecg = subject.ECG

print("ECG Fields:", ecg._fieldnames)

for field in ecg._fieldnames:
    value = getattr(ecg, field)
    print(field, "Type:", type(value),
          "Shape:", getattr(value, "shape", None))

# Emotion scores
print("\nEmotion Scores:")

for field in ["ScoreValence", "ScoreArousal",
              "ScoreDominance"]:
    value = getattr(subject, field)
    print(field, ":", value)

print("\nInspection Completed!")


# First subject, first video EEG signal

print("\n--- EEG Signal Inspection ---")

subject = dreamer.Data[0]

eeg_signal = subject.EEG.stimuli[0]
baseline_signal = subject.EEG.baseline[0]

import numpy as np

eeg_signal = np.asarray(eeg_signal)
baseline_signal = np.asarray(baseline_signal)

print("\nStimuli EEG:")
print("Data Type:", type(eeg_signal))
print("Shape:", eeg_signal.shape)
print("Dimensions:", eeg_signal.ndim)

print("\nBaseline EEG:")
print("Shape:", baseline_signal.shape)

print("\nFirst EEG Samples:")
print(eeg_signal[:5])

print("\nFirst Video Emotion Scores:")
print("Valence:", subject.ScoreValence[0])
print("Arousal:", subject.ScoreArousal[0])
print("Dominance:", subject.ScoreDominance[0])

print("\nEEG Signal Inspection Completed!")
