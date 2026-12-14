
import numpy as np
from scipy.signal import butter, filtfilt


def bandpass_filter(signal, lowcut=0.5, highcut=45.0, fs=128):
    """
    Apply a Butterworth band-pass filter to EEG data.

    Supports:
        1D signal: (samples,)
        2D signal: (samples, channels)

    Parameters:
        signal  : EEG signal
        lowcut  : Lower frequency in Hz
        highcut : Upper frequency in Hz
        fs      : Sampling frequency in Hz

    Returns:
        Filtered EEG signal
    """

    signal = np.asarray(signal, dtype=float)

    if signal.ndim not in (1, 2):
        raise ValueError("Signal must be a 1D or 2D array.")

    if signal.shape[0] < 20:
        raise ValueError("EEG signal is too short for filtering.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or infinite values.")

    nyquist = fs / 2

    if not (0 < lowcut < highcut < nyquist):
        raise ValueError("Invalid frequency limits.")

    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(
        N=4,
        Wn=[low, high],
        btype="band"
    )

    filtered_signal = filtfilt(
        b,
        a,
        signal,
        axis=0
    )

    return filtered_signal


def normalize_signal(signal):
    """
    Standardize EEG signal using z-score normalization.

    For 2D EEG data, each channel is normalized separately.
    """

    signal = np.asarray(signal, dtype=float)

    if signal.ndim not in (1, 2):
        raise ValueError("Signal must be a 1D or 2D array.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or infinite values.")

    mean = np.mean(signal, axis=0, keepdims=True)
    std = np.std(signal, axis=0, keepdims=True)

    std = np.where(std == 0, 1, std)

    normalized = (signal - mean) / std

    return normalized


def preprocess_eeg(signal, fs=128):
    """
    Complete EEG preprocessing pipeline.

    Steps:
        1. Convert signal to numerical array
        2. Band-pass filtering
        3. Z-score normalization

    Supports 1D and 2D EEG signals.
    """

    signal = np.asarray(signal, dtype=float)

    filtered = bandpass_filter(
        signal,
        lowcut=0.5,
        highcut=45.0,
        fs=fs
    )

    normalized = normalize_signal(filtered)

    return normalized


if __name__ == "__main__":

    # Test using a temporary EEG signal

    fs = 128
    duration = 10

    time = np.arange(0, duration, 1 / fs)

    eeg_signal = (
        np.sin(2 * np.pi * 10 * time)
        + 0.5 * np.sin(2 * np.pi * 20 * time)
        + 0.2 * np.random.randn(len(time))
    )

    processed_signal = preprocess_eeg(eeg_signal, fs)

    print("\nEEG Preprocessing Test")
    print("----------------------")

    print("Original samples:",
          len(eeg_signal))

    print("Processed samples:",
          len(processed_signal))

    print("Mean after normalization:",
          round(np.mean(processed_signal), 4))

    print("Std after normalization:",
          round(np.std(processed_signal), 4))

    # Test using 14-channel EEG data

    multi_channel_signal = np.random.randn(1280, 14)

    processed_multi_channel = preprocess_eeg(
        multi_channel_signal,
        fs
    )

    print("\n14-Channel EEG Test")
    print("-------------------")

    print("Original shape:",
          multi_channel_signal.shape)

    print("Processed shape:",
          processed_multi_channel.shape)

    print("Channel means:",
          np.round(np.mean(processed_multi_channel, axis=0), 4))

    print("Channel standard deviations:",
          np.round(np.std(processed_multi_channel, axis=0), 4))

    print("\nPreprocessing completed successfully!")
