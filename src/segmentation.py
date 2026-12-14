
import numpy as np


def segment_signal(signal, fs=128, window_seconds=4, overlap=0.5):
    """
    Divide EEG signals into fixed-length overlapping windows.

    Supports:
        1D: (samples,)
        2D: (samples, channels)

    Returns:
        1D input: (segments, window_samples)
        2D input: (segments, window_samples, channels)
    """

    signal = np.asarray(signal, dtype=float)

    if signal.ndim not in (1, 2):
        raise ValueError("Signal must be a 1D or 2D array.")

    if signal.shape[0] == 0:
        raise ValueError("EEG signal is empty.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or infinite values.")

    if fs <= 0 or window_seconds <= 0:
        raise ValueError("Sampling rate and window duration must be positive.")

    if not 0 <= overlap < 1:
        raise ValueError("Overlap must be between 0 and 1.")

    window_size = int(fs * window_seconds)

    step_size = int(window_size * (1 - overlap))

    if step_size <= 0:
        raise ValueError("Step size must be greater than zero.")

    if signal.shape[0] < window_size:
        if signal.ndim == 1:
            return np.empty((0, window_size))

        return np.empty((0, window_size, signal.shape[1]))

    segments = []

    start = 0

    while start + window_size <= signal.shape[0]:

        segment = signal[start:start + window_size]

        segments.append(segment)

        start += step_size

    return np.asarray(segments)


if __name__ == "__main__":

    print("=" * 55)
    print("EEG SIGNAL SEGMENTATION TEST")
    print("=" * 55)

    # Test 1: Single-channel EEG signal

    fs = 128
    duration = 20

    time = np.arange(0, duration, 1 / fs)

    signal = (
        np.sin(2 * np.pi * 10 * time)
        + 0.5 * np.sin(2 * np.pi * 20 * time)
        + 0.2 * np.random.randn(len(time))
    )

    print("\nSingle Channel EEG Test")

    segments = segment_signal(
        signal,
        fs=fs,
        window_seconds=4,
        overlap=0.5
    )

    print("Original samples:", len(signal))
    print("Number of segments:", len(segments))
    print("Segment shape:", segments.shape)

    # Test 2: 14-channel EEG signal

    multi_channel_signal = np.random.randn(2560, 14)

    print("\n14-Channel EEG Test")

    multi_segments = segment_signal(
        multi_channel_signal,
        fs=fs,
        window_seconds=4,
        overlap=0.5
    )

    print("Original shape:", multi_channel_signal.shape)
    print("Number of segments:", len(multi_segments))
    print("Segment shape:", multi_segments.shape)

    print("\nExpected segment shape: (9, 512, 14)")

    print("\nEEG segmentation completed successfully!")
