
import numpy as np
from scipy.signal import welch


def statistical_features(signal):
    """Extract statistical features from one EEG channel."""

    signal = np.asarray(signal, dtype=float)

    return {
        "mean": np.mean(signal),
        "std": np.std(signal),
        "variance": np.var(signal),
        "minimum": np.min(signal),
        "maximum": np.max(signal),
        "median": np.median(signal),
        "rms": np.sqrt(np.mean(signal ** 2))
    }


def band_power(signal, fs, low_freq, high_freq):
    """Calculate EEG frequency band power."""

    frequencies, power = welch(
        signal,
        fs=fs,
        nperseg=min(256, len(signal))
    )

    band = (frequencies >= low_freq) & (frequencies < high_freq)

    if np.sum(band) < 2:
        return 0.0

    return np.trapezoid(power[band], frequencies[band])


def frequency_features(signal, fs=128):
    """Extract EEG frequency band powers."""

    return {
        "delta_power": band_power(signal, fs, 0.5, 4),
        "theta_power": band_power(signal, fs, 4, 8),
        "alpha_power": band_power(signal, fs, 8, 13),
        "beta_power": band_power(signal, fs, 13, 30),
        "gamma_power": band_power(signal, fs, 30, 45)
    }


def extract_features(signal, fs=128):
    """Extract features from one EEG channel."""

    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1:
        raise ValueError("Signal must be 1D.")

    if len(signal) == 0:
        raise ValueError("Signal is empty.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains invalid values.")

    features = {}

    features.update(statistical_features(signal))
    features.update(frequency_features(signal, fs))

    return features


def extract_multichannel_features(segment, fs=128):
    """
    Extract features from all EEG channels.

    Input shape: (samples, channels)
    """

    segment = np.asarray(segment, dtype=float)

    if segment.ndim != 2:
        raise ValueError("Segment must be a 2D array.")

    all_features = {}

    for channel in range(segment.shape[1]):

        channel_signal = segment[:, channel]

        features = extract_features(channel_signal, fs)

        for name, value in features.items():

            feature_name = f"channel_{channel + 1}_{name}"

            all_features[feature_name] = value

    return all_features


if __name__ == "__main__":

    fs = 128
    duration = 4

    time = np.arange(0, duration, 1 / fs)

    # Test with 14 EEG channels
    signal = np.zeros((len(time), 14))

    for channel in range(14):

        signal[:, channel] = (
            np.sin(2 * np.pi * 10 * time)
            + 0.5 * np.sin(2 * np.pi * 20 * time)
            + 0.2 * np.random.randn(len(time))
        )

    features = extract_multichannel_features(signal, fs)

    print("=" * 55)
    print("EEG FEATURE EXTRACTION TEST")
    print("=" * 55)

    print("\nOriginal EEG Shape:", signal.shape)

    print("Number of EEG Channels:", 14)

    print("Features per Channel:", 12)

    print("Total Extracted Features:", len(features))

    print("\nFirst 12 Extracted Features:")

    for name, value in list(features.items())[:12]:
        print(f"{name}: {value:.6f}")

    print("\nFeature extraction completed successfully!")
