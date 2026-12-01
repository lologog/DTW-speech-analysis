import librosa
import matplotlib.pyplot as plt
from pathlib import Path

# Analysis parameters
SAMPLE_RATE = 16000
N_MFCC = 13
N_FFT = 1024
HOP_LENGTH = 512
WINDOW = "hann"

# File paths
FILE_1 = "data/recording_1.wav"
FILE_2 = "data/recording_2.wav"
RESULTS_DIR = Path("results")


def load_audio(file_path):
    """Load an audio recording as a mono signal."""
    return librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )


def print_audio_info(signal, sr, name):
    """Display basic audio recording information."""
    print(f"\n{name}:")
    print(f"Sample rate: {sr} Hz")
    print(f"Number of samples: {len(signal)}")
    print(f"Duration: {len(signal) / sr:.3f} s")


def extract_mfcc(signal, sr):
    """Extract MFCC features from an audio signal."""
    return librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window=WINDOW
    )


def print_mfcc_info(mfcc_1, mfcc_2):
    """Display the dimensions of MFCC matrices."""
    print("\nMFCC shapes:")
    print(f"Recording 1: {mfcc_1.shape}")
    print(f"Recording 2: {mfcc_2.shape}")


def plot_mfcc(mfcc_1, mfcc_2):
    """Visualize and save MFCC features."""
    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8),
        layout="constrained"
    )

    vmin = min(mfcc_1.min(), mfcc_2.min())
    vmax = max(mfcc_1.max(), mfcc_2.max())

    for index, mfcc in enumerate([mfcc_1, mfcc_2]):
        image = axes[index].imshow(
            mfcc,
            aspect="auto",
            origin="lower",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax
        )

        axes[index].set_title(
            f"MFCC - Recording {index + 1}"
        )
        axes[index].set_xlabel("Frame index")
        axes[index].set_ylabel("MFCC coefficient")

    fig.colorbar(image, ax=axes, label="MFCC value")

    fig.savefig(
        RESULTS_DIR / "mfcc_comparison.png",
        dpi=300
    )


def calculate_dtw(mfcc_1, mfcc_2):
    """Calculate DTW distance and optimal warping path."""
    D, wp = librosa.sequence.dtw(
        X=mfcc_1,
        Y=mfcc_2,
        metric="euclidean"
    )

    dtw_distance = D[-1, -1]
    normalized_distance = dtw_distance / len(wp)

    return D, wp, dtw_distance, normalized_distance


def print_dtw_info(D, wp, dtw_distance, normalized_distance):
    """Display DTW analysis results."""
    print("\nDTW results:")
    print(f"Cost matrix shape: {D.shape}")
    print(f"Warping path length: {len(wp)}")
    print(f"DTW distance: {dtw_distance:.4f}")
    print(f"Normalized DTW distance: {normalized_distance:.4f}")


def plot_dtw(D, wp):
    """Visualize and save the optimal DTW warping path."""
    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(
        D,
        origin="lower",
        aspect="auto",
        cmap="viridis"
    )

    ax.plot(
        wp[:, 1],
        wp[:, 0],
        color="red",
        linewidth=2,
        label="Optimal warping path"
    )

    ax.set_title(
        "DTW accumulated cost matrix and optimal warping path"
    )
    ax.set_xlabel("Recording 2 - Frame index")
    ax.set_ylabel("Recording 1 - Frame index")

    fig.colorbar(image, ax=ax, label="Accumulated cost")
    ax.legend(loc="upper left")

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "dtw_warping_path.png",
        dpi=300
    )


def main():
    """Execute the speech analysis pipeline."""
    RESULTS_DIR.mkdir(exist_ok=True)

    # Load audio recordings
    signal_1, sr_1 = load_audio(FILE_1)
    signal_2, sr_2 = load_audio(FILE_2)

    # Display audio information
    print_audio_info(signal_1, sr_1, "Recording 1")
    print_audio_info(signal_2, sr_2, "Recording 2")

    # Extract MFCC features
    mfcc_1 = extract_mfcc(signal_1, sr_1)
    mfcc_2 = extract_mfcc(signal_2, sr_2)

    print_mfcc_info(mfcc_1, mfcc_2)

    # Calculate DTW
    D, wp, dtw_distance, normalized_distance = calculate_dtw(
        mfcc_1, mfcc_2
    )

    print_dtw_info(D, wp, dtw_distance, normalized_distance)

    # Visualize results
    plot_mfcc(mfcc_1, mfcc_2)
    plot_dtw(D, wp)

    plt.show()


if __name__ == "__main__":
    main()
