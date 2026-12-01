import librosa
import matplotlib.pyplot as plt

# Analysis parameters
SAMPLE_RATE = 16000
N_MFCC = 13
N_FFT = 1024
HOP_LENGTH = 512
WINDOW = "hann"

# Audio file paths
FILE_1 = "data/recording_1.wav"
FILE_2 = "data/recording_2.wav"

# Load audio recordings
signal_1, sr_1 = librosa.load(FILE_1, sr=SAMPLE_RATE, mono=True)
signal_2, sr_2 = librosa.load(FILE_2, sr=SAMPLE_RATE, mono=True)

# Display recording information
print("Recording 1:")
print(f"Sample rate: {sr_1} Hz")
print(f"Number of samples: {len(signal_1)}")
print(f"Duration: {len(signal_1) / sr_1:.3f} s")

print("\nRecording 2:")
print(f"Sample rate: {sr_2} Hz")
print(f"Number of samples: {len(signal_2)}")
print(f"Duration: {len(signal_2) / sr_2:.3f} s")

# Extract MFCC features
mfcc_1 = librosa.feature.mfcc(
    y=signal_1,
    sr=sr_1,
    n_mfcc=N_MFCC,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    window=WINDOW
)

mfcc_2 = librosa.feature.mfcc(
    y=signal_2,
    sr=sr_2,
    n_mfcc=N_MFCC,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    window=WINDOW
)

# Display MFCC dimentions
print("\nMFCC shapes:")
print(f"Recording 1: {mfcc_1.shape}")
print(f"Recording 2: {mfcc_2.shape}")

# Visualize MFCC features
fig, axes = plt.subplots(
    2, 1, figsize=(12, 8),
    layout="constrained"
)

vmin = min(mfcc_1.min(), mfcc_2.min())
vmax = max(mfcc_1.max(), mfcc_2.max())

axes[0].imshow(
    mfcc_1,
    aspect="auto",
    origin="lower",
    cmap="viridis",
    vmin=vmin,
    vmax=vmax
)
axes[0].set_title("MFCC - Recording 1")
axes[0].set_xlabel("Frame index")
axes[0].set_ylabel("MFCC coefficient")

image = axes[1].imshow(
    mfcc_2,
    aspect="auto",
    origin="lower",
    cmap="viridis",
    vmin=vmin,
    vmax=vmax
)
axes[1].set_title("MFCC - Recording 2")
axes[1].set_xlabel("Frame index")
axes[1].set_ylabel("MFCC coefficient")

fig.colorbar(image, ax=axes, label="MFCC value")

plt.savefig("results/mfcc_comparison.png", dpi=300)
plt.show()

# Calculate Dynamic Time Warping
D, wp = librosa.sequence.dtw(
    X=mfcc_1,
    Y=mfcc_2,
    metric="euclidean"
)

# Calculate DTW distance
dtw_distance = D[-1, -1]

# Calculate normalized DTW distance
normalized_distance = dtw_distance / len(wp)

# Display DTW results
print("\nDTW results:")
print(f"Cost matrix shape: {D.shape}")
print(f"Warping path length: {len(wp)}")
print(f"DTW distance: {dtw_distance:.4f}")
print(f"Normalized DTW distance: {normalized_distance:.4f}")

# Visualize the optimal DTW warping path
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

ax.set_title("DTW accumulated cost matrix and optimal warping path")
ax.set_xlabel("Recording 2 - Frame index")
ax.set_ylabel("Recording 1 - Frame index")

fig.colorbar(image, ax=ax, label="Accumulated cost")
ax.legend(loc="upper left")

plt.tight_layout()
plt.savefig("results/dtw_warping_path.png", dpi=300)
plt.show()
