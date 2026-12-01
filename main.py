import librosa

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