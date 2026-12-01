import librosa

# Analysis parameters
SAMPLE_RATE = 16000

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