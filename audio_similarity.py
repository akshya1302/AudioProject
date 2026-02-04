import librosa
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
import os

# ---------------------------
# Create output folder if not exists
# ---------------------------
os.makedirs("output", exist_ok=True)

# ---------------------------
# Load audio files
# ---------------------------
audio1, sr = librosa.load("audio1.wav", sr=22050, mono=True)
audio2, _  = librosa.load("audio2.wav", sr=22050, mono=True)

# ---------------------------
# Short-Time Fourier Transform
# ---------------------------
stft1 = np.abs(librosa.stft(audio1, n_fft=2048, hop_length=512))
stft2 = np.abs(librosa.stft(audio2, n_fft=2048, hop_length=512))

# ---------------------------
# Average frequency spectrum
# ---------------------------
avg_spec1 = np.mean(stft1, axis=1)
avg_spec2 = np.mean(stft2, axis=1)

freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

# ---------------------------
# MFCC feature extraction
# ---------------------------
mfcc1 = librosa.feature.mfcc(y=audio1, sr=sr, n_mfcc=13)
mfcc2 = librosa.feature.mfcc(y=audio2, sr=sr, n_mfcc=13)

mfcc1_mean = np.mean(mfcc1, axis=1).reshape(1, -1)
mfcc2_mean = np.mean(mfcc2, axis=1).reshape(1, -1)

# ---------------------------
# Similarity score
# ---------------------------
similarity_score = cosine_similarity(mfcc1_mean, mfcc2_mean)[0][0]
print(f"Audio Similarity Score: {similarity_score:.4f}")

# ---------------------------
# Plot frequency-domain comparison
# ---------------------------
plt.figure(figsize=(10, 5))
plt.plot(freqs, avg_spec1, label="Audio 1", alpha=0.7)
plt.plot(freqs, avg_spec2, label="Audio 2", alpha=0.7)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title(f"Frequency-Domain Comparison\nSimilarity: {similarity_score:.4f}")
plt.legend()
plt.tight_layout()
plt.savefig("output/frequency_plot.png")
plt.show()
