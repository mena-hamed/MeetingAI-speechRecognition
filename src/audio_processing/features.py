import librosa
import numpy as np


def extract_mfcc(audio, sample_rate=16000, n_mfcc=13):
    """Extract MFCC features from an audio signal."""
    return librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=n_mfcc
    )


def create_spectrogram(audio, sample_rate=16000):
    """Create a log-scaled mel spectrogram."""
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_mels=128
    )
    return librosa.power_to_db(mel, ref=np.max)
