import io
import librosa
import numpy as np
import soundfile as sf

from config.settings import SAMPLE_RATE


def load_audio(uploaded_file, target_sr=SAMPLE_RATE):
    """
    Load WAV/MP3 audio, convert it to mono and resample to 16 kHz.
    Returns the audio array and its sample rate.
    """
    if uploaded_file is None:
        raise ValueError("No audio file was provided.")

    try:
        audio_bytes = uploaded_file.read()
        uploaded_file.seek(0)

        audio, sr = sf.read(io.BytesIO(audio_bytes))

        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)

        audio = audio.astype(np.float32)

        if sr != target_sr:
            audio = librosa.resample(
                audio,
                orig_sr=sr,
                target_sr=target_sr
            )

        if len(audio) == 0:
            raise ValueError("The audio file is empty.")

        peak = np.max(np.abs(audio))

        if peak > 0:
            audio = audio / peak * 0.95

        return audio.astype(np.float32), target_sr

    except Exception as exc:
        raise ValueError(f"Could not read audio file: {exc}") from exc
