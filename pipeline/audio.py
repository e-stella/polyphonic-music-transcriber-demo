"""Audio loading and validation."""

from pathlib import Path

import librosa
import numpy as np

from pipeline.config import DEFAULT_SR, get_max_duration_sec


def load_and_preprocess(file_path, sr=DEFAULT_SR, trim_silence=True):
    """Load audio, optionally trim silence, normalize. Returns (audio, sr)."""
    audio, sr = librosa.load(file_path, sr=sr, mono=True)
    if trim_silence:
        audio, _ = librosa.effects.trim(audio, top_db=30)
    audio = librosa.util.normalize(audio)
    return audio, sr


def get_duration_sec(file_path):
    """Return clip duration in seconds without full decode."""
    return float(librosa.get_duration(path=str(file_path)))


def validate_duration(file_path, max_sec=None):
    """Raise ValueError if the clip exceeds max_sec."""
    limit = get_max_duration_sec() if max_sec is None else max_sec
    duration = get_duration_sec(file_path)
    if duration > limit:
        if limit >= 60:
            limit_text = f"{limit}s ({limit // 60} min)"
        else:
            limit_text = f"{limit}s"
        raise ValueError(
            f"Audio is {duration:.0f}s long; maximum allowed is {limit_text}."
        )
    return duration


def stem_is_silent(audio, rms_threshold):
    """True when normalized stem energy is negligible."""
    return float(np.sqrt(np.mean(audio ** 2))) < rms_threshold


def save_wav(audio, sr, path):
    """Write mono float audio to WAV."""
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr)
