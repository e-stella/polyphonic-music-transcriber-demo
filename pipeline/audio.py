"""Audio loading and validation."""

from pathlib import Path

import librosa
import numpy as np

from pipeline.config import DEFAULT_SR, get_max_duration_sec


def load_stem_mono(file_path, sr=DEFAULT_SR, *, trim_silence=False):
    """Load a stem as mono without normalizing (preserves true energy for gating)."""
    audio, sr = librosa.load(file_path, sr=sr, mono=True)
    if trim_silence:
        audio, _ = librosa.effects.trim(audio, top_db=30)
    return audio, sr


def load_and_preprocess(file_path, sr=DEFAULT_SR, trim_silence=True):
    """Load audio, optionally trim silence, normalize. Returns (audio, sr)."""
    audio, sr = load_stem_mono(file_path, sr=sr, trim_silence=trim_silence)
    audio = librosa.util.normalize(audio)
    return audio, sr


def stem_rms(audio):
    """Root-mean-square level of a mono stem (unnormalized)."""
    return float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2)))


def prepare_stem_for_transcription(audio, *, rms=None, target_rms=0.08, max_gain=12.0):
    """
    Gentle gain for quiet but active stems.

    Unlike full normalize(), this does not amplify Demucs bleed on near-silent stems.
    """
    level = stem_rms(audio) if rms is None else float(rms)
    if level < 1e-9 or level >= target_rms:
        return audio
    gain = min(target_rms / level, max_gain)
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


def stem_is_silent(audio, rms_threshold):
    """True when raw stem energy is negligible."""
    return stem_rms(audio) < rms_threshold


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


def save_wav(audio, sr, path):
    """Write mono float audio to WAV."""
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr)
