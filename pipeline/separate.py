"""Source separation with Demucs htdemucs (4-stem)."""

import os
import shutil
import tempfile
from pathlib import Path

import librosa
import numpy as np

from pipeline.config import DEFAULT_SR, STEM_NAMES, STEM_BLEED_ABSOLUTE, STEM_SILENCE_RMS, STEM_SILENCE_RELATIVE
from pipeline.audio import load_stem_mono, stem_rms

_model_cache: dict = {}


def _ensure_ssl_certs():
    """Help HTTPS model downloads on macOS python.org builds."""
    try:
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
    except ImportError:
        pass


def _demucs_available():
    try:
        import demucs  # noqa: F401
        return True
    except ImportError:
        return False


def _pick_device():
    """cuda > mps > cpu (same priority as typical Demucs deployments)."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _get_model(model_name="htdemucs"):
    if model_name in _model_cache:
        return _model_cache[model_name]

    import torch
    from demucs.pretrained import get_model

    device = _pick_device()
    model = get_model(model_name)
    model.to(device)
    model.eval()
    _model_cache[model_name] = model
    return model


def _load_mix_for_demucs(file_path, samplerate, channels):
    """
    Load audio with librosa (not torchaudio) for Demucs input.
    Returns float tensor shaped (channels, time).
    """
    wav, _ = librosa.load(str(file_path), sr=samplerate, mono=False)

    if wav.ndim == 1:
        if channels == 2:
            wav = np.stack([wav, wav], axis=0)
        else:
            wav = wav[np.newaxis, :]
    else:
        if wav.shape[0] > wav.shape[1]:
            wav = wav.T
        if wav.shape[0] == 1 and channels == 2:
            wav = np.stack([wav[0], wav[0]], axis=0)
        elif wav.shape[0] > channels:
            wav = wav[:channels]

    return wav


def _write_stem(source, path, sr, *, stereo):
    import soundfile as sf

    data = source.detach().cpu().numpy()
    if not stereo:
        data = data.mean(axis=0, keepdims=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data.T, sr)


def separate_stems(file_path, out_dir=None, device=None, *, stereo=False, model_name="htdemucs"):
    """
    Separate audio into htdemucs stems using the Demucs Python API.

    stereo=True keeps L/R channels for listening previews.
    stereo=False downmixes each stem to mono for transcription engines.

    Returns dict mapping stem name -> Path to WAV file.
    """
    if not _demucs_available():
        raise RuntimeError(
            "demucs is not installed. Install with: pip install demucs"
        )

    import torch
    from demucs.apply import apply_model

    _ensure_ssl_certs()

    file_path = Path(file_path)
    if out_dir is None:
        out_dir = Path(tempfile.mkdtemp(prefix="demucs_"))
    else:
        out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = device or _pick_device()
    model = _get_model(model_name)
    model.to(device)

    wav = _load_mix_for_demucs(file_path, model.samplerate, model.audio_channels)
    ref = torch.from_numpy(wav).float()

    with torch.no_grad():
        sources = apply_model(
            model,
            ref.unsqueeze(0).to(device),
            device=device,
            shifts=1,
            split=True,
            overlap=0.25,
            progress=False,
        )[0]

    stems = {}
    for name, source in zip(model.sources, sources):
        if name not in STEM_NAMES:
            continue
        wav_path = out_dir / f"{name}.wav"
        _write_stem(source, wav_path, model.samplerate, stereo=stereo)
        stems[name] = wav_path

    if not stems:
        raise RuntimeError("Demucs produced no stems.")

    return stems


def load_stem_audio(stem_path, sr=DEFAULT_SR, *, trim_silence=False):
    """Load a stem WAV as mono. Never trim silence — stems must stay time-aligned."""
    return load_stem_mono(stem_path, sr=sr, trim_silence=trim_silence)


def stem_is_active(level, max_level, *, rms_threshold=STEM_SILENCE_RMS,
                   bleed_absolute=STEM_BLEED_ABSOLUTE,
                   relative_threshold=STEM_SILENCE_RELATIVE):
    """
    Decide whether a stem has enough real content to transcribe.

    Demucs often leaves quiet bleed on inactive stems (e.g. drums on a piano+vocal
    track). Relative level catches bleed; the absolute floor keeps quiet vocals.
    """
    if level < rms_threshold:
        return False
    if max_level > 0 and level / max_level >= relative_threshold:
        return True
    return level >= bleed_absolute


def filter_active_stems(
    stems_dict,
    enabled=None,
    rms_threshold=STEM_SILENCE_RMS,
    bleed_absolute=STEM_BLEED_ABSOLUTE,
    relative_threshold=STEM_SILENCE_RELATIVE,
):
    """
    Return {name: (audio, sr)} for stems to transcribe.

    Uses raw (unnormalized) RMS so Demucs bleed on near-silent stems is not
    amplified into false transcription targets.

    enabled: explicit list like ['drums','bass'] or None for auto (non-silent).
    stems_dict: name -> Path to wav OR name -> (audio, sr).
    """
    loaded = {}
    levels = {}

    for name in STEM_NAMES:
        if name not in stems_dict:
            continue
        if enabled is not None and name not in enabled:
            continue

        entry = stems_dict[name]
        if isinstance(entry, Path):
            audio, sr = load_stem_audio(entry)
        else:
            audio, sr = entry

        loaded[name] = (audio, sr)
        levels[name] = stem_rms(audio)

    if enabled is not None:
        return loaded

    max_level = max(levels.values()) if levels else 0.0
    active = {}
    for name, (audio, sr) in loaded.items():
        level = levels[name]
        if not stem_is_active(
            level,
            max_level,
            rms_threshold=rms_threshold,
            bleed_absolute=bleed_absolute,
            relative_threshold=relative_threshold,
        ):
            continue
        active[name] = (audio, sr)

    return active


def cleanup_stem_dir(out_dir):
    """Remove temporary separation directory."""
    if out_dir and Path(out_dir).exists():
        shutil.rmtree(out_dir, ignore_errors=True)
