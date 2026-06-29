"""Source separation with Demucs htdemucs (4-stem)."""

import os
import shutil
import tempfile
from pathlib import Path

import librosa
import numpy as np

from pipeline.config import DEFAULT_SR, STEM_NAMES
from pipeline.audio import load_and_preprocess, save_wav, stem_is_silent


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
    """CPU for v1 stability; MPS can be enabled later on Apple Silicon."""
    return "cpu"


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
        # librosa usually returns (time, channels); some decoders return (channels, time).
        if wav.shape[0] > wav.shape[1]:
            wav = wav.T
        if wav.shape[0] == 1 and channels == 2:
            wav = np.stack([wav[0], wav[0]], axis=0)
        elif wav.shape[0] > channels:
            wav = wav[:channels]

    return wav


def separate_stems(file_path, out_dir=None, device=None):
    """
    Separate audio into htdemucs stems using the Demucs Python API.

    Loads/saves with librosa + soundfile to avoid torchaudio's torchcodec
    dependency (torchaudio >= 2.9 routes load/save through torchcodec).

    Returns dict mapping stem name -> Path to WAV file.
    """
    if not _demucs_available():
        raise RuntimeError(
            "demucs is not installed. Install with: pip install demucs"
        )

    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    _ensure_ssl_certs()

    file_path = Path(file_path)
    if out_dir is None:
        out_dir = Path(tempfile.mkdtemp(prefix="demucs_"))
    else:
        out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = device or _pick_device()

    model = get_model("htdemucs")
    model.to(device)
    model.eval()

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
        # Mono stem for downstream pYIN / Basic Pitch
        mono = source.cpu().numpy().mean(axis=0)
        wav_path = out_dir / f"{name}.wav"
        save_wav(mono, model.samplerate, wav_path)
        stems[name] = wav_path

    if not stems:
        raise RuntimeError("Demucs produced no stems.")

    return stems


def load_stem_audio(stem_path, sr=DEFAULT_SR):
    """Load a stem WAV as normalized mono array."""
    return load_and_preprocess(stem_path, sr=sr)


def filter_active_stems(stems_dict, enabled=None, rms_threshold=0.02):
    """
    Return {name: (audio, sr)} for stems to transcribe.

    enabled: explicit list like ['drums','bass'] or None for auto (non-silent).
    stems_dict: name -> Path to wav OR name -> (audio, sr).
    """
    active = {}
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

        if enabled is None and stem_is_silent(audio, rms_threshold):
            continue

        active[name] = (audio, sr)

    return active


def cleanup_stem_dir(out_dir):
    """Remove temporary separation directory."""
    if out_dir and Path(out_dir).exists():
        shutil.rmtree(out_dir, ignore_errors=True)
