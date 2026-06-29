"""Polyphonic transcription via Spotify Basic Pitch."""

from pathlib import Path

import librosa

from pipeline.basic_pitch_params import BasicPitchParams, DEFAULT_PARAMS


def _basic_pitch_available():
    try:
        import basic_pitch  # noqa: F401
        return True
    except ImportError:
        return False


def transcribe_polyphonic(audio_path, params: BasicPitchParams | None = None, *, midi_tempo=120):
    """Run Basic Pitch on an audio file path. Returns (start, end, freq_hz) events."""
    if not _basic_pitch_available():
        raise RuntimeError(
            "basic-pitch is not installed. Install with: pip install basic-pitch"
        )

    from basic_pitch.inference import predict

    p = params or DEFAULT_PARAMS
    _, _, note_events = predict(
        str(audio_path),
        onset_threshold=p.onset_threshold,
        frame_threshold=p.frame_threshold,
        minimum_note_length=p.minimum_note_length_ms,
        minimum_frequency=p.minimum_frequency,
        maximum_frequency=p.maximum_frequency,
        melodia_trick=p.melodia_trick,
        midi_tempo=midi_tempo,
    )

    min_dur = p.minimum_note_filter_sec
    results = []
    for start, end, pitch_midi, _, _ in note_events:
        if min_dur > 0 and end - start < min_dur:
            continue
        freq = float(librosa.midi_to_hz(pitch_midi))
        results.append((float(start), float(end), freq))
    return results


def estimate_polyphony_ratio(audio_path, sample_duration=30.0, params: BasicPitchParams | None = None):
    """Rough overlap ratio from Basic Pitch output (0 = mono-like, 1 = dense poly)."""
    if not _basic_pitch_available():
        return 0.0

    audio, sr = librosa.load(str(audio_path), sr=22050, mono=True, duration=sample_duration)
    if len(audio) < sr * 0.1:
        return 0.0

    from pipeline.audio import save_wav
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        save_wav(audio, sr, tmp_path)
        notes = transcribe_polyphonic(tmp_path, params=params)
    except ValueError:
        return 0.0
    finally:
        tmp_path.unlink(missing_ok=True)

    if not notes:
        return 0.0

    events = [(float(s), float(e)) for s, e, _ in notes]
    events.sort()
    if len(events) < 2:
        return 0.0

    timeline_start = events[0][0]
    timeline_end = max(e for _, e in events)
    if timeline_end <= timeline_start:
        return 0.0

    step = 0.05
    overlapping = 0
    total = 0
    t = timeline_start
    while t < timeline_end:
        active = sum(1 for s, e in events if s <= t < e)
        if active > 1:
            overlapping += 1
        total += 1
        t += step

    return overlapping / max(total, 1)
