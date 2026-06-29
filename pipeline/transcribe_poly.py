"""Polyphonic transcription via Spotify Basic Pitch."""

from pathlib import Path
import tempfile

import librosa

from pipeline.basic_pitch_params import BasicPitchParams, DEFAULT_PARAMS


def _basic_pitch_available():
    try:
        import basic_pitch  # noqa: F401
        return True
    except ImportError:
        return False


def predict_polyphonic(audio_path, params: BasicPitchParams | None = None, *, midi_tempo=120):
    """
    Run Basic Pitch once. Returns (hz_note_events, pretty_midi_object).
    hz_note_events: list of (start_sec, end_sec, frequency_hz)
    """
    if not _basic_pitch_available():
        raise RuntimeError(
            "basic-pitch is not installed. Install with: pip install basic-pitch"
        )

    from basic_pitch.inference import predict

    p = params or DEFAULT_PARAMS
    _, midi_data, note_events = predict(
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

    return results, midi_data


def transcribe_polyphonic(audio_path, params: BasicPitchParams | None = None, *, midi_tempo=120):
    """Run Basic Pitch on an audio file path."""
    notes, _ = predict_polyphonic(audio_path, params=params, midi_tempo=midi_tempo)
    return notes


def export_basic_pitch_midi(audio_path, out_path, params: BasicPitchParams | None = None, *, midi_tempo=120):
    """Write Basic Pitch's native single-track PrettyMIDI output."""
    _, midi_data = predict_polyphonic(audio_path, params=params, midi_tempo=midi_tempo)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    midi_data.write(str(out_path))
    return str(out_path)


def transcribe_polyphonic_from_array(audio, sr, params: BasicPitchParams | None = None, *, midi_tempo=120):
    """Write temp WAV and run Basic Pitch."""
    from pipeline.audio import save_wav

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        save_wav(audio, sr, tmp_path)
        return transcribe_polyphonic(tmp_path, params=params, midi_tempo=midi_tempo)
    finally:
        tmp_path.unlink(missing_ok=True)


def estimate_polyphony_ratio(audio_path, sample_duration=30.0, params: BasicPitchParams | None = None):
    """
    Rough overlap ratio from Basic Pitch output (0 = mono-like, 1 = dense poly).
    Uses at most sample_duration seconds for speed.
    """
    if not _basic_pitch_available():
        return 0.0

    audio, sr = librosa.load(str(audio_path), sr=22050, mono=True, duration=sample_duration)
    if len(audio) < sr * 0.1:
        return 0.0

    from pipeline.audio import save_wav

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
