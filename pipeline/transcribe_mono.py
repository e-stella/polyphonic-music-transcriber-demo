"""Monophonic transcription via librosa pYIN."""

import numpy as np
import librosa

from pipeline.config import FMIN_HZ, FMAX_HZ, DEFAULT_SR

# Note event: (start_sec, end_sec, frequency_hz)
NoteEvent = tuple[float, float, float]


def hz_to_pitch_name(freq):
    """Hz -> ASCII note name for music21 (e.g. 'C#4')."""
    midi_round = int(round(librosa.hz_to_midi(freq)))
    return librosa.midi_to_note(midi_round, octave=True, unicode=False)


def track_pitch(audio, sr, fmin=FMIN_HZ, fmax=FMAX_HZ):
    f0, voiced_flag, _ = librosa.pyin(audio, fmin=fmin, fmax=fmax, sr=sr)
    times = librosa.times_like(f0, sr=sr)
    return times, f0, voiced_flag


def detect_onsets(audio, sr):
    onset_frames = librosa.onset.onset_detect(y=audio, sr=sr, units="frames")
    return librosa.frames_to_time(onset_frames, sr=sr)


def segment_into_notes(times, f0, voiced_flag, onset_times, min_note_sec=0.08):
    """Combine pYIN + onsets into discrete note events."""
    if len(onset_times) == 0 and len(times) == 0:
        return []

    boundaries = [0.0] + list(onset_times) + [times[-1] + 0.01]
    boundaries = sorted(set(boundaries))

    note_events = []
    for i in range(len(boundaries) - 1):
        seg_start, seg_end = boundaries[i], boundaries[i + 1]
        if seg_end - seg_start < min_note_sec:
            continue

        mask = (times >= seg_start) & (times < seg_end) & voiced_flag
        seg_f0 = f0[mask]
        seg_f0 = seg_f0[~np.isnan(seg_f0)]
        if len(seg_f0) == 0:
            continue

        note_events.append((seg_start, seg_end, float(np.median(seg_f0))))

    return note_events


def transcribe_monophonic(audio, sr=DEFAULT_SR, *, fmin=FMIN_HZ, fmax=FMAX_HZ):
    """Run full monophonic path on audio array. Returns list of NoteEvent."""
    times, f0, voiced_flag = track_pitch(audio, sr, fmin=fmin, fmax=fmax)
    onset_times = detect_onsets(audio, sr)
    return segment_into_notes(times, f0, voiced_flag, onset_times)
