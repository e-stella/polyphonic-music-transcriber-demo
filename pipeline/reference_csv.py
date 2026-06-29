"""Use labeled CSV (MusicNet-style) for tempo map and quantization."""

import csv
from pathlib import Path

import numpy as np

from pipeline.config import QUANTIZE_DIVISION


def load_csv_onset_beats(csv_path, sr=44100):
    """
    Load unique (time_sec, start_beat) pairs from a labeled CSV.
    When multiple notes share an onset, median start_beat is used.
    """
    onset_beats: dict[float, list[float]] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            t = int(row["start_time"]) / sr
            b = float(row["start_beat"])
            onset_beats.setdefault(t, []).append(b)

    times = sorted(onset_beats.keys())
    beats = [float(np.median(onset_beats[t])) for t in times]
    return np.array(times), np.array(beats)


def infer_tempo_from_csv(csv_path, sr=44100, bpm_override=None):
    """
    Fit start_beat ≈ (bpm/60)*time + beat_offset via linear regression.

    Returns (bpm, beat_offset, beat_times_for_grid).
    beat_offset is the musical beat position at t=0.

    bpm_override forces the slope (for non-piano pipelines). For piano mode,
    audio timing should use the inferred slope without override — see runner.
    """
    times, beats = load_csv_onset_beats(csv_path, sr=sr)
    if len(times) < 2:
        raise ValueError("Reference CSV needs at least 2 unique note onsets.")

    if bpm_override is not None:
        bpm = float(bpm_override)
        slope = bpm / 60.0
        residuals = beats - slope * times
        beat_offset = float(np.median(residuals))
    else:
        slope, beat_offset = np.polyfit(times, beats, 1)
        bpm = float(slope * 60.0)

    duration = float(times[-1]) + 1.0
    beat_interval = 60.0 / bpm
    n_beats = int(duration / beat_interval) + 2
    beat_times = beat_interval * np.arange(n_beats)

    return bpm, beat_offset, beat_times


def quantize_to_tempo_map(
    note_events,
    bpm,
    beat_offset=0.0,
    division=QUANTIZE_DIVISION,
):
    """
    Quantize note events using a linear tempo map from reference labels.

    Maps audio seconds -> musical beats: beat = (bpm/60)*t + beat_offset
    then snaps to a fixed subdivision grid.
    """
    beats_per_sec = bpm / 60.0
    grid_unit = 1.0 / division

    quantized = []
    for start, end, pitch in note_events:
        beat_start = beats_per_sec * start + beat_offset
        beat_end = beats_per_sec * end + beat_offset
        grid_start = round(beat_start / grid_unit)
        grid_end = round(beat_end / grid_unit)
        duration_units = max(1, grid_end - grid_start)
        quantized.append((grid_start, duration_units, pitch))

    return quantized
