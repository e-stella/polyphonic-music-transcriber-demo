"""Detect when meaningful content starts in a separated stem."""

from __future__ import annotations

import numpy as np
import librosa

from pipeline.audio import stem_rms


def clip_notes_to_content_onset(
    notes,
    onset_sec,
    *,
    margin_sec=0.02,
    min_note_sec=0.05,
):
    """
    Drop notes entirely before content onset; clip overlapping notes to onset.

    Times stay on the mix timeline — only note events are trimmed, not audio.
    """
    if not notes or onset_sec <= 0:
        return list(notes or [])

    cut = max(0.0, float(onset_sec) - margin_sec)
    kept = []
    for start, end, freq in notes:
        start, end = float(start), float(end)
        if end <= cut:
            continue
        new_start = max(start, onset_sec)
        if end - new_start < min_note_sec:
            continue
        kept.append((new_start, end, freq))
    return kept


def estimate_vocal_content_onset(
    audio,
    sr,
    *,
    fmin=80.0,
    fmax=1100.0,
    level_ratio=0.22,
    min_sustain_sec=0.14,
    min_voiced_ratio=0.55,
):
    """
    First sustained pitched vocal energy in a Demucs vocal stem.

    Combines RMS (ignores quiet bleed) with pYIN voicing (ignores unpitched hiss).
    Returns seconds from the start of the stem, or 0.0 when nothing is detected.
    """
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size == 0:
        return 0.0

    peak_rms = stem_rms(audio)
    if peak_rms < 1e-6:
        return 0.0

    rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=512)
    rms_threshold = peak_rms * level_ratio

    f0, voiced_flag, _ = librosa.pyin(
        audio, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=512,
    )
    pyin_times = librosa.times_like(f0, sr=sr, hop_length=512)
    if len(pyin_times) == 0:
        return _estimate_rms_onset(rms, rms_times, rms_threshold, min_sustain_sec)

    hop_sec = float(pyin_times[1] - pyin_times[0]) if len(pyin_times) > 1 else 512 / sr
    window_frames = max(2, int(round(min_sustain_sec / hop_sec)))

    for i in range(0, max(1, len(pyin_times) - window_frames + 1)):
        v_slice = voiced_flag[i : i + window_frames]
        f_slice = f0[i : i + window_frames]
        if v_slice is None or len(v_slice) == 0:
            continue

        pitched = v_slice & ~np.isnan(f_slice)
        if pitched.sum() / len(v_slice) < min_voiced_ratio:
            continue

        t0 = float(pyin_times[i])
        t1 = float(pyin_times[min(i + window_frames - 1, len(pyin_times) - 1)])
        rms_mask = (rms_times >= t0) & (rms_times <= t1 + hop_sec)
        if not rms_mask.any():
            continue
        if float(np.median(rms[rms_mask])) < rms_threshold:
            continue

        return t0

    return _estimate_rms_onset(rms, rms_times, rms_threshold, min_sustain_sec)


def _estimate_rms_onset(rms, times, threshold, min_sustain_sec):
    """Fallback: first sustained RMS rise above threshold."""
    if len(rms) == 0:
        return 0.0
    hop_sec = float(times[1] - times[0]) if len(times) > 1 else 0.01
    window_frames = max(2, int(round(min_sustain_sec / hop_sec)))
    run = 0
    for i, level in enumerate(rms):
        if level >= threshold:
            run += 1
            if run >= window_frames:
                start = i - window_frames + 1
                return float(times[start])
        else:
            run = 0
    return 0.0
