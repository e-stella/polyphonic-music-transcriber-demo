"""Shared constants for the transcription pipeline."""

import os

FMIN_HZ = 65.0   # ~C2
FMAX_HZ = 2093.0  # ~C7
DEFAULT_SR = 22050
QUANTIZE_DIVISION = 4  # sixteenth-note grid when beat = quarter note
BEAT_CONFIDENCE_THRESHOLD = 0.35
METER_CONFIDENCE_THRESHOLD = 0.42
METER_SCORE_MARGIN = 0.12  # best must beat runner-up by this fraction
# Compound (/8) meters need a clearer lead over the best simple meter (2/4, 3/4, 4/4).
METER_COMPOUND_MIN_GAP = 0.05
METER_COMPOUND_PRIOR_MARGIN = 0.15
METER_MIN_PULSES = 24  # ~4+ bars of evidence at the scoring grid
# When both audio and note scores exist, audio leads (notes break ties / rescue ambiguity).
METER_AUDIO_WEIGHT = 0.75
METER_NOTE_WEIGHT = 0.25
MAX_DURATION_SEC = 600  # 10 minutes


def get_max_duration_sec() -> int:
    """
    Effective upload limit for CLI and API.

    Set DEMO_MAX_DURATION_SEC (e.g. 30) on Render free tier to keep demos fast
    and within memory limits. Never exceeds MAX_DURATION_SEC.
    """
    raw = os.environ.get("DEMO_MAX_DURATION_SEC", "").strip()
    if raw:
        try:
            cap = int(float(raw))
            return max(1, min(cap, MAX_DURATION_SEC))
        except ValueError:
            pass
    return MAX_DURATION_SEC


def is_demo_mode() -> bool:
    return bool(os.environ.get("DEMO_MAX_DURATION_SEC", "").strip())


# Demucs htdemucs stem names
STEM_NAMES = ("drums", "bass", "other", "vocals")

# RMS below this on raw mono stem => true silence
STEM_SILENCE_RMS = 0.001

# Stems below this RMS are treated as Demucs bleed unless relatively loud enough
STEM_BLEED_ABSOLUTE = 0.015

# Stem must reach this fraction of the loudest stem to count as active
STEM_SILENCE_RELATIVE = 0.30

# Fraction of analysis frames with overlapping Basic Pitch notes => polyphonic
POLY_OVERLAP_THRESHOLD = 0.05
