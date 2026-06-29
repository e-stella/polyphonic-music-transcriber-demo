"""Stem routing: which stems to transcribe and mono vs poly engine."""

from pathlib import Path

from pipeline.config import POLY_OVERLAP_THRESHOLD, STEM_NAMES
from pipeline.transcribe_poly import estimate_polyphony_ratio, _basic_pitch_available


# Stems that are always treated as polyphonic when Basic Pitch is available
ALWAYS_POLY_STEMS = frozenset({"drums"})

# Default engine when Basic Pitch is not installed
DEFAULT_MONO_STEMS = frozenset({"bass", "vocals", "other"})


def resolve_enabled_stems(user_stems):
    """
    user_stems: None (auto all) or list of stem names.
    Returns validated list or None for auto.
    """
    if user_stems is None or len(user_stems) == 0:
        return None

    invalid = set(user_stems) - set(STEM_NAMES)
    if invalid:
        raise ValueError(f"Unknown stems: {sorted(invalid)}. Valid: {list(STEM_NAMES)}")

    return list(user_stems)


def resolve_engine(stem_name, user_poly_stems, user_mono_stems, stem_wav_path=None):
    """
    Pick 'mono' (pYIN) or 'poly' (Basic Pitch) for a stem.

    user_poly_stems / user_mono_stems: explicit user overrides (sets or None).
    """
    if user_poly_stems and stem_name in user_poly_stems:
        return "poly"
    if user_mono_stems and stem_name in user_mono_stems:
        return "mono"

    if stem_name in ALWAYS_POLY_STEMS and _basic_pitch_available():
        return "poly"

    if stem_name in ("bass", "vocals"):
        return "mono"

    # 'other' — auto-detect polyphony when Basic Pitch is available
    if _basic_pitch_available() and stem_wav_path is not None:
        ratio = estimate_polyphony_ratio(stem_wav_path)
        if ratio >= POLY_OVERLAP_THRESHOLD:
            return "poly"

    return "mono"
