"""Stem routing: mono (pYIN) vs poly (Basic Pitch) per stem."""

from pipeline.config import POLY_OVERLAP_THRESHOLD
from pipeline.transcribe_poly import estimate_polyphony_ratio, _basic_pitch_available


ALWAYS_POLY_STEMS = frozenset({"drums"})
VOCAL_POLY_STEMS = frozenset({"vocals"})


def resolve_engine(stem_name, stem_wav_path=None):
    """Pick 'mono' (pYIN) or 'poly' (Basic Pitch) for a separated stem."""
    if stem_name in ALWAYS_POLY_STEMS and _basic_pitch_available():
        return "poly"

    if stem_name in VOCAL_POLY_STEMS and _basic_pitch_available():
        return "poly"

    if stem_name == "bass":
        return "mono"

    if _basic_pitch_available() and stem_wav_path is not None:
        ratio = estimate_polyphony_ratio(stem_wav_path)
        if ratio >= POLY_OVERLAP_THRESHOLD:
            return "poly"

    return "mono"
