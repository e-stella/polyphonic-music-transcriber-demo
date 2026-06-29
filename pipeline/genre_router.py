"""Demo genre routing — jazz and classical Basic Pitch presets."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Optional

from pipeline.basic_pitch_params import BasicPitchParams

GENRE_NAMES = ("jazz", "classical")

GENRE_BP_PARAMS: dict[str, BasicPitchParams] = {
    "jazz": BasicPitchParams(
        onset_threshold=0.5,
        frame_threshold=0.3,
        minimum_note_length_ms=127.7,
        minimum_note_filter_sec=0.0,
    ),
    "classical": BasicPitchParams(
        onset_threshold=0.35,
        frame_threshold=0.25,
        minimum_note_length_ms=58.0,
        minimum_frequency=27.5,
        maximum_frequency=4186.0,
        minimum_note_filter_sec=0.0,
    ),
}

GENRE_DESCRIPTIONS: dict[str, str] = {
    "jazz": "Band mix — Demucs separation + per-stem transcription",
    "classical": "Ensemble — Demucs separation + per-stem transcription",
}


@dataclass
class TranscriptionRoute:
    genre: str
    ensemble: str
    bp_params: BasicPitchParams
    description: str = ""


def resolve_transcription_route(*, genre: Optional[str] = None) -> TranscriptionRoute:
    g = (genre or "jazz").strip().lower()
    if g not in GENRE_NAMES:
        raise ValueError(f"Unknown genre {genre!r}. Choose from: {', '.join(GENRE_NAMES)}")
    return TranscriptionRoute(
        genre=g,
        ensemble="multiple",
        bp_params=deepcopy(GENRE_BP_PARAMS[g]),
        description=GENRE_DESCRIPTIONS[g],
    )


def route_summary(route: TranscriptionRoute) -> dict[str, Any]:
    return {
        "genre": route.genre,
        "ensemble": route.ensemble,
        "pathway": "stems",
        "description": route.description,
    }
