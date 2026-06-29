"""Genre + ensemble routing for transcription pathways."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, Optional

from pipeline.basic_pitch_params import (
    BasicPitchParams,
    DEFAULT_PARAMS,
    PRESETS,
    VIOLIN_PARAMS,
    resolve_basic_pitch_params,
)
from pipeline.piano_midi import GM_ELECTRIC_PIANO, GM_PIANO, GM_VIOLIN

Pathway = Literal["full_mix", "solo", "piano", "stems"]
Ensemble = Literal["solo", "multiple"]

GENRE_NAMES = (
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
)

# Basic Pitch tuning per genre (merged with preset / user overrides)
GENRE_BP_PARAMS: dict[str, BasicPitchParams] = {
    "blues": BasicPitchParams(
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
    "country": BasicPitchParams(
        onset_threshold=0.38,
        frame_threshold=0.28,
        minimum_note_length_ms=65.0,
        minimum_frequency=82.0,
        maximum_frequency=2093.0,
        minimum_note_filter_sec=0.0,
    ),
    "disco": BasicPitchParams(
        onset_threshold=0.42,
        frame_threshold=0.32,
        minimum_note_length_ms=80.0,
        minimum_note_filter_sec=0.03,
    ),
    "hiphop": BasicPitchParams(
        onset_threshold=0.45,
        frame_threshold=0.32,
        minimum_note_length_ms=90.0,
        minimum_frequency=40.0,
        maximum_frequency=2000.0,
        minimum_note_filter_sec=0.03,
    ),
    "jazz": BasicPitchParams(
        onset_threshold=0.5,
        frame_threshold=0.3,
        minimum_note_length_ms=127.7,
        minimum_note_filter_sec=0.0,
    ),
    "metal": BasicPitchParams(
        onset_threshold=0.48,
        frame_threshold=0.35,
        minimum_note_length_ms=85.0,
        minimum_note_filter_sec=0.03,
    ),
    "pop": deepcopy(DEFAULT_PARAMS),
    "reggae": BasicPitchParams(
        onset_threshold=0.40,
        frame_threshold=0.30,
        minimum_note_length_ms=75.0,
        minimum_note_filter_sec=0.0,
    ),
    "rock": BasicPitchParams(
        onset_threshold=0.45,
        frame_threshold=0.32,
        minimum_note_length_ms=85.0,
        minimum_note_filter_sec=0.03,
    ),
}

# Multiple-instrument recordings: full-mix BP vs Demucs stems
MULTIPLE_PATHWAY: dict[str, Pathway] = {
    "blues": "full_mix",
    "classical": "full_mix",
    "country": "full_mix",
    "disco": "stems",
    "hiphop": "stems",
    "jazz": "full_mix",
    "metal": "full_mix",
    "pop": "stems",
    "reggae": "full_mix",
    "rock": "stems",
}

# Solo recordings
SOLO_PATHWAY: dict[str, Pathway] = {
    "blues": "full_mix",
    "classical": "solo",
    "country": "solo",
    "disco": "full_mix",
    "hiphop": "full_mix",
    "jazz": "full_mix",
    "metal": "full_mix",
    "pop": "solo",
    "reggae": "full_mix",
    "rock": "solo",
}

SOLO_PART: dict[str, tuple[str, int]] = {
    "classical": ("Violin", GM_VIOLIN),
    "country": ("Guitar", GM_PIANO),
    "pop": ("Melody", GM_ELECTRIC_PIANO),
    "rock": ("Melody", GM_ELECTRIC_PIANO),
}

GENRE_DESCRIPTIONS: dict[str, str] = {
    "blues": "Combo / guitar-led — full-mix polyphonic note capture",
    "classical": "Orchestral or solo — full mix for ensembles, single staff for solo",
    "country": "Vocal + guitar/fiddle — solo line or full mix",
    "disco": "Four-on-the-floor — stem separation for drums/bass",
    "hiphop": "Beat + vocal — Demucs stems (drums, bass, vocals)",
    "jazz": "Combo — full-mix Basic Pitch (like basicpitch.spotify.com)",
    "metal": "Dense guitars — full-mix (Demucs poorly separates metal)",
    "pop": "Standard mix — Demucs stems for drums/bass/vocals",
    "reggae": "Offbeat groove — full-mix harmony capture",
    "rock": "Band mix — Demucs stems",
}


@dataclass
class TranscriptionRoute:
    pathway: Pathway
    genre: str
    ensemble: Ensemble
    bp_params: BasicPitchParams
    part_name: str = "Transcription"
    midi_program: int = GM_ELECTRIC_PIANO
    piano_two_staff: bool = True
    separate: bool = True
    force_poly_stems: Optional[list[str]] = None
    description: str = ""


def _normalize_genre(genre: Optional[str]) -> str:
    if not genre:
        return "pop"
    g = genre.strip().lower()
    if g not in GENRE_NAMES:
        raise ValueError(f"Unknown genre {genre!r}. Choose from: {', '.join(GENRE_NAMES)}")
    return g


def _normalize_ensemble(ensemble: Optional[str], *, separate: bool) -> Ensemble:
    if ensemble:
        e = ensemble.strip().lower()
        if e not in ("solo", "multiple"):
            raise ValueError("ensemble must be 'solo' or 'multiple'")
        return e  # type: ignore[return-value]
    return "solo" if not separate else "multiple"


def _merge_bp_params(
    genre: str,
    preset: Optional[str],
    solo_mode: bool,
    overrides: Optional[dict[str, Any]],
) -> BasicPitchParams:
    base = deepcopy(GENRE_BP_PARAMS.get(genre, DEFAULT_PARAMS))
    if preset:
        preset_params = resolve_basic_pitch_params(preset, overrides=None)
        base = base.with_overrides(**preset_params.to_dict())
    elif solo_mode and genre == "classical":
        base = base.with_overrides(**VIOLIN_PARAMS.to_dict())
    if overrides:
        base = base.with_overrides(**overrides)
    return base


def resolve_transcription_route(
    *,
    genre: Optional[str] = None,
    ensemble: Optional[str] = None,
    piano_mode: bool = False,
    separate: bool = True,
    preset: Optional[str] = None,
    basic_pitch_overrides: Optional[dict[str, Any]] = None,
) -> TranscriptionRoute:
    """
    Pick transcription pathway from genre + ensemble.

    Legacy: separate=False implies solo; piano_mode forces piano pathway.
    """
    g = _normalize_genre(genre)
    ens = _normalize_ensemble(ensemble, separate=separate)

    if piano_mode:
        pathway: Pathway = "piano"
    elif ens == "solo":
        pathway = SOLO_PATHWAY[g]
    else:
        pathway = MULTIPLE_PATHWAY[g]

    solo_path = pathway == "solo"
    bp = _merge_bp_params(g, preset, solo_path, basic_pitch_overrides)

    part_name = "Full Mix"
    midi_program = GM_ELECTRIC_PIANO
    piano_two_staff = True
    do_separate = pathway == "stems"
    force_poly = None

    if pathway == "piano":
        part_name = "Piano"
        midi_program = GM_PIANO
    elif pathway == "solo":
        part_name, midi_program = SOLO_PART.get(g, ("Melody", GM_ELECTRIC_PIANO))
    elif pathway == "stems":
        force_poly = ["drums"]
        if g in ("pop", "rock", "disco", "hiphop"):
            force_poly = ["drums", "other"]

    desc = GENRE_DESCRIPTIONS.get(g, "")
    if pathway == "full_mix":
        desc = f"{desc} → Basic Pitch on full recording (website-style)."
    elif pathway == "stems":
        desc = f"{desc} → Demucs separation + per-stem transcription."
    elif pathway == "solo":
        desc = f"{desc} → single-staff {part_name}."
    elif pathway == "piano":
        desc = f"{desc} → piano two-staff layout."

    return TranscriptionRoute(
        pathway=pathway,
        genre=g,
        ensemble=ens,
        bp_params=bp,
        part_name=part_name,
        midi_program=midi_program,
        piano_two_staff=piano_two_staff,
        separate=do_separate,
        force_poly_stems=force_poly,
        description=desc,
    )


def route_summary(route: TranscriptionRoute) -> dict[str, Any]:
    return {
        "genre": route.genre,
        "ensemble": route.ensemble,
        "pathway": route.pathway,
        "description": route.description,
        "part_name": route.part_name,
    }
