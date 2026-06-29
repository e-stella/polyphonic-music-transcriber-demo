"""Basic Pitch inference presets and parameter merging."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from typing import Any, Optional


@dataclass
class BasicPitchParams:
    """
    Maps to basic_pitch.inference.predict() (website slider names in comments).

    minimum_note_filter_sec is our post-filter on returned note events (0 = off).
    """

    onset_threshold: float = 0.5  # Note Segmentation
    frame_threshold: float = 0.3  # Model Confidence Threshold
    minimum_note_length_ms: float = 127.7  # Minimum Note Length
    minimum_frequency: Optional[float] = None  # Minimum Pitch (Hz)
    maximum_frequency: Optional[float] = None  # Maximum Pitch (Hz)
    melodia_trick: bool = True
    minimum_note_filter_sec: float = 0.03

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_overrides(self, **overrides: Any) -> BasicPitchParams:
        data = self.to_dict()
        for key, value in overrides.items():
            if value is not None and key in data:
                data[key] = value
        return BasicPitchParams(**data)


# Library defaults (basic_pitch.inference.predict)
DEFAULT_PARAMS = BasicPitchParams()

# Solo violin — tighter pitch range, lower thresholds, shorter min note (closer to web app)
VIOLIN_PARAMS = BasicPitchParams(
    onset_threshold=0.35,
    frame_threshold=0.25,
    minimum_note_length_ms=58.0,
    minimum_frequency=196.0,  # G3
    maximum_frequency=3520.0,  # A7
    melodia_trick=True,
    minimum_note_filter_sec=0.0,
)

PIANO_PARAMS = BasicPitchParams(
    onset_threshold=0.5,
    frame_threshold=0.3,
    minimum_note_length_ms=127.7,
    minimum_frequency=None,
    maximum_frequency=None,
    melodia_trick=True,
    minimum_note_filter_sec=0.03,
)

PRESET_NAMES = ("default", "violin", "piano")

PRESETS: dict[str, BasicPitchParams] = {
    "default": DEFAULT_PARAMS,
    "violin": VIOLIN_PARAMS,
    "piano": PIANO_PARAMS,
}


def resolve_basic_pitch_params(
    preset: Optional[str] = None,
    *,
    solo_mode: bool = False,
    piano_mode: bool = False,
    overrides: Optional[dict[str, Any]] = None,
) -> BasicPitchParams:
    """
    Pick a preset, then apply explicit CLI/API overrides (non-None values only).

    Auto-selects the violin preset for solo mode when preset is omitted.
    """
    if preset:
        if preset not in PRESETS:
            raise ValueError(
                f"Unknown preset {preset!r}. Choose from: {', '.join(PRESET_NAMES)}"
            )
        base = deepcopy(PRESETS[preset])
    elif solo_mode:
        base = deepcopy(VIOLIN_PARAMS)
    elif piano_mode:
        base = deepcopy(PIANO_PARAMS)
    else:
        base = deepcopy(DEFAULT_PARAMS)

    if overrides:
        return base.with_overrides(**overrides)
    return base


def overrides_from_namespace(args, prefix: str = "") -> dict[str, Any]:
    """Build override dict from argparse namespace (only set optional fields)."""
    mapping = {
        "onset_threshold": getattr(args, f"{prefix}onset_threshold", None),
        "frame_threshold": getattr(args, f"{prefix}frame_threshold", None),
        "minimum_note_length_ms": getattr(args, f"{prefix}min_note_length", None),
        "minimum_frequency": getattr(args, f"{prefix}min_pitch", None),
        "maximum_frequency": getattr(args, f"{prefix}max_pitch", None),
        "melodia_trick": None if not getattr(args, f"{prefix}no_melodia", False) else False,
        "minimum_note_filter_sec": getattr(args, f"{prefix}min_note_filter_sec", None),
    }
    return {k: v for k, v in mapping.items() if v is not None}


def params_field_names() -> tuple[str, ...]:
    return tuple(f.name for f in fields(BasicPitchParams))
