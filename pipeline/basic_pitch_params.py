"""Basic Pitch inference presets for the demo."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class BasicPitchParams:
    onset_threshold: float = 0.5
    frame_threshold: float = 0.3
    minimum_note_length_ms: float = 127.7
    minimum_frequency: float | None = None
    maximum_frequency: float | None = None
    melodia_trick: bool = True
    minimum_note_filter_sec: float = 0.03

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_PARAMS = BasicPitchParams()

VOCALS_PARAMS = BasicPitchParams(
    onset_threshold=0.50,
    frame_threshold=0.30,
    minimum_note_length_ms=110.0,
    minimum_frequency=80.0,
    maximum_frequency=1100.0,
    melodia_trick=True,
    minimum_note_filter_sec=0.08,
)


def resolve_stem_basic_pitch_params(stem_name: str, route_params: BasicPitchParams) -> BasicPitchParams:
    if stem_name == "vocals":
        return VOCALS_PARAMS
    return route_params
