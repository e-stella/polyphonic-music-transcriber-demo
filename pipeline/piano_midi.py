"""Multi-part stem MIDI export (pretty_midi, wall-clock timing)."""

from pathlib import Path

import librosa
import pretty_midi


GM_ELECTRIC_PIANO = 4

STEM_MIDI_PROGRAMS = {
    "drums": 0,
    "bass": 32,
    "other": GM_ELECTRIC_PIANO,
    "vocals": GM_ELECTRIC_PIANO,
}


def _hz_to_midi(freq):
    return int(round(librosa.hz_to_midi(freq)))


def export_multipart_stem_midi(
    stem_note_events,
    out_path,
    *,
    bpm=120,
    time_signature=None,
    velocity=80,
    min_note_sec=0.03,
):
    """Write a multi-track MIDI file using wall-clock seconds for every stem."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    instruments = []

    for stem_name in ("drums", "bass", "other", "vocals"):
        events = stem_note_events.get(stem_name)
        if not events:
            continue
        display = {
            "drums": "Drums",
            "bass": "Bass",
            "other": "Other",
            "vocals": "Vocals",
        }.get(stem_name, stem_name.title())
        program = STEM_MIDI_PROGRAMS.get(stem_name, GM_ELECTRIC_PIANO)
        inst = pretty_midi.Instrument(program=program, name=display, is_drum=False)
        for start, end, freq in events:
            if end - start < min_note_sec:
                continue
            pitch = max(0, min(127, _hz_to_midi(freq)))
            inst.notes.append(
                pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=float(start),
                    end=float(end),
                )
            )
        if inst.notes:
            instruments.append(inst)

    if not instruments:
        raise ValueError("No notes to write to multi-part MIDI.")

    pm.instruments = instruments
    pm.write(str(out_path))
    apply_midi_metadata(out_path, bpm, time_signature=time_signature)
    return str(out_path)


def _parse_time_signature(time_signature):
    text = time_signature.strip()
    if "/" not in text:
        raise ValueError(f"Invalid time signature {time_signature!r}; use forms like 4/4 or 6/8.")
    num_s, den_s = text.split("/", 1)
    numerator = int(num_s.strip())
    denominator = int(den_s.strip())
    if numerator < 1 or denominator < 1:
        raise ValueError(f"Invalid time signature {time_signature!r}.")
    if denominator & (denominator - 1):
        raise ValueError(
            f"Unsupported time signature denominator {denominator}; use powers of 2 (2, 4, 8, ...)."
        )
    return numerator, denominator


def apply_midi_metadata(midi_path, bpm, *, time_signature=None):
    """Rewrite tempo/time-signature meta events without touching note data."""
    import mido

    midi_path = Path(midi_path)
    mid = mido.MidiFile(str(midi_path))
    if not mid.tracks:
        return str(midi_path)

    tempo_us = int(round(mido.bpm2tempo(float(bpm))))

    for track in mid.tracks:
        track[:] = [
            msg
            for msg in track
            if not (msg.is_meta and msg.type in ("set_tempo", "time_signature"))
        ]

    track0 = mid.tracks[0]
    first_delta = track0[0].time if track0 else 0
    meta = [mido.MetaMessage("set_tempo", tempo=tempo_us, time=0)]
    if time_signature:
        numerator, denominator = _parse_time_signature(time_signature)
        meta.append(
            mido.MetaMessage(
                "time_signature",
                numerator=numerator,
                denominator=denominator,
                clocks_per_click=24,
                notated_32nd_notes_per_beat=8,
                time=0,
            )
        )
    if track0:
        track0[0].time = first_delta
    mid.tracks[0] = meta + track0

    mid.save(str(midi_path))
    return str(midi_path)
