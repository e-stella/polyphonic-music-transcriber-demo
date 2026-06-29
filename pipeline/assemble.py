"""Assemble multi-part music21 scores and export MIDI / MusicXML."""

import librosa
from collections import defaultdict

from music21 import (
    stream,
    note,
    chord,
    meter,
    tempo,
    metadata,
    duration as m21duration,
    instrument,
)

from pipeline.config import QUANTIZE_DIVISION
from pipeline.transcribe_mono import hz_to_pitch_name
from pipeline.piano_midi import _append_parts_to_score, apply_midi_metadata


STEM_DISPLAY_NAMES = {
    "drums": "Drums",
    "bass": "Bass",
    "other": "Other",
    "vocals": "Vocals",
}

PIANO_RH_NAME = "Right Hand"
PIANO_LH_NAME = "Left Hand"


def _pitch_to_hz_or_name(pitch):
    if isinstance(pitch, (int, float)) and pitch > 0:
        return hz_to_pitch_name(pitch)
    return pitch


def _pitch_to_midi(pitch):
    if isinstance(pitch, (int, float)) and pitch > 0:
        return int(round(librosa.hz_to_midi(pitch)))
    n = note.Note(pitch)
    return n.pitch.midi


def _group_simultaneous(quantized_notes):
    """
    Merge events sharing the same grid_start into one chord event.
    Returns list of (grid_start, duration_units, pitches) where pitches is a list.
    """
    groups = defaultdict(list)
    for grid_start, duration_units, pitch in quantized_notes:
        groups[grid_start].append((duration_units, pitch))

    merged = []
    for grid_start in sorted(groups.keys()):
        items = groups[grid_start]
        max_dur = max(d for d, _ in items)
        pitches = [_pitch_to_hz_or_name(p) for _, p in items]
        merged.append((grid_start, max_dur, pitches))

    return merged


def _append_pitches_to_part(part, cursor, grid_start, duration_units, pitches, division):
    """Append rest gaps and a note or chord at grid_start."""
    quarter_length_per_unit = 1.0 / division

    if grid_start > cursor:
        rest_len = (grid_start - cursor) * quarter_length_per_unit
        r = note.Rest()
        r.duration = m21duration.Duration(rest_len)
        part.append(r)

    dur_ql = duration_units * quarter_length_per_unit
    if len(pitches) == 1:
        n = note.Note(pitches[0])
        n.duration = m21duration.Duration(dur_ql)
        part.append(n)
    else:
        c = chord.Chord(pitches)
        c.duration = m21duration.Duration(dur_ql)
        part.append(c)

    return grid_start + duration_units


def _part_from_grouped_events(grouped_events, division=QUANTIZE_DIVISION):
    """Build a Part from chord-aware grouped events."""
    part = stream.Part()
    cursor = 0
    for grid_start, duration_units, pitches in grouped_events:
        cursor = _append_pitches_to_part(
            part, cursor, grid_start, duration_units, pitches, division
        )
    return part


def _split_events_by_hand(grouped_events, split_midi=60):
    """
    Split grouped events into right-hand and left-hand event lists.
    Pitches at or above split_midi go to RH; below go to LH.
    """
    rh_events = []
    lh_events = []

    for grid_start, duration_units, pitches in grouped_events:
        rh = [p for p in pitches if _pitch_to_midi(p) >= split_midi]
        lh = [p for p in pitches if _pitch_to_midi(p) < split_midi]
        if rh:
            rh_events.append((grid_start, duration_units, rh))
        if lh:
            lh_events.append((grid_start, duration_units, lh))

    return rh_events, lh_events


def _add_part_metadata(part, bpm, time_signature, key_signature, is_first_part):
    part.insert(0, instrument.Piano())
    if key_signature is not None:
        part.insert(0, key_signature)
    if time_signature:
        part.insert(0, meter.TimeSignature(time_signature))
    if is_first_part:
        part.insert(0, tempo.MetronomeMark(number=round(bpm)))


def _group_note_events_by_onset(note_events, onset_tol=0.03):
    """Group (start, end, pitch) into chords by similar onset times."""
    sorted_notes = sorted(note_events, key=lambda x: x[0])
    groups = []
    for start, end, pitch in sorted_notes:
        if groups and abs(start - groups[-1][0]) <= onset_tol:
            groups[-1][1].append((end, pitch))
        else:
            groups.append((start, [(end, pitch)]))
    merged = []
    for onset, items in groups:
        max_end = max(e for e, _ in items)
        pitches = [p for _, p in items]
        merged.append((onset, max_end, pitches))
    return merged


def _snap_quarter_length(ql):
    """Snap to nearest expressible note duration for MusicXML export."""
    expressible = [
        0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0,
    ]
    target = max(expressible[0], ql)
    return min(expressible, key=lambda d: abs(d - target))


def assemble_piano_from_absolute(
    note_events,
    bpm,
    time_signature=None,
    key_signature=None,
    title="Transcribed Score",
    composer="Score Transcriber",
    piano_two_staff=True,
    split_midi=60,
    onset_tol=0.03,
):
    """
    Build a piano score using absolute note times (seconds) -> quarterLength via BPM.
    Preserves Basic Pitch timing; avoids integer grid quantization loss.
    """
    s = stream.Score()
    s.metadata = metadata.Metadata()
    s.metadata.title = title
    s.metadata.composer = composer

    grouped = _group_note_events_by_onset(note_events, onset_tol=onset_tol)
    beats_per_sec = bpm / 60.0

    rh_events = []
    lh_events = []
    for start, end, pitches in grouped:
        ql_start = start * beats_per_sec
        ql_dur = _snap_quarter_length(max(1.0 / QUANTIZE_DIVISION, (end - start) * beats_per_sec))
        hz_pitches = pitches
        if piano_two_staff:
            rh = [p for p in hz_pitches if _pitch_to_midi(p) >= split_midi]
            lh = [p for p in hz_pitches if _pitch_to_midi(p) < split_midi]
            if rh:
                rh_events.append((ql_start, ql_dur, rh))
            if lh:
                lh_events.append((ql_start, ql_dur, lh))
        else:
            rh_events.append((ql_start, ql_dur, hz_pitches))

    part_specs = (
        [(PIANO_RH_NAME, rh_events), (PIANO_LH_NAME, lh_events)]
        if piano_two_staff
        else [("Piano", rh_events)]
    )

    built_parts = []
    for part_name, events in part_specs:
        if not events:
            continue
        part = stream.Part()
        _add_part_metadata(part, bpm, time_signature, key_signature, len(built_parts) == 0)
        cursor = 0.0
        for ql_start, ql_dur, pitches in sorted(events, key=lambda x: x[0]):
            if ql_start > cursor + 1e-6:
                gap = _snap_quarter_length(ql_start - cursor)
                r = note.Rest()
                r.duration = m21duration.Duration(gap)
                part.append(r)
                cursor += gap
            pitch_names = [_pitch_to_hz_or_name(p) for p in pitches]
            if len(pitch_names) == 1:
                n = note.Note(pitch_names[0])
                n.duration = m21duration.Duration(ql_dur)
                part.append(n)
            else:
                c = chord.Chord(pitch_names)
                c.duration = m21duration.Duration(ql_dur)
                part.append(c)
            cursor = ql_start + ql_dur
        part.makeMeasures(inPlace=True)
        part.partName = part_name
        built_parts.append(part)

    _append_parts_to_score(s, built_parts, two_staff=piano_two_staff)

    if len(s.parts) == 0:
        raise ValueError("No transcribed notes to assemble into a score.")
    return s


def assemble_score(
    stem_quantized,
    bpm,
    time_signature=None,
    key_signature=None,
    title="Transcribed Score",
    composer="Score Transcriber",
    piano_two_staff=False,
    split_midi=60,
):
    """
    Build a combined multi-part Score with chord-aware assembly.

    stem_quantized: dict stem_name -> list of (grid_start, duration_units, pitch_hz)

    When piano_two_staff is True and only piano-like content is present, splits
    the 'other' stem into Right Hand / Left Hand parts at split_midi (default 60).
    """
    s = stream.Score()
    s.metadata = metadata.Metadata()
    s.metadata.title = title
    s.metadata.composer = composer

    use_two_staff = piano_two_staff and "other" in stem_quantized and len(stem_quantized) == 1

    if use_two_staff:
        grouped = _group_simultaneous(stem_quantized["other"])
        rh_events, lh_events = _split_events_by_hand(grouped, split_midi=split_midi)

        for part_name, events in ((PIANO_RH_NAME, rh_events), (PIANO_LH_NAME, lh_events)):
            if not events:
                continue
            part = _part_from_grouped_events(events)
            _add_part_metadata(part, bpm, time_signature, key_signature, len(s.parts) == 0)
            part.makeMeasures(inPlace=True)
            s.append(part)
            s.parts[-1].partName = part_name
    else:
        for stem_name in ("drums", "bass", "other", "vocals"):
            if stem_name not in stem_quantized or not stem_quantized[stem_name]:
                continue

            grouped = _group_simultaneous(stem_quantized[stem_name])
            part = _part_from_grouped_events(grouped)
            part.partName = STEM_DISPLAY_NAMES.get(stem_name, stem_name.title())
            _add_part_metadata(part, bpm, time_signature, key_signature, len(s.parts) == 0)
            part.makeMeasures(inPlace=True)
            s.append(part)

    if len(s.parts) == 0:
        raise ValueError("No transcribed notes to assemble into a score.")

    return s


def export_score(score, out_base, *, bpm=None, time_signature=None):
    """
    Write MIDI and MusicXML alongside out_base (no extension).
    Returns dict with 'midi' and 'musicxml' paths.
    """
    out_base = str(out_base)
    midi_path = f"{out_base}.mid"
    xml_path = f"{out_base}.musicxml"

    score.write("midi", fp=midi_path)
    if bpm is not None:
        apply_midi_metadata(midi_path, bpm, time_signature=time_signature)
    score.write("musicxml", fp=xml_path)

    return {"midi": midi_path, "musicxml": xml_path}
