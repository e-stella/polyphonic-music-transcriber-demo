"""Export piano MIDI via pretty_midi (preserves Basic Pitch wall-clock timing)."""

from pathlib import Path

import librosa
import pretty_midi


PIANO_RH_NAME = "Right Hand"
PIANO_LH_NAME = "Left Hand"

# General MIDI program numbers
GM_PIANO = 0
GM_VIOLIN = 40
GM_ELECTRIC_PIANO = 4  # Basic Pitch native default (Electric Piano 1)


def _hz_to_midi(freq):
    return int(round(librosa.hz_to_midi(freq)))


def _pitch_to_midi(pitch):
    if isinstance(pitch, (int, float)) and pitch > 0:
        return _hz_to_midi(pitch)
    from music21 import note as m21note
    return m21note.Note(pitch).pitch.midi


def _pitch_to_hz_or_name(pitch):
    if isinstance(pitch, (int, float)) and pitch > 0:
        name = librosa.hz_to_note(pitch)
        return name.replace("♯", "#").replace("♭", "-")
    return pitch


def export_piano_midi(
    note_events,
    out_path,
    *,
    bpm=120,
    time_signature=None,
    two_staff=True,
    split_midi=60,
    velocity=80,
    part_name="Piano",
    midi_program=GM_PIANO,
):
    """
    Write a MIDI file from (start_sec, end_sec, freq_hz) note events.

    Note start/end are wall-clock seconds from the audio. `bpm` only sets the
    MIDI tempo meta event (playback / notation speed), not note timestamps.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))

    if two_staff:
        rh = pretty_midi.Instrument(program=midi_program, name=PIANO_RH_NAME, is_drum=False)
        lh = pretty_midi.Instrument(program=midi_program, name=PIANO_LH_NAME, is_drum=False)
        for start, end, freq in note_events:
            if end - start < 0.03:
                continue
            pitch = _hz_to_midi(freq)
            note = pretty_midi.Note(
                velocity=velocity, pitch=pitch, start=float(start), end=float(end)
            )
            if pitch >= split_midi:
                rh.notes.append(note)
            else:
                lh.notes.append(note)
        instruments = [inst for inst in (rh, lh) if inst.notes]
    else:
        piano = pretty_midi.Instrument(program=midi_program, name=part_name, is_drum=False)
        for start, end, freq in note_events:
            if end - start < 0.03:
                continue
            pitch = _hz_to_midi(freq)
            piano.notes.append(
                pretty_midi.Note(
                    velocity=velocity, pitch=pitch, start=float(start), end=float(end)
                )
            )
        instruments = [piano]

    if not instruments or not any(inst.notes for inst in instruments):
        raise ValueError("No notes to write to piano MIDI.")

    pm.instruments = instruments
    pm.write(str(out_path))
    embed_detected_tempo(out_path, bpm, time_signature=time_signature)
    return str(out_path)


def embed_detected_tempo(midi_path, bpm, time_signature=None):
    """
    Set MIDI tempo meta; optionally set time signature.

    By default no time signature is written (matches basicpitch.spotify.com).
    pretty_midi always injects 4/4 on write — this strips that unless
    ``time_signature`` is provided (e.g. ``--time 6/8``).
    """
    apply_midi_metadata(midi_path, bpm, time_signature=time_signature)


def _parse_time_signature(time_signature):
    """Parse '6/8', '4/4', etc. into (numerator, beat-unit denominator) for mido."""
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


# Durations music21 can reliably emit to MusicXML
_EXPRESSIBLE_QL = (
    0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0,
)


def _snap_ql(ql):
    target = max(_EXPRESSIBLE_QL[0], ql)
    return min(_EXPRESSIBLE_QL, key=lambda d: abs(d - target))


def _m21_instrument(part_name, midi_program):
    from music21 import instrument

    name = part_name.lower()
    if midi_program == GM_VIOLIN or name == "violin":
        return instrument.Violin()
    if midi_program == GM_PIANO or name == "piano":
        return instrument.Piano()
    if midi_program == GM_ELECTRIC_PIANO:
        ep = getattr(instrument, "ElectricPiano", None)
        inst = ep() if ep is not None else instrument.Piano()
        inst.partName = part_name
        return inst
    from_program = getattr(instrument, "fromMidiProgram", None)
    if from_program is not None:
        inst = from_program(midi_program)
        inst.partName = part_name
        return inst
    inst = instrument.Instrument()
    inst.partName = part_name
    inst.midiProgram = midi_program
    return inst


def _append_parts_to_score(score, parts, *, two_staff):
    """Append parts; brace RH/LH into one piano grand staff when requested."""
    if two_staff and len(parts) == 2:
        from music21 import layout

        score.insert(0, layout.StaffGroup(parts, symbol="brace", barTogether="true"))
    for part in parts:
        score.append(part)


def export_piano_musicxml(
    note_events,
    xml_path,
    *,
    bpm=120,
    time_signature=None,
    two_staff=True,
    split_midi=60,
    title="Transcribed Score",
    part_name="Piano",
    midi_program=GM_PIANO,
):
    """
    Write MusicXML directly from note events + tempo.

    Converts seconds -> quarterLength as ql = seconds * (bpm / 60), so the
    written tempo matches note spacing (avoids music21 MIDI round-trip bugs).
    """
    from music21 import stream, note, chord, meter, tempo, metadata, duration as m21duration

    grouped = []
    sorted_notes = sorted(note_events, key=lambda x: x[0])
    for start, end, pitch in sorted_notes:
        if end - start < 0.03:
            continue
        if grouped and abs(start - grouped[-1][0]) <= 0.03:
            grouped[-1][1] = max(grouped[-1][1], end)
            grouped[-1][2].append(pitch)
        else:
            grouped.append([start, end, [pitch]])

    beats_per_sec = bpm / 60.0
    s = stream.Score()
    s.metadata = metadata.Metadata()
    s.metadata.title = title

    def build_part(events, staff_name, *, include_tempo):
        part = stream.Part()
        part.partName = staff_name
        part.insert(0, _m21_instrument(staff_name, midi_program))
        if time_signature:
            part.insert(0, meter.TimeSignature(time_signature))
        if include_tempo:
            part.insert(0, tempo.MetronomeMark(number=float(bpm)))
        cursor = 0.0
        for start, end, pitches in sorted(events, key=lambda x: x[0]):
            ql_start = start * beats_per_sec
            ql_dur = _snap_ql(max(_EXPRESSIBLE_QL[3], (end - start) * beats_per_sec))
            if ql_start > cursor + 1e-6:
                r = note.Rest()
                r.duration = m21duration.Duration(_snap_ql(ql_start - cursor))
                part.append(r)
                cursor += r.duration.quarterLength
            names = [_pitch_to_hz_or_name(p) for p in pitches]
            if len(names) == 1:
                n = note.Note(names[0])
                n.duration = m21duration.Duration(ql_dur)
                part.append(n)
            else:
                c = chord.Chord(names)
                c.duration = m21duration.Duration(ql_dur)
                part.append(c)
            cursor = ql_start + ql_dur
        part.makeMeasures(inPlace=True)
        return part

    rh_events = []
    lh_events = []
    for start, end, pitches in grouped:
        if two_staff:
            rh_p = [p for p in pitches if _pitch_to_midi(p) >= split_midi]
            lh_p = [p for p in pitches if _pitch_to_midi(p) < split_midi]
            if rh_p:
                rh_events.append((start, end, rh_p))
            if lh_p:
                lh_events.append((start, end, lh_p))
        else:
            rh_events.append((start, end, pitches))

    part_specs = (
        [(PIANO_RH_NAME, rh_events), (PIANO_LH_NAME, lh_events)]
        if two_staff
        else [(part_name, rh_events)]
    )
    built_parts = []
    for staff_name, events in part_specs:
        if events:
            built_parts.append(
                build_part(events, staff_name, include_tempo=len(built_parts) == 0)
            )
    _append_parts_to_score(s, built_parts, two_staff=two_staff)

    if len(s.parts) == 0:
        raise ValueError("No notes to write to MusicXML.")

    xml_path = Path(xml_path)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    s.write("musicxml", fp=str(xml_path))
    return str(xml_path)


def export_musicxml_from_midi(midi_path, xml_path):
    """Legacy: MusicXML via music21 MIDI parse (prefer export_piano_musicxml)."""
    from music21 import converter

    score = converter.parse(str(midi_path))
    score.write("musicxml", fp=str(xml_path))
    return str(xml_path)
