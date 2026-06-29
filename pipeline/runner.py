"""Demo transcription orchestrator — Demucs stems + per-part transcription."""

from pathlib import Path

import librosa

from pipeline.audio import load_and_preprocess, validate_duration, prepare_stem_for_transcription, stem_rms
from pipeline.config import STEM_NAMES, STEM_SILENCE_RMS
from pipeline.rhythm import (
    resolve_rhythm,
    resolve_time_signature,
    infer_key_from_frequencies,
    parse_key_override,
)
from pipeline.separate import filter_active_stems
from pipeline.router import resolve_engine
from pipeline.basic_pitch_params import resolve_stem_basic_pitch_params
from pipeline.genre_router import resolve_transcription_route, route_summary
from pipeline.transcribe_mono import transcribe_monophonic
from pipeline.transcribe_poly import transcribe_polyphonic
from pipeline.piano_midi import export_multipart_stem_midi
from pipeline.stem_onset import estimate_vocal_content_onset, clip_notes_to_content_onset


def _resolve_export_meter(
    time_signature_override,
    mix_audio,
    sr,
    beat_times,
    bpm,
    beat_confidence,
    note_events,
):
    if time_signature_override:
        return time_signature_override, 1.0, "manual", {"mode": "manual"}
    return resolve_time_signature(
        mix_audio,
        sr,
        beat_times,
        bpm=bpm,
        note_events=note_events,
        beat_confidence=beat_confidence,
    )


def _info_base(
    rhythm_mode, bpm_val, confidence, time_sig, key_sig, duration_sec, route, bp_params,
    *, meter_confidence=None, meter_mode=None, meter_details=None,
):
    return {
        "rhythm_mode": rhythm_mode,
        "bpm": bpm_val,
        "midi_tempo_bpm": bpm_val,
        "beat_confidence": confidence if rhythm_mode == "auto" else None,
        "time_signature": time_sig,
        "meter_confidence": meter_confidence,
        "meter_mode": meter_mode,
        "meter_details": meter_details,
        "key": str(key_sig) if key_sig else None,
        "duration_sec": duration_sec,
        "genre": route.genre,
        "ensemble": route.ensemble,
        "pathway": "stems",
        "route": route_summary(route),
        "basic_pitch": bp_params.to_dict(),
    }


def _serialize_stem_note_events(stem_notes):
    """Wall-clock note times for client-side piano roll."""
    serialized = {}
    for stem, notes in stem_notes.items():
        serialized[stem] = [
            {
                "start": round(float(start), 5),
                "end": round(float(end), 5),
                "pitch": int(max(0, min(127, round(librosa.hz_to_midi(freq))))),
            }
            for start, end, freq in notes
        ]
    return serialized


def transcribe_mixed(
    file_path,
    title=None,
    out_base=None,
    *,
    genre=None,
    bpm=None,
    time_signature=None,
    key=None,
    pre_separated_stems=None,
):
    """
    Transcribe pre-separated Demucs stems into a multi-part MIDI preview.

    Returns (None, info_dict, {"midi": path}).
    """
    if not pre_separated_stems:
        raise ValueError("Demo requires pre-separated stems.")

    file_path = Path(file_path)
    title = title or file_path.stem
    out_base = out_base or str(file_path.with_suffix(""))

    route = resolve_transcription_route(genre=genre)
    bp_params = route.bp_params

    duration_sec = validate_duration(file_path)
    mix_audio, sr = load_and_preprocess(file_path, trim_silence=False)

    bpm_val, beat_times, confidence, rhythm_mode = resolve_rhythm(
        mix_audio, sr, bpm_override=bpm,
    )

    active = filter_active_stems(
        pre_separated_stems,
        rms_threshold=STEM_SILENCE_RMS,
    )
    skipped_stems = [
        name for name in STEM_NAMES
        if name in pre_separated_stems and name not in active
    ]

    if not active:
        raise ValueError(
            "No active stems to transcribe. All stems were silent or filtered out."
        )

    stem_notes = {}
    stem_engines = {}
    stem_content_onsets = {}
    all_frequencies = []

    for stem_name, (audio, stem_sr) in active.items():
        wav_path = pre_separated_stems.get(stem_name)
        if wav_path is None:
            continue
        engine = resolve_engine(stem_name, wav_path)
        stem_engines[stem_name] = engine
        stem_level = stem_rms(audio)

        if engine == "poly":
            stem_bp = resolve_stem_basic_pitch_params(stem_name, bp_params)
            notes = transcribe_polyphonic(
                str(wav_path), params=stem_bp, midi_tempo=bpm_val,
            )
        else:
            audio_for_mono = prepare_stem_for_transcription(audio, rms=stem_level)
            mono_kw = {"fmin": 80.0, "fmax": 1100.0} if stem_name == "vocals" else {}
            notes = transcribe_monophonic(audio_for_mono, stem_sr, **mono_kw)

        if stem_name == "vocals" and notes:
            vocal_onset = estimate_vocal_content_onset(audio, stem_sr)
            stem_content_onsets[stem_name] = round(vocal_onset, 4)
            notes = clip_notes_to_content_onset(notes, vocal_onset)

        if notes:
            stem_notes[stem_name] = notes
            all_frequencies.extend(freq for _, _, freq in notes)

    if not stem_notes:
        raise ValueError(
            "No notes detected in any active stem. "
            "Try a different genre or check audio quality."
        )

    all_notes = [n for notes in stem_notes.values() for n in notes]
    export_ts, meter_confidence, meter_mode, meter_details = _resolve_export_meter(
        time_signature, mix_audio, sr, beat_times, bpm_val, confidence, all_notes,
    )

    key_sig = parse_key_override(key)
    if key_sig is None:
        inferred = infer_key_from_frequencies(all_frequencies)
        if inferred is not None:
            key_sig = inferred

    midi_path = f"{out_base}.mid"
    export_multipart_stem_midi(
        stem_notes,
        midi_path,
        bpm=bpm_val,
        time_signature=export_ts,
    )

    info = {
        **_info_base(
            rhythm_mode, bpm_val, confidence, export_ts, key_sig, duration_sec,
            route, bp_params,
            meter_confidence=meter_confidence, meter_mode=meter_mode,
            meter_details=meter_details,
        ),
        "export_engine": "pretty_midi",
        "stems_transcribed": list(stem_notes.keys()),
        "stems_skipped_silent": skipped_stems,
        "stem_content_onsets": stem_content_onsets,
        "stem_engines": stem_engines,
        "n_notes": {k: len(v) for k, v in stem_notes.items()},
        "stem_note_events": _serialize_stem_note_events(stem_notes),
    }

    return None, info, {"midi": midi_path}
