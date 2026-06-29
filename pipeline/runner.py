"""Main transcription orchestrator."""

import tempfile
from pathlib import Path

from music21 import converter

from pipeline.audio import load_and_preprocess, validate_duration
from pipeline.config import BEAT_CONFIDENCE_THRESHOLD, QUANTIZE_DIVISION, STEM_SILENCE_RMS
from pipeline.rhythm import (
    resolve_rhythm,
    resolve_time_signature,
    quantize_to_beat_grid,
    infer_key_from_frequencies,
    parse_key_override,
)
from pipeline.separate import separate_stems, filter_active_stems, cleanup_stem_dir
from pipeline.router import resolve_enabled_stems, resolve_engine
from pipeline.basic_pitch_params import BasicPitchParams
from pipeline.genre_router import resolve_transcription_route, route_summary
from pipeline.transcribe_mono import transcribe_monophonic
from pipeline.transcribe_poly import (
    predict_polyphonic,
    transcribe_polyphonic_from_array,
    _basic_pitch_available,
)
from pipeline.piano_midi import (
    export_piano_midi,
    export_piano_musicxml,
    embed_detected_tempo,
    apply_midi_metadata,
    GM_ELECTRIC_PIANO,
)
from pipeline.assemble import assemble_score, export_score


def _resolve_bpm_and_barred(mix_audio, sr, bpm, anchor_times, force_barred, confidence_threshold):
    bpm_val, beat_times, confidence, rhythm_mode = resolve_rhythm(
        mix_audio, sr, bpm_override=bpm, anchor_times=anchor_times
    )
    use_barred = (
        force_barred
        or rhythm_mode.startswith("manual")
        or confidence >= confidence_threshold
    )
    return bpm_val, beat_times, confidence, rhythm_mode, use_barred


def _resolve_export_meter(
    time_signature_override,
    mix_audio,
    sr,
    beat_times,
    bpm,
    beat_confidence,
    note_events,
):
    """Resolve meter for export; manual override wins over auto detection."""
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


def _transcribe_full_mix(
    file_path,
    out_base,
    title,
    bpm,
    time_signature,
    mix_audio,
    sr,
    beat_times,
    beat_confidence,
    save_basic_pitch_midi,
    bp_params,
    part_name="Full Mix",
):
    """
    Basic Pitch on the full recording — native MIDI matches basicpitch.spotify.com.
    """
    if not _basic_pitch_available():
        raise RuntimeError("basic-pitch is required for this mode.")

    notes, bp_midi = predict_polyphonic(
        str(file_path), params=bp_params, midi_tempo=float(bpm),
    )
    if not notes:
        raise ValueError("No notes detected in audio.")

    export_ts, meter_conf, meter_mode, meter_details = _resolve_export_meter(
        time_signature, mix_audio, sr, beat_times, bpm, beat_confidence, notes,
    )

    midi_path = f"{out_base}.mid"
    bp_midi.write(midi_path)
    embed_detected_tempo(midi_path, bpm, time_signature=export_ts)

    paths = {"midi": midi_path}
    xml_path = f"{out_base}.musicxml"
    try:
        paths["musicxml"] = export_piano_musicxml(
            notes,
            xml_path,
            bpm=bpm,
            time_signature=export_ts,
            two_staff=False,
            title=title,
            part_name=part_name,
            midi_program=GM_ELECTRIC_PIANO,
        )
    except Exception:
        pass

    if save_basic_pitch_midi:
        paths["basic_pitch_midi"] = midi_path

    score = converter.parse(midi_path)
    meter_info = {
        "time_signature": export_ts,
        "meter_confidence": meter_conf,
        "meter_mode": meter_mode,
        "meter_details": meter_details,
    }
    return score, notes, paths, meter_info


def _transcribe_basic_pitch(
    file_path,
    out_base,
    title,
    bpm,
    time_signature,
    mix_audio,
    sr,
    beat_times,
    beat_confidence,
    *,
    two_staff,
    split_midi,
    save_basic_pitch_midi,
    part_name,
    midi_program,
    bp_params,
    use_native_midi=False,
):
    """Basic Pitch -> export (pretty_midi layout or native single track)."""
    if not _basic_pitch_available():
        raise RuntimeError("basic-pitch is required for this mode.")

    notes, bp_midi = predict_polyphonic(
        str(file_path), params=bp_params, midi_tempo=float(bpm),
    )
    if not notes:
        raise ValueError("No notes detected in audio.")

    export_ts, meter_conf, meter_mode, meter_details = _resolve_export_meter(
        time_signature, mix_audio, sr, beat_times, bpm, beat_confidence, notes,
    )

    midi_path = f"{out_base}.mid"
    if use_native_midi and not two_staff:
        bp_midi.write(midi_path)
        embed_detected_tempo(midi_path, bpm, time_signature=export_ts)
    else:
        export_piano_midi(
            notes,
            midi_path,
            bpm=bpm,
            time_signature=export_ts,
            two_staff=two_staff,
            split_midi=split_midi,
            part_name=part_name,
            midi_program=midi_program,
        )

    paths = {"midi": midi_path}
    xml_path = f"{out_base}.musicxml"
    try:
        paths["musicxml"] = export_piano_musicxml(
            notes,
            xml_path,
            bpm=bpm,
            time_signature=export_ts,
            two_staff=two_staff,
            split_midi=split_midi,
            title=title,
            part_name=part_name,
            midi_program=midi_program,
        )
    except Exception:
        pass

    if save_basic_pitch_midi and not use_native_midi:
        bp_out = f"{out_base}_basic_pitch.mid"
        bp_midi.write(bp_out)
        paths["basic_pitch_midi"] = bp_out

    score = converter.parse(midi_path)
    meter_info = {
        "time_signature": export_ts,
        "meter_confidence": meter_conf,
        "meter_mode": meter_mode,
        "meter_details": meter_details,
    }
    return score, notes, paths, meter_info


def _transcribe_piano(
    file_path, out_base, title, bpm, time_signature, mix_audio, sr, beat_times,
    beat_confidence, piano_two_staff, split_midi,
    save_basic_pitch_midi, bp_params, part_name, midi_program,
):
    return _transcribe_basic_pitch(
        file_path, out_base, title, bpm, time_signature,
        mix_audio, sr, beat_times, beat_confidence,
        two_staff=piano_two_staff,
        split_midi=split_midi,
        save_basic_pitch_midi=save_basic_pitch_midi,
        part_name=part_name,
        midi_program=midi_program,
        bp_params=bp_params,
    )


def _transcribe_solo(
    file_path, out_base, title, bpm, time_signature, mix_audio, sr, beat_times,
    beat_confidence, save_basic_pitch_midi,
    bp_params, part_name, midi_program,
):
    return _transcribe_basic_pitch(
        file_path, out_base, title, bpm, time_signature,
        mix_audio, sr, beat_times, beat_confidence,
        two_staff=False,
        split_midi=60,
        save_basic_pitch_midi=save_basic_pitch_midi,
        part_name=part_name,
        midi_program=midi_program,
        bp_params=bp_params,
    )


def _mode_info_base(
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
        "pathway": route.pathway,
        "route": route_summary(route),
        "basic_pitch": bp_params.to_dict(),
        "piano_mode": route.pathway == "piano",
        "solo_mode": route.pathway == "solo",
        "full_mix_mode": route.pathway == "full_mix",
    }


def transcribe_mixed(
    file_path,
    title=None,
    composer="Score Transcriber",
    out_base=None,
    *,
    genre=None,
    ensemble=None,
    separate=True,
    enabled_stems=None,
    poly_stems=None,
    mono_stems=None,
    bpm=None,
    time_signature=None,
    key=None,
    anchor_times=None,
    force_barred=False,
    confidence_threshold=BEAT_CONFIDENCE_THRESHOLD,
    piano_mode=False,
    piano_two_staff=True,
    split_midi=60,
    save_basic_pitch_midi=False,
    preset=None,
    basic_pitch_params: BasicPitchParams | None = None,
    basic_pitch_overrides=None,
):
    """
    Transcribe audio using genre/ensemble routing or legacy flags.

    Returns (score, info_dict, export_paths).
    """
    file_path = Path(file_path)
    title = title or file_path.stem
    out_base = out_base or str(file_path.with_suffix(""))

    route = resolve_transcription_route(
        genre=genre,
        ensemble=ensemble,
        piano_mode=piano_mode,
        separate=separate,
        preset=preset,
        basic_pitch_overrides=basic_pitch_overrides,
    )
    bp_params = basic_pitch_params or route.bp_params

    duration_sec = validate_duration(file_path)
    trim = route.pathway in ("piano", "solo", "full_mix")
    mix_audio, sr = load_and_preprocess(file_path, trim_silence=trim)

    bpm_val, beat_times, confidence, rhythm_mode, use_barred = _resolve_bpm_and_barred(
        mix_audio, sr, bpm, anchor_times, force_barred, confidence_threshold
    )

    time_sig = time_signature
    meter_confidence = None
    meter_mode = None
    key_override = parse_key_override(key)

    if route.pathway == "full_mix":
        score, notes, paths, meter_info = _transcribe_full_mix(
            file_path, out_base, title, bpm_val, time_sig,
            mix_audio, sr, beat_times, confidence,
            save_basic_pitch_midi, bp_params, part_name=route.part_name,
        )
        time_sig = meter_info["time_signature"]
        meter_confidence = meter_info["meter_confidence"]
        meter_mode = meter_info["meter_mode"]
        key_sig = key_override or infer_key_from_frequencies([f for _, _, f in notes])
        info = {
            **_mode_info_base(
                rhythm_mode, bpm_val, confidence, time_sig, key_sig, duration_sec,
                route, bp_params,
                meter_confidence=meter_confidence, meter_mode=meter_mode,
                meter_details=meter_info.get("meter_details"),
            ),
            "mode": "full_mix_basic_pitch",
            "export_engine": "basic_pitch_native",
            "stems_transcribed": ["full_mix"],
            "stem_engines": {"full_mix": "poly"},
            "n_notes": {"full_mix": len(notes)},
            "piano_two_staff": False,
        }
        return score, info, paths

    if route.pathway == "piano":
        score, notes, paths, meter_info = _transcribe_piano(
            file_path, out_base, title, bpm_val, time_sig,
            mix_audio, sr, beat_times, confidence,
            piano_two_staff, split_midi, save_basic_pitch_midi,
            bp_params, route.part_name, route.midi_program,
        )
        time_sig = meter_info["time_signature"]
        meter_confidence = meter_info["meter_confidence"]
        meter_mode = meter_info["meter_mode"]
        key_sig = key_override or infer_key_from_frequencies([f for _, _, f in notes])
        info = {
            **_mode_info_base(
                rhythm_mode, bpm_val, confidence, time_sig, key_sig, duration_sec,
                route, bp_params,
                meter_confidence=meter_confidence, meter_mode=meter_mode,
                meter_details=meter_info.get("meter_details"),
            ),
            "mode": "piano_pretty_midi",
            "export_engine": "pretty_midi",
            "stems_transcribed": ["piano"],
            "stem_engines": {"piano": "poly"},
            "n_notes": {"piano": len(notes)},
            "piano_two_staff": piano_two_staff,
        }
        return score, info, paths

    if route.pathway == "solo":
        score, notes, paths, meter_info = _transcribe_solo(
            file_path, out_base, title, bpm_val, time_sig,
            mix_audio, sr, beat_times, confidence,
            save_basic_pitch_midi, bp_params, route.part_name, route.midi_program,
        )
        time_sig = meter_info["time_signature"]
        meter_confidence = meter_info["meter_confidence"]
        meter_mode = meter_info["meter_mode"]
        key_sig = key_override or infer_key_from_frequencies([f for _, _, f in notes])
        info = {
            **_mode_info_base(
                rhythm_mode, bpm_val, confidence, time_sig, key_sig, duration_sec,
                route, bp_params,
                meter_confidence=meter_confidence, meter_mode=meter_mode,
                meter_details=meter_info.get("meter_details"),
            ),
            "mode": "solo_pretty_midi",
            "export_engine": "pretty_midi",
            "stems_transcribed": ["solo"],
            "stem_engines": {"solo": "poly"},
            "n_notes": {"solo": len(notes)},
            "piano_two_staff": False,
        }
        return score, info, paths

    # ---- Stems pathway (Demucs + music21) ----
    poly_stems = list(poly_stems or [])
    if route.force_poly_stems:
        for stem in route.force_poly_stems:
            if stem not in poly_stems:
                poly_stems.append(stem)

    stem_wav_paths = {}
    temp_sep_dir = tempfile.mkdtemp(prefix="demucs_")
    stem_wav_paths = separate_stems(file_path, out_dir=temp_sep_dir)
    active = filter_active_stems(
        stem_wav_paths,
        enabled=resolve_enabled_stems(enabled_stems),
        rms_threshold=STEM_SILENCE_RMS,
    )

    if not active:
        cleanup_stem_dir(temp_sep_dir)
        raise ValueError(
            "No active stems to transcribe. All stems were silent or filtered out."
        )

    stem_notes = {}
    stem_engines = {}
    all_frequencies = []
    user_poly = set(poly_stems)
    user_mono = set(mono_stems or [])

    for stem_name, (audio, stem_sr) in active.items():
        wav_path = stem_wav_paths.get(stem_name)
        engine = resolve_engine(stem_name, user_poly, user_mono, wav_path)
        stem_engines[stem_name] = engine

        if engine == "poly":
            notes = transcribe_polyphonic_from_array(
                audio, stem_sr, params=bp_params, midi_tempo=bpm_val,
            )
        else:
            notes = transcribe_monophonic(audio, stem_sr)

        if notes:
            stem_notes[stem_name] = notes
            all_frequencies.extend(freq for _, _, freq in notes)

    cleanup_stem_dir(temp_sep_dir)

    if not stem_notes:
        raise ValueError(
            "No notes detected in any active stem. "
            "Try a different genre (e.g. jazz → full mix) or check audio quality."
        )

    all_notes = [n for notes in stem_notes.values() for n in notes]
    export_ts, meter_confidence, meter_mode, meter_details = _resolve_export_meter(
        time_sig, mix_audio, sr, beat_times, bpm_val, confidence, all_notes,
    )
    time_sig = export_ts

    stem_quantized = {}
    for stem_name, notes in stem_notes.items():
        if use_barred:
            q, _ = quantize_to_beat_grid(notes, beat_times, division=QUANTIZE_DIVISION)
            stem_quantized[stem_name] = q
        else:
            q = []
            for start, end, freq in notes:
                grid_start = round(start * 4)
                dur = max(1, round((end - start) * 4))
                q.append((grid_start, dur, freq))
            stem_quantized[stem_name] = q

    key_sig = key_override
    if key_sig is None:
        inferred = infer_key_from_frequencies(all_frequencies)
        if inferred is not None:
            key_sig = inferred

    score = assemble_score(
        stem_quantized,
        bpm=bpm_val,
        time_signature=time_sig,
        key_signature=key_sig,
        title=title,
        composer=composer,
        piano_two_staff=False,
        split_midi=split_midi,
    )

    paths = export_score(score, out_base, bpm=bpm_val, time_signature=time_sig)

    info = {
        **_mode_info_base(
            rhythm_mode, bpm_val, confidence, time_sig, key_sig, duration_sec,
            route, bp_params,
            meter_confidence=meter_confidence, meter_mode=meter_mode,
            meter_details=meter_details,
        ),
        "mode": "barred" if use_barred else "unbarred_fallback",
        "export_engine": "music21",
        "stems_transcribed": list(stem_notes.keys()),
        "stem_engines": stem_engines,
        "n_notes": {k: len(v) for k, v in stem_notes.items()},
        "piano_two_staff": False,
        "full_mix_mode": False,
    }

    return score, info, paths
