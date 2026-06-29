"""Tempo, beat grid, quantization, and key inference."""

from dataclasses import dataclass

import numpy as np
import librosa
from music21 import key as m21key

from pipeline.config import (
    METER_AUDIO_WEIGHT,
    METER_COMPOUND_MIN_GAP,
    METER_COMPOUND_PRIOR_MARGIN,
    METER_CONFIDENCE_THRESHOLD,
    METER_MIN_PULSES,
    METER_NOTE_WEIGHT,
    METER_SCORE_MARGIN,
    QUANTIZE_DIVISION,
)


@dataclass(frozen=True)
class MeterCandidate:
    """Meter hypothesis scored on a beat or half-beat pulse grid."""

    name: str
    period: int  # pulses per bar at the chosen grid
    use_half_beats: bool = False


# Accent templates on the pulse grid (relative strengths within one bar).
METER_TEMPLATES: dict[str, np.ndarray] = {
    "2/4": np.array([1.0, 0.45]),
    "3/4": np.array([1.0, 0.45, 0.45]),
    "4/4": np.array([1.0, 0.45, 0.45, 0.45]),
    "6/8": np.array([1.0, 0.35, 0.35, 0.85, 0.35, 0.35]),
    "9/8": np.array([1.0, 0.35, 0.35, 0.85, 0.35, 0.35, 0.85, 0.35, 0.35]),
    "12/8": np.array(
        [1.0, 0.35, 0.35, 0.85, 0.35, 0.35, 0.85, 0.35, 0.35, 0.85, 0.35, 0.35]
    ),
}

# Tie-break order when scores are equal. Simple meters first; 4/4 before other simple
# meters reflects its dominance in Western popular music (soft prior, not a default).
METER_PREFERENCE: tuple[str, ...] = ("4/4", "3/4", "2/4", "6/8", "9/8", "12/8")

SIMPLE_METERS = frozenset({"2/4", "3/4", "4/4"})

NOTE_METER_SPECS: dict[str, tuple[float, tuple[float, ...]]] = {
    "2/4": (2.0, (0.0,)),
    "3/4": (3.0, (0.0,)),
    "4/4": (4.0, (0.0,)),
    "6/8": (3.0, (0.0, 1.5)),
    "9/8": (4.5, (0.0, 1.5, 3.0)),
    "12/8": (6.0, (0.0, 1.5, 3.0, 4.5)),
}

# Simple meters on the beat grid; compound meters on half-beat grid.
METER_CANDIDATES: tuple[MeterCandidate, ...] = (
    MeterCandidate("2/4", 2),
    MeterCandidate("3/4", 3),
    MeterCandidate("4/4", 4),
    MeterCandidate("6/8", 6, use_half_beats=True),
    MeterCandidate("9/8", 9, use_half_beats=True),
    MeterCandidate("12/8", 12, use_half_beats=True),
)


def estimate_tempo_and_beats(audio, sr):
    """
    Returns (bpm, beat_times, confidence).
    Confidence is a 0-1 heuristic for beat-grid trustworthiness.
    """
    onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
    tempo_bpm, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    bpm = float(np.atleast_1d(tempo_bpm)[0])

    try:
        win_length = 384
        tempogram = librosa.feature.tempogram(
            onset_envelope=onset_env, sr=sr, win_length=win_length
        )
        mean_tempogram = tempogram.mean(axis=1)
        mean_tempogram_no_dc = mean_tempogram[1:]

        bin_mean = mean_tempogram_no_dc.mean()
        bin_std = mean_tempogram_no_dc.std()
        if bin_std > 1e-9:
            z_score = (mean_tempogram_no_dc.max() - bin_mean) / bin_std
            confidence = float(np.clip((z_score - 2.0) / 5.0, 0, 1))
        else:
            confidence = 0.0
    except Exception:
        confidence = 0.0

    if len(beat_times) < 4:
        confidence = min(confidence, 0.2)

    return bpm, beat_times, confidence


def build_beat_grid_from_anchors(anchor_times):
    """Build constant-tempo beat grid from user downbeat timestamps."""
    anchor_times = sorted(anchor_times)
    if len(anchor_times) < 2:
        raise ValueError("Need at least 2 anchor timestamps to infer a tempo.")

    intervals = np.diff(anchor_times)
    beat_interval = float(np.median(intervals))
    bpm = 60.0 / beat_interval

    n_beats = int(round((anchor_times[-1] - anchor_times[0]) / beat_interval)) + 1
    beat_times = anchor_times[0] + beat_interval * np.arange(n_beats)
    return bpm, beat_times


def resolve_rhythm(audio, sr, bpm_override=None, anchor_times=None):
    """
    Pick tempo/beat grid from override, anchors, or automatic detection.
    Returns (bpm, beat_times, confidence, mode).
    """
    if bpm_override is not None:
        beat_interval = 60.0 / float(bpm_override)
        duration = len(audio) / sr
        n_beats = int(duration / beat_interval) + 1
        beat_times = beat_interval * np.arange(n_beats)
        return float(bpm_override), beat_times, 1.0, "manual_bpm"

    if anchor_times is not None and len(anchor_times) >= 2:
        bpm, beat_times = build_beat_grid_from_anchors(anchor_times)
        return bpm, beat_times, 1.0, "manual_anchors"

    bpm, beat_times, confidence = estimate_tempo_and_beats(audio, sr)
    return bpm, beat_times, confidence, "auto"


def _sample_onset_at_times(onset_env, sr, times):
    """Linearly sample onset envelope at times in seconds."""
    if len(times) == 0:
        return np.array([], dtype=float)
    frame_pos = librosa.time_to_frames(times, sr=sr).astype(float)
    frame_pos = np.clip(frame_pos, 0, len(onset_env) - 1)
    idx = np.floor(frame_pos).astype(int)
    frac = frame_pos - idx
    idx1 = np.minimum(idx + 1, len(onset_env) - 1)
    return (1.0 - frac) * onset_env[idx] + frac * onset_env[idx1]


def _build_pulse_grids(onset_env, sr, beat_times):
    """Beat-grid and half-beat-grid onset strength samples."""
    beat_pulse = _sample_onset_at_times(onset_env, sr, beat_times)
    if len(beat_times) < 2:
        half_times = beat_times
    else:
        half_times = beat_times[:-1] + np.diff(beat_times) * 0.5
    half_pulse = _sample_onset_at_times(onset_env, sr, half_times)
    return beat_pulse, half_pulse


def _template_correlation(pulse, template):
    """Pearson-like correlation of bar shapes with a meter accent template."""
    period = len(template)
    if len(pulse) < period * 2:
        return -1e9
    n_bars = len(pulse) // period
    trimmed = pulse[: n_bars * period].reshape(n_bars, period)
    tmpl = template.astype(float)
    tmpl = tmpl - tmpl.mean()
    tmpl_norm = np.linalg.norm(tmpl)
    if tmpl_norm < 1e-12:
        return -1e9
    tmpl = tmpl / tmpl_norm
    corrs = []
    for bar in trimmed:
        bar = bar.astype(float)
        if bar.std() < 1e-12:
            continue
        bar_z = (bar - bar.mean()) / bar.std()
        corrs.append(float(np.dot(bar_z, tmpl) / period))
    if not corrs:
        return -1e9
    return float(np.mean(corrs))


def _downbeat_salience(pulse, period):
    """Mean downbeat pulse minus mean other positions within full bars."""
    if period < 1 or len(pulse) < period * 2:
        return -1e9
    n_bars = len(pulse) // period
    trimmed = pulse[: n_bars * period]
    if n_bars < 2:
        return -1e9
    down = trimmed[::period]
    other = np.concatenate([trimmed[i::period] for i in range(1, period)])
    if len(other) == 0:
        return -1e9
    return float(down.mean() - other.mean())


def _triplet_grouping_bonus(pulse, period):
    """
    Bonus when period is divisible by 3 (compound /8 meters):
    first beat of each triplet group is stronger than beats 2–3.
    """
    if period % 3 != 0 or len(pulse) < period:
        return 0.0
    n_bars = len(pulse) // period
    trimmed = pulse[: n_bars * period].reshape(n_bars, period)
    if trimmed.shape[0] < 2:
        return 0.0
    group_size = 3
    n_groups = period // group_size
    bonuses = []
    for g in range(n_groups):
        sl = trimmed[:, g * group_size : (g + 1) * group_size]
        if sl.shape[1] < 3:
            continue
        down = sl[:, 0]
        weak = np.concatenate([sl[:, 1], sl[:, 2]])
        bonuses.append(float(down.mean() - weak.mean()))
    if not bonuses:
        return 0.0
    return float(np.mean(bonuses))


def _periodicity_stability(pulse, period):
    """Autocorrelation of bar-summed energy — stable meter => higher score."""
    if period < 1 or len(pulse) < period * 3:
        return 0.0
    n_bars = len(pulse) // period
    bar_energy = pulse[: n_bars * period].reshape(n_bars, period).sum(axis=1)
    if len(bar_energy) < 3:
        return 0.0
    centered = bar_energy - bar_energy.mean()
    denom = float(np.dot(centered, centered))
    if denom < 1e-12:
        return 0.0
    # lag-1 autocorrelation of bar energies
    ac = float(np.dot(centered[:-1], centered[1:]) / denom)
    return max(0.0, ac)


def _score_meter_candidate(pulse, candidate: MeterCandidate):
    template = METER_TEMPLATES.get(candidate.name)
    if template is not None and len(template) == candidate.period:
        template_score = _template_correlation(pulse, template)
    else:
        template_score = -1e9

    salience = _downbeat_salience(pulse, candidate.period)
    triplet = _triplet_grouping_bonus(pulse, candidate.period)
    stability = _periodicity_stability(pulse, candidate.period)

    if template_score > -1e8:
        # Template matching is primary for meters with defined patterns.
        triplet_weight = 0.2 if candidate.name.endswith("/8") else 0.1
        return template_score + triplet_weight * triplet + 0.15 * stability

    if salience <= -1e8:
        return -1e9
    triplet_weight = 0.45 if candidate.name.endswith("/8") else 0.15
    return salience + triplet_weight * triplet + 0.25 * stability


def _aggregate_candidate_scores(raw_scores: dict[str, float]) -> dict[str, float]:
    """Keep the best grid variant score for each meter name."""
    by_name: dict[str, float] = {}
    for key, score in raw_scores.items():
        name = key.split("@", 1)[0]
        by_name[name] = max(by_name.get(name, -1e9), score)
    return by_name


def _normalize_score_dict(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    vals = np.array(list(scores.values()), dtype=float)
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo < 1e-9:
        return {k: 0.5 for k in scores}
    return {k: float((v - lo) / (hi - lo)) for k, v in scores.items()}


def _distance_to_accent(phase, accent_positions, bar_length):
    dists = []
    for accent in accent_positions:
        for shift in (0, bar_length):
            dists.append(abs(phase - accent + shift))
            dists.append(abs(phase - accent - shift))
    return min(dists)


def estimate_time_signature_from_notes(note_events, bpm):
    """
    Score meter candidates by how closely note onsets align to downbeats.

    Returns dict mapping meter name -> score (higher is better).
    """
    if not note_events:
        return {}

    starts = np.array([float(s) for s, _, _ in note_events], dtype=float)
    if len(starts) < 8:
        return {}

    qls = starts * (float(bpm) / 60.0)
    scores: dict[str, float] = {}
    for name, (bar_ql, accents) in NOTE_METER_SPECS.items():
        phases = qls % bar_ql
        dists = [_distance_to_accent(p, accents, bar_ql) for p in phases]
        # Higher is better: tight alignment => score near 0; invert median distance.
        scores[name] = -float(np.median(dists))
    return scores


def _rank_meter_scores(scores: dict[str, float]):
    """Sort meters by score, then by METER_PREFERENCE for stable tie-breaks."""

    def sort_key(item):
        name, score = item
        pref = METER_PREFERENCE.index(name) if name in METER_PREFERENCE else len(METER_PREFERENCE)
        return (score, -pref)

    return sorted(scores.items(), key=sort_key, reverse=True)


def _best_simple_meter(ranked):
    for name, score in ranked:
        if name in SIMPLE_METERS:
            return name, score
    return None, None


def _apply_simplicity_prior(best_name, best_score, ranked, combined_scores):
    """
    Prefer simple meters when a compound meter only leads by a small margin.

    Compound meters (/8) have more accent targets and often score higher on
    ambiguous audio; this prior requires a clearer win before exporting them.
    """
    if best_name in SIMPLE_METERS:
        return best_name, best_score, None

    simple_name, simple_score = _best_simple_meter(ranked)
    if simple_name is None:
        return best_name, best_score, None

    gap = best_score - simple_score
    vals = np.array(list(combined_scores.values()), dtype=float)
    spread = float(vals.max() - vals.min())
    required_gap = max(METER_COMPOUND_MIN_GAP, METER_COMPOUND_PRIOR_MARGIN * spread)

    if gap >= required_gap:
        return best_name, best_score, None

    return simple_name, simple_score, {
        "simplicity_prior": True,
        "raw_best": best_name,
        "raw_best_score": best_score,
        "picked_simple": simple_name,
        "gap": gap,
        "required_gap": required_gap,
    }


def _runner_up_score(combined_scores, best_name, best_score):
    strictly_worse = [
        score for name, score in combined_scores.items()
        if name != best_name and score < best_score - 1e-9
    ]
    if strictly_worse:
        return max(strictly_worse)
    others = [score for name, score in combined_scores.items() if name != best_name]
    if not others:
        return -1e9
    return max(others)


def _pick_meter_from_scores(
    combined_scores: dict[str, float],
    *,
    beat_confidence=1.0,
    source_details: dict | None = None,
    note_confidence_boost=False,
):
    """Select meter + confidence from combined candidate scores."""
    details = dict(source_details or {})
    details["combined"] = combined_scores

    if not combined_scores:
        details["reason"] = "no_scores"
        return None, 0.0, details

    ranked = _rank_meter_scores(combined_scores)
    raw_best_name, raw_best_score = ranked[0]
    best_name, best_score, prior_info = _apply_simplicity_prior(
        raw_best_name, raw_best_score, ranked, combined_scores,
    )
    if prior_info:
        details["simplicity_prior"] = prior_info
        simple_scores = {n: s for n, s in combined_scores.items() if n in SIMPLE_METERS}
        second_score = _runner_up_score(simple_scores, best_name, best_score)
    else:
        second_score = _runner_up_score(combined_scores, best_name, best_score)

    vals = np.array(list(combined_scores.values()), dtype=float)
    score_spread = float(vals.max() - np.median(vals))
    margin = (best_score - second_score) / max(abs(best_score), 1e-9) if second_score > -1e8 else 0.0

    confidence = float(np.clip(0.45 + 0.35 * max(0.0, margin) + 0.2 * score_spread, 0, 1))
    if note_confidence_boost and margin >= METER_SCORE_MARGIN:
        confidence *= float(np.clip(0.65 + beat_confidence * 0.35, 0.65, 1.0))
    else:
        confidence *= float(np.clip(beat_confidence / 0.35, 0, 1))

    if prior_info:
        confidence *= 0.9

    details.update(
        {
            "best": best_name,
            "best_score": best_score,
            "raw_best": raw_best_name,
            "raw_best_score": raw_best_score,
            "second_score": second_score,
            "margin": margin,
        }
    )

    if confidence < METER_CONFIDENCE_THRESHOLD:
        details["reason"] = "low_confidence"
        return None, confidence, details

    if not prior_info and margin < METER_SCORE_MARGIN:
        details["reason"] = "low_confidence"
        return None, confidence, details

    return best_name, confidence, details


def estimate_time_signature(
    audio,
    sr,
    beat_times,
    *,
    bpm=120.0,
    note_events=None,
    onset_env=None,
    beat_confidence=1.0,
):
    """
    Infer time signature from audio accents and (optionally) note-onset alignment.

    Returns (time_signature, confidence, details).
    time_signature is None when confidence is too low.
    """
    details: dict = {"candidates": {}, "mode": "auto"}

    if len(beat_times) < 4:
        details["reason"] = "too_few_beats"
        return None, 0.0, details

    if onset_env is None:
        onset_env = librosa.onset.onset_strength(y=audio, sr=sr)

    beat_pulse, half_pulse = _build_pulse_grids(onset_env, sr, beat_times)

    best_score = -1e9
    for candidate in METER_CANDIDATES:
        pulse = half_pulse if candidate.use_half_beats else beat_pulse
        if len(pulse) < METER_MIN_PULSES:
            continue
        score = _score_meter_candidate(pulse, candidate)
        details["candidates"][f"{candidate.name}@{candidate.period}{'h' if candidate.use_half_beats else 'q'}"] = score
        best_score = max(best_score, score)

    if not details["candidates"]:
        details["reason"] = "insufficient_pulses"
        return None, 0.0, details

    audio_by_name = _aggregate_candidate_scores(details["candidates"])
    details["audio_aggregated"] = audio_by_name

    note_scores = None
    if note_events:
        note_scores = estimate_time_signature_from_notes(note_events, bpm)
        if note_scores:
            details["note_candidates"] = note_scores

    audio_combined = _normalize_score_dict(audio_by_name)
    last_conf = 0.0
    if best_score > 0:
        audio_combined = {k: v * max(best_score, 0.1) for k, v in audio_combined.items()}
        ts, conf, picked = _pick_meter_from_scores(
            audio_combined,
            beat_confidence=beat_confidence,
            source_details=details,
            note_confidence_boost=False,
        )
        last_conf = conf
        if ts is not None:
            picked["meter_source"] = "audio"
            return ts, conf, picked
        details.update(picked)

    if note_scores:
        audio_norm = _normalize_score_dict(audio_by_name)
        note_norm = _normalize_score_dict(note_scores)
        names = set(audio_norm) | set(note_norm)
        combined = {
            name: METER_AUDIO_WEIGHT * audio_norm.get(name, 0.0)
            + METER_NOTE_WEIGHT * note_norm.get(name, 0.0)
            for name in names
        }
        details["blend"] = {"audio": METER_AUDIO_WEIGHT, "note": METER_NOTE_WEIGHT}
        ts, conf, picked = _pick_meter_from_scores(
            combined,
            beat_confidence=beat_confidence,
            source_details=details,
            note_confidence_boost=True,
        )
        picked["meter_source"] = "blend"
        return ts, conf, picked

    if best_score <= 0:
        details["reason"] = "no_positive_salience"
        return None, 0.0, details

    return None, last_conf, details


def format_meter_debug_report(
    details,
    *,
    export_ts=None,
    meter_confidence=None,
    meter_mode=None,
    bpm=None,
    beat_confidence=None,
) -> str:
    """
    Human-readable meter detection breakdown for --debug-meter.

    Scores are fit values (higher = better alignment), not probabilities.
    """
    lines = ["", "=== Meter detection (debug) ==="]

    if bpm is not None:
        lines.append(f"  BPM: {bpm:.1f}")
    if beat_confidence is not None:
        lines.append(f"  Beat confidence: {beat_confidence:.3f}")

    if not details or details.get("mode") == "manual":
        lines.append("  Source: manual (--time override)")
        if export_ts:
            lines.append(f"  Export: {export_ts}")
        lines.append("")
        return "\n".join(lines)

    reason = details.get("reason")
    if reason and reason not in ("low_confidence",):
        lines.append(f"  Early exit: {reason}")

    raw = details.get("candidates") or {}
    if raw:
        lines.append("  Audio (raw grid scores):")
        for key in sorted(raw):
            lines.append(f"    {key:16s}  {raw[key]:+.4f}")

    audio_agg = details.get("audio_aggregated")
    if audio_agg is None and raw:
        audio_agg = _aggregate_candidate_scores(raw)
    if audio_agg:
        lines.append("  Audio (best per meter):")
        for name in METER_PREFERENCE:
            if name in audio_agg:
                lines.append(f"    {name:6s}  {audio_agg[name]:+.4f}")

    note_scores = details.get("note_candidates")
    if note_scores:
        lines.append("  Note onsets:")
        for name in METER_PREFERENCE:
            if name in note_scores:
                lines.append(f"    {name:6s}  {note_scores[name]:+.4f}")
    else:
        lines.append("  Note onsets: (none — no notes or too few onsets)")

    blend = details.get("blend")
    combined = details.get("combined")
    meter_source = details.get("meter_source")
    if combined:
        label = "Combined"
        if blend:
            label = f"Combined ({blend['audio']:.0%} audio + {blend['note']:.0%} notes)"
        elif meter_source == "audio":
            label = "Combined (audio-only ranking)"
        lines.append(f"  {label}:")
        ranked = _rank_meter_scores(combined)
        for name, score in ranked:
            lines.append(f"    {name:6s}  {score:+.4f}")

    best = details.get("best")
    margin = details.get("margin")
    prior = details.get("simplicity_prior")
    if prior:
        lines.append(
            f"  Simplicity prior: {prior['raw_best']} ({prior['raw_best_score']:+.4f}) "
            f"→ {prior['picked_simple']} "
            f"(gap {prior['gap']:.4f} < need {prior['required_gap']:.4f})"
        )
    if best is not None:
        lines.append(f"  Top pick: {best} (score {details.get('best_score', 0):+.4f})")
    if margin is not None:
        lines.append(f"  Margin vs runner-up: {margin:.3f} (need ≥ {METER_SCORE_MARGIN})")

    conf = meter_confidence if meter_confidence is not None else details.get("confidence")
    if conf is not None:
        lines.append(f"  Confidence: {conf:.3f} (threshold {METER_CONFIDENCE_THRESHOLD})")

    if export_ts:
        lines.append(f"  Export: {export_ts} ({meter_mode or 'auto'})")
    elif reason == "low_confidence" or (conf is not None and conf < METER_CONFIDENCE_THRESHOLD):
        lines.append("  Export: (none — below confidence threshold)")
    else:
        lines.append("  Export: (none)")

    lines.append("")
    return "\n".join(lines)


def resolve_time_signature(
    audio,
    sr,
    beat_times,
    *,
    bpm=120.0,
    note_events=None,
    time_signature_override=None,
    onset_env=None,
    beat_confidence=1.0,
):
    """
    Pick meter from override or automatic detection.

    Returns (time_signature, confidence, mode, details).
    """
    if time_signature_override:
        return time_signature_override, 1.0, "manual", {"mode": "manual"}

    ts, conf, details = estimate_time_signature(
        audio,
        sr,
        beat_times,
        bpm=bpm,
        note_events=note_events,
        onset_env=onset_env,
        beat_confidence=beat_confidence,
    )
    if ts is None:
        return None, conf, "auto_low_confidence", details
    source = details.get("meter_source", "audio")
    mode = "auto_blend" if source == "blend" else "auto"
    return ts, conf, mode, details


def quantize_to_beat_grid(note_events, beat_times, division=QUANTIZE_DIVISION):
    """
    Snap note events to a beat subdivision grid.
    Returns (quantized, grid_unit_sec).
    """
    if len(beat_times) < 2:
        beat_duration = 0.5
        grid_unit = beat_duration / division
        grid_origin = 0.0
    else:
        beat_duration = float(np.median(np.diff(beat_times)))
        grid_unit = beat_duration / division
        grid_origin = beat_times[0]

    quantized = []
    for start, end, pitch in note_events:
        grid_start = round((start - grid_origin) / grid_unit)
        grid_end = round((end - grid_origin) / grid_unit)
        duration_units = max(1, grid_end - grid_start)
        quantized.append((grid_start, duration_units, pitch))

    return quantized, grid_unit


def infer_key_from_frequencies(frequencies):
    """Estimate key signature from a list of Hz values. Returns music21 Key or None."""
    if not frequencies:
        return None

    from music21 import note as m21note, stream as m21stream

    from pipeline.transcribe_mono import hz_to_pitch_name

    pitches = []
    for freq in frequencies:
        try:
            pitches.append(m21note.Note(hz_to_pitch_name(freq)).pitch)
        except Exception:
            continue

    if not pitches:
        return None

    s = m21stream.Stream()
    for p in pitches:
        s.append(m21note.Note(p))

    try:
        return s.analyze("key")
    except Exception:
        return None


def parse_key_override(key_str):
    """Parse user key like 'D', 'Am', 'F# major' into music21 Key."""
    if not key_str:
        return None
    text = key_str.strip()
    if text.lower().endswith("m") and len(text) > 1 and " " not in text:
        return m21key.Key(text[:-1], "minor")
    return m21key.Key(text)
