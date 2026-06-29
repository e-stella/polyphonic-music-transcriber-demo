const form = document.getElementById("upload-form");
const statusEl = document.getElementById("status");
const statusText = document.getElementById("status-text");
const statusDetail = document.getElementById("status-detail");
const resultsEl = document.getElementById("results");
const infoEl = document.getElementById("info");
const submitBtn = document.getElementById("submit-btn");
const playerSection = document.getElementById("player-section");
const playerWrap = document.getElementById("midi-player-wrap");
const playerStatus = document.getElementById("player-status");
const midiPlayer = document.getElementById("midi-player");
const stemControls = document.getElementById("stem-controls");
const rollPartControlsEl = document.getElementById("roll-part-controls");
const stemsUnavailable = document.getElementById("stems-unavailable");
const stemsError = document.getElementById("stems-error");
const stemsPlayAll = document.getElementById("stems-play-all");
const stemsStopAll = document.getElementById("stems-stop-all");
const viewTabs = document.querySelectorAll(".view-tab");
const tabPanels = {
  stems: document.getElementById("tab-stems"),
  "piano-roll": document.getElementById("tab-piano-roll"),
};

const STEM_LABELS = {
  vocals: "Vocals",
  drums: "Drums",
  bass: "Bass",
  other: "Other",
};

let midiObjectUrl = null;
let cachedNoteSequence = null;
let cachedJobId = null;
let cachedStems = [];
let stemPlayers = [];
let rollPartPlayers = [];
let rollPartSolo = null;
let cachedFullNoteSequence = null;
let cachedStemNoteEvents = null;
let cachedPlaybackMeta = { bpm: 120, timeSig: "4/4" };
let defaultTab = "stems";

const STEM_ORDER = ["drums", "bass", "other", "vocals"];

/** Fixed Magenta instrument slot per stem (stable piano-roll colors). */
const STEM_INSTRUMENT_INDEX = {
  drums: 0,
  bass: 1,
  other: 2,
  vocals: 3,
};

const STEM_MIDI_PROGRAMS = {
  drums: 0,
  bass: 32,
  other: 4,
  vocals: 0,
};

const STEM_NAME_LOOKUP = Object.fromEntries(
  Object.entries(STEM_LABELS).map(([stem, label]) => [label.toLowerCase(), stem]),
);

function buildFixedStemInstruments() {
  return STEM_ORDER.map((stem) => ({
    program: STEM_MIDI_PROGRAMS[stem] ?? 0,
    name: STEM_LABELS[stem] || stem,
  }));
}

function normalizeToFixedStemInstruments(noteSequence) {
  const seq = cloneNoteSequence(noteSequence);
  const stemByOldIndex = (seq.instruments || []).map(
    (inst) => STEM_NAME_LOOKUP[(inst.name || "").toLowerCase()],
  );

  seq.notes = (seq.notes || []).map((note) => {
    const stem = stemByOldIndex[note.instrument];
    const instrument =
      stem != null ? STEM_INSTRUMENT_INDEX[stem] : note.instrument;
    return { ...note, instrument };
  });
  seq.instruments = buildFixedStemInstruments();
  return seq;
}

function cloneNoteSequence(sequence) {
  return core.sequences.clone(sequence);
}

function inferStemsFromSequence(sequence) {
  if (!sequence?.instruments?.length) return [];
  return sequence.instruments
    .map((inst) => STEM_NAME_LOOKUP[(inst.name || "").toLowerCase()])
    .filter(Boolean);
}

function buildNoteSequenceFromStemEvents(stemNoteEvents, bpm, timeSig = "4/4") {
  const instruments = buildFixedStemInstruments();

  const notes = [];
  let totalTime = 0;
  for (const stem of STEM_ORDER) {
    const events = stemNoteEvents[stem];
    if (!events?.length) continue;
    const instrument = STEM_INSTRUMENT_INDEX[stem];
    for (const ev of events) {
      const startTime = ev.start;
      const endTime = Math.max(startTime + 0.05, ev.end);
      notes.push({
        pitch: ev.pitch,
        startTime,
        endTime,
        velocity: 80,
        instrument,
      });
      totalTime = Math.max(totalTime, endTime);
    }
  }

  notes.sort((a, b) => a.startTime - b.startTime);
  const parts = String(timeSig || "4/4").split("/");
  const numerator = Number(parts[0]) || 4;
  const denominator = Number(parts[1]) || 4;

  return {
    notes,
    instruments,
    totalTime,
    tempos: [{ time: 0, qpm: bpm }],
    timeSignatures: [{ time: 0, numerator, denominator }],
  };
}

function listTranscribedStems(stemNoteEvents, fallbackStems) {
  if (stemNoteEvents && Object.keys(stemNoteEvents).length > 0) {
    return STEM_ORDER.filter((stem) => stemNoteEvents[stem]?.length);
  }
  if (fallbackStems?.length) {
    return STEM_ORDER.filter((stem) => fallbackStems.includes(stem));
  }
  return [];
}

function getActiveRollStems() {
  if (rollPartSolo) return [rollPartSolo];
  return rollPartPlayers
    .filter(({ muted }) => !muted)
    .map(({ name }) => name);
}

function buildFilteredNoteSequence() {
  const activeStems = new Set(getActiveRollStems());

  if (cachedStemNoteEvents) {
    const filteredEvents = {};
    for (const stem of STEM_ORDER) {
      if (activeStems.has(stem) && cachedStemNoteEvents[stem]?.length) {
        filteredEvents[stem] = cachedStemNoteEvents[stem];
      }
    }
    return buildNoteSequenceFromStemEvents(
      filteredEvents,
      cachedPlaybackMeta.bpm,
      cachedPlaybackMeta.timeSig,
    );
  }

  if (!cachedFullNoteSequence) return null;

  const filtered = cloneNoteSequence(cachedFullNoteSequence);
  filtered.notes = filtered.notes.filter((note) => {
    const stem = STEM_ORDER[note.instrument];
    return stem && activeStems.has(stem);
  });
  filtered.instruments = buildFixedStemInstruments();

  if (filtered.notes.length === 0) {
    filtered.totalTime = 0;
  } else {
    filtered.totalTime = Math.max(...filtered.notes.map((note) => note.endTime));
  }

  return filtered;
}

function applyRollPartFilter() {
  if (!cachedFullNoteSequence) return;

  const noteSequence = buildFilteredNoteSequence();
  if (!noteSequence) return;

  cachedNoteSequence = noteSequence;
  midiPlayer.noteSequence = noteSequence;
}

function clearRollPartControls() {
  rollPartPlayers = [];
  rollPartSolo = null;
  if (rollPartControlsEl) rollPartControlsEl.innerHTML = "";
}

function buildRollPartControls(stemNames) {
  clearRollPartControls();
  if (!rollPartControlsEl || !stemNames.length) return;

  stemNames.forEach((name) => {
    const row = document.createElement("div");
    row.className = "part-row";
    row.dataset.stem = name;

    const label = document.createElement("span");
    label.className = "stem-label part-swatch";
    label.dataset.stem = name;
    label.textContent = STEM_LABELS[name] || name;

    const mute = document.createElement("button");
    mute.type = "button";
    mute.className = "button secondary stem-mute";
    mute.textContent = "Mute";
    mute.setAttribute("aria-pressed", "false");

    const solo = document.createElement("button");
    solo.type = "button";
    solo.className = "button secondary stem-solo";
    solo.textContent = "Solo";
    solo.setAttribute("aria-pressed", "false");

    const player = { name, muted: false, muteBtn: mute, soloBtn: solo };
    rollPartPlayers.push(player);

    mute.addEventListener("click", () => {
      if (rollPartSolo) {
        rollPartSolo = null;
        rollPartPlayers.forEach((entry) => {
          entry.soloBtn.classList.remove("active");
          entry.soloBtn.setAttribute("aria-pressed", "false");
        });
      }
      player.muted = !player.muted;
      mute.classList.toggle("active", player.muted);
      mute.setAttribute("aria-pressed", player.muted ? "true" : "false");
      applyRollPartFilter();
    });

    solo.addEventListener("click", () => {
      const activating = rollPartSolo !== name;
      rollPartSolo = activating ? name : null;
      rollPartPlayers.forEach((entry) => {
        const isSolo = rollPartSolo === entry.name;
        entry.soloBtn.classList.toggle("active", isSolo);
        entry.soloBtn.setAttribute("aria-pressed", isSolo ? "true" : "false");
        entry.muted = false;
        entry.muteBtn.classList.remove("active");
        entry.muteBtn.setAttribute("aria-pressed", "false");
      });
      applyRollPartFilter();
    });

    row.append(label, mute, solo);
    rollPartControlsEl.appendChild(row);
  });
}

function formatMaxDuration(sec) {
  if (sec >= 60 && sec % 60 === 0) return `${sec / 60} min`;
  if (sec >= 60) return `${(sec / 60).toFixed(1)} min`;
  return `${sec}s`;
}

function midiB64ToObjectUrl(midiB64) {
  const bin = atob(midiB64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return URL.createObjectURL(new Blob([bytes], { type: "audio/midi" }));
}

function clearStemPlayers() {
  stemPlayers.forEach(({ audio }) => {
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
  });
  stemPlayers = [];
  stemControls.innerHTML = "";
}

function buildStemControls(jobId, stemNames) {
  clearStemPlayers();
  stemsUnavailable.classList.add("hidden");
  stemsError.classList.add("hidden");

  stemNames.forEach((name) => {
    const row = document.createElement("div");
    row.className = "stem-row";
    row.dataset.stem = name;

    const label = document.createElement("span");
    label.className = "stem-label";
    label.textContent = STEM_LABELS[name] || name;

    const audio = document.createElement("audio");
    audio.preload = "metadata";
    audio.src = `/api/jobs/${jobId}/stem/${name}`;

    const volume = document.createElement("input");
    volume.type = "range";
    volume.min = "0";
    volume.max = "1";
    volume.step = "0.01";
    volume.value = "0.85";
    volume.className = "stem-volume";
    volume.setAttribute("aria-label", `${STEM_LABELS[name] || name} volume`);

    const mute = document.createElement("button");
    mute.type = "button";
    mute.className = "button secondary stem-mute";
    mute.textContent = "Mute";

    const solo = document.createElement("button");
    solo.type = "button";
    solo.className = "button secondary stem-solo";
    solo.textContent = "Solo";

    const download = document.createElement("a");
    download.className = "button secondary stem-download";
    download.textContent = "WAV";
    download.href = `/api/jobs/${jobId}/stem/${name}?download=1`;
    download.download = `${name}.wav`;
    download.setAttribute("aria-label", `Download ${STEM_LABELS[name] || name} WAV`);

    volume.addEventListener("input", () => {
      audio.volume = Number(volume.value);
    });
    audio.volume = Number(volume.value);

    mute.addEventListener("click", () => {
      audio.muted = !audio.muted;
      mute.classList.toggle("active", audio.muted);
    });

    solo.addEventListener("click", () => {
      const activating = !solo.classList.contains("active");
      stemPlayers.forEach((player) => {
        player.soloBtn.classList.remove("active");
        player.audio.muted = false;
      });
      if (activating) {
        solo.classList.add("active");
        stemPlayers.forEach((player) => {
          if (player.name !== name) {
            player.audio.muted = true;
          }
        });
      }
    });

    row.append(label, audio, volume, mute, solo, download);
    stemControls.appendChild(row);
    stemPlayers.push({ name, audio, volume, muteBtn: mute, soloBtn: solo });
  });
}

function playAllStems() {
  if (!stemPlayers.length) return;
  const startAt = 0;
  stemPlayers.forEach(({ audio }) => {
    audio.currentTime = startAt;
    audio.play().catch(() => {});
  });
}

function stopAllStems() {
  stemPlayers.forEach(({ audio }) => {
    audio.pause();
    audio.currentTime = 0;
  });
}

stemsPlayAll.addEventListener("click", playAllStems);
stemsStopAll.addEventListener("click", stopAllStems);

function resetViews() {
  cachedNoteSequence = null;
  cachedJobId = null;
  cachedStems = [];
  cachedFullNoteSequence = null;
  cachedStemNoteEvents = null;
  defaultTab = "stems";
  clearStemPlayers();
  clearRollPartControls();
  stemsUnavailable.classList.add("hidden");
  stemsError.classList.add("hidden");
}

function switchTab(tabId) {
  viewTabs.forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  Object.entries(tabPanels).forEach(([id, panel]) => {
    panel.classList.toggle("hidden", id !== tabId);
  });
  playerWrap.classList.toggle("hidden", tabId === "stems");
}

function configureResultTabs({ jobId, stems, stemsSeparated, stemsErrorMessage }) {
  cachedJobId = jobId;
  const playbackStems = stems || [];
  const separatedStems = stemsSeparated?.length ? stemsSeparated : playbackStems;
  cachedStems = separatedStems;

  const stemsTab = document.querySelector('.view-tab[data-tab="stems"]');

  if (separatedStems.length) {
    stemsTab.disabled = false;
    buildStemControls(jobId, separatedStems);
    defaultTab = "stems";
  } else {
    stemsTab.disabled = true;
    stemsUnavailable.classList.remove("hidden");
    if (stemsErrorMessage) {
      stemsError.textContent = stemsErrorMessage;
      stemsError.classList.remove("hidden");
    }
    defaultTab = "piano-roll";
  }

  switchTab(defaultTab);
}

async function loadMidiPlayer(midiB64, playback = {}) {
  if (midiObjectUrl) {
    URL.revokeObjectURL(midiObjectUrl);
    midiObjectUrl = null;
  }

  playerSection.classList.remove("hidden");
  playerStatus.textContent = "Loading piano sound…";
  playerStatus.classList.remove("hidden");

  let noteSequence;
  const stemNoteEvents = playback.stemNoteEvents;
  cachedStemNoteEvents =
    stemNoteEvents && Object.keys(stemNoteEvents).length > 0 ? stemNoteEvents : null;
  cachedPlaybackMeta = {
    bpm: playback.bpm ?? 120,
    timeSig: playback.timeSig ?? "4/4",
  };

  if (cachedStemNoteEvents) {
    noteSequence = buildNoteSequenceFromStemEvents(
      cachedStemNoteEvents,
      cachedPlaybackMeta.bpm,
      cachedPlaybackMeta.timeSig,
    );
  } else {
    midiObjectUrl = midiB64ToObjectUrl(midiB64);
    noteSequence = await core.urlToNoteSequence(midiObjectUrl);
  }

  noteSequence = normalizeToFixedStemInstruments(noteSequence);
  cachedFullNoteSequence = cloneNoteSequence(noteSequence);
  cachedNoteSequence = noteSequence;
  midiPlayer.noteSequence = noteSequence;

  let transcribedStems = listTranscribedStems(
    cachedStemNoteEvents,
    playback.transcribedStems,
  );
  if (!transcribedStems.length) {
    transcribedStems = inferStemsFromSequence(cachedFullNoteSequence);
  }
  buildRollPartControls(transcribedStems);

  playerStatus.classList.add("hidden");
}

viewTabs.forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    switchTab(btn.dataset.tab);
  });
});

fetch("/api/config")
  .then((r) => r.json())
  .then((cfg) => {
    const label = document.getElementById("max-duration-label");
    if (label && cfg.max_duration_sec) {
      const maxText = formatMaxDuration(cfg.max_duration_sec);
      label.textContent = `Audio file (demo max ${maxText})`;
    }
  })
  .catch(() => {});

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const fileInput = document.getElementById("audio-file");
  if (!fileInput.files.length) return;

  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("genre", document.getElementById("genre").value);

  const title = document.getElementById("title").value.trim();
  if (title) fd.append("title", title);

  const bpm = document.getElementById("bpm").value.trim();
  if (bpm) fd.append("bpm", bpm);

  const timeSig = document.getElementById("time-sig").value.trim();
  if (timeSig) fd.append("time_signature", timeSig);

  submitBtn.disabled = true;
  statusEl.classList.remove("hidden");
  resultsEl.classList.add("hidden");
  playerSection.classList.add("hidden");
  resetViews();
  statusText.textContent = "Processing…";
  statusDetail.textContent = "Separating stems, transcribing each part, assembling score…";

  try {
    const resp = await fetch("/api/transcribe", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || "Transcription failed");
    }

    statusText.textContent = "Done.";
    statusDetail.textContent = "";

    const info = data.info;
    const stemLine = data.stems?.length
      ? `<dt>Stems separated</dt><dd>${data.stems.map((s) => STEM_LABELS[s] || s).join(", ")}</dd>`
      : "";
    const transcribedLine = info.stems_transcribed?.length
      ? `<dt>Parts transcribed</dt><dd>${info.stems_transcribed.map((s) => STEM_LABELS[s] || s).join(", ")}</dd>`
      : "";
    const skippedLine = info.stems_skipped_silent?.length
      ? `<dt>Parts skipped (silent)</dt><dd>${info.stems_skipped_silent.map((s) => STEM_LABELS[s] || s).join(", ")}</dd>`
      : "";
    const vocalOnsetLine =
      info.stem_content_onsets?.vocals != null
        ? `<dt>Vocal entry</dt><dd>${info.stem_content_onsets.vocals.toFixed(2)}s (ghost notes before this are removed)</dd>`
        : "";
    infoEl.innerHTML = `
      <dl>
        <dt>Genre</dt><dd>${info.genre}</dd>
        <dt>Tempo</dt><dd>${info.bpm.toFixed(1)} BPM</dd>
        <dt>Key</dt><dd>${info.key || "—"}</dd>
        ${stemLine}
        ${transcribedLine}
        ${skippedLine}
        ${vocalOnsetLine}
        <dt>Notes</dt><dd>${Object.entries(info.n_notes).map(([k, v]) => `${STEM_LABELS[k] || k}: ${v}`).join(", ")}</dd>
      </dl>`;

    resultsEl.classList.remove("hidden");
    configureResultTabs({
      jobId: data.job_id,
      stems: data.stems,
      stemsSeparated: data.stems_separated,
      stemsErrorMessage: data.stems_error,
    });
    await loadMidiPlayer(data.midi_b64, {
      stemNoteEvents: info.stem_note_events,
      bpm: info.bpm,
      timeSig: info.time_signature,
      transcribedStems: info.stems_transcribed,
    });
  } catch (err) {
    statusText.textContent = "Error";
    statusDetail.textContent = err.message;
  } finally {
    submitBtn.disabled = false;
  }
});
