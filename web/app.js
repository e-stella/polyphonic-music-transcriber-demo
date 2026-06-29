const form = document.getElementById("upload-form");
const statusEl = document.getElementById("status");
const statusText = document.getElementById("status-text");
const statusDetail = document.getElementById("status-detail");
const resultsEl = document.getElementById("results");
const infoEl = document.getElementById("info");
const submitBtn = document.getElementById("submit-btn");
const playerSection = document.getElementById("player-section");
const playerStatus = document.getElementById("player-status");
const midiPlayer = document.getElementById("midi-player");
const staffContainer = document.getElementById("staff-container");
const osmdContainer = document.getElementById("osmd-container");
const osmdUnavailable = document.getElementById("osmd-unavailable");
const viewTabs = document.querySelectorAll(".view-tab");
const tabPanels = {
  "piano-roll": document.getElementById("tab-piano-roll"),
  staff: document.getElementById("tab-staff"),
  osmd: document.getElementById("tab-osmd"),
};

let midiObjectUrl = null;
let cachedMusicXml = null;
let cachedNoteSequence = null;
let osmdRendered = false;
let staffRendered = false;
let staffVisualizerInstance = null;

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

function resetViews() {
  cachedMusicXml = null;
  cachedNoteSequence = null;
  osmdRendered = false;
  staffRendered = false;
  osmdContainer.innerHTML = "";
  osmdContainer.classList.add("hidden");
  osmdUnavailable.classList.add("hidden");
  staffVisualizerInstance = null;
  staffContainer.innerHTML = "";
  switchTab("piano-roll");
}

async function renderStaff() {
  if (staffRendered || !cachedNoteSequence) return;

  // StaffSVGVisualizer draws into a hidden (0-size) panel unless we wait for layout.
  await new Promise((resolve) => requestAnimationFrame(resolve));

  staffContainer.innerHTML = "";

  let sequenceForStaff = cachedNoteSequence;
  try {
    sequenceForStaff = core.sequences.quantizeNoteSequence(
      core.sequences.clone(cachedNoteSequence),
      4,
    );
  } catch {
    // Some MIDI files have tempo/time-sig changes; staff can still render unquantized.
  }

  staffVisualizerInstance = new core.StaffSVGVisualizer(sequenceForStaff, staffContainer, {
    noteHeight: 8,
    pixelsPerTimeStep: 0,
    noteRGB: "0, 0, 0",
    activeNoteRGB: "60, 120, 255",
  });
  staffRendered = true;
}

async function renderOsmd(musicxml) {
  osmdUnavailable.classList.add("hidden");
  osmdContainer.classList.remove("hidden");
  osmdContainer.innerHTML = "";

  try {
    const osmd = new opensheetmusicdisplay.OpenSheetMusicDisplay(osmdContainer, {
      autoResize: true,
      drawTitle: true,
    });
    await osmd.load(musicxml);
    osmd.render();
    osmdRendered = true;
  } catch {
    osmdContainer.classList.add("hidden");
    osmdUnavailable.textContent = "Could not render MusicXML for this transcription.";
    osmdUnavailable.classList.remove("hidden");
  }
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

  if (tabId === "staff" && !staffRendered) {
    renderStaff();
  }

  if (tabId === "osmd") {
    if (!cachedMusicXml) {
      osmdContainer.classList.add("hidden");
      osmdUnavailable.textContent = "MusicXML export unavailable for this transcription.";
      osmdUnavailable.classList.remove("hidden");
      return;
    }
    if (!osmdRendered) {
      renderOsmd(cachedMusicXml);
    }
  }
}

async function loadMidiPlayer(midiB64, musicxml) {
  if (midiObjectUrl) {
    URL.revokeObjectURL(midiObjectUrl);
    midiObjectUrl = null;
  }

  resetViews();
  cachedMusicXml = musicxml || null;

  if (!cachedMusicXml) {
    const osmdTab = document.querySelector('.view-tab[data-tab="osmd"]');
    osmdTab.disabled = true;
    if (osmdTab.classList.contains("active")) {
      switchTab("piano-roll");
    }
  } else {
    document.querySelector('.view-tab[data-tab="osmd"]').disabled = false;
  }

  playerSection.classList.remove("hidden");
  playerStatus.textContent = "Loading piano sound…";
  playerStatus.classList.remove("hidden");

  midiObjectUrl = midiB64ToObjectUrl(midiB64);
  const noteSequence = await core.urlToNoteSequence(midiObjectUrl);
  cachedNoteSequence = noteSequence;
  midiPlayer.noteSequence = noteSequence;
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
  fd.append("ensemble", "multiple");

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
  statusText.textContent = "Processing…";
  statusDetail.textContent = "Transcribing audio…";

  try {
    const resp = await fetch("/api/transcribe", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || "Transcription failed");
    }

    statusText.textContent = "Done.";
    statusDetail.textContent = "";

    const info = data.info;
    infoEl.innerHTML = `
      <dl>
        <dt>Genre</dt><dd>${info.genre}</dd>
        <dt>Tempo</dt><dd>${info.bpm.toFixed(1)} BPM</dd>
        <dt>Key</dt><dd>${info.key || "—"}</dd>
        <dt>Notes</dt><dd>${Object.entries(info.n_notes).map(([k, v]) => `${k}: ${v}`).join(", ")}</dd>
      </dl>`;

    resultsEl.classList.remove("hidden");
    await loadMidiPlayer(data.midi_b64, data.musicxml);
  } catch (err) {
    statusText.textContent = "Error";
    statusDetail.textContent = err.message;
  } finally {
    submitBtn.disabled = false;
  }
});
