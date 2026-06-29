const form = document.getElementById("upload-form");
const statusEl = document.getElementById("status");
const statusText = document.getElementById("status-text");
const statusDetail = document.getElementById("status-detail");
const resultsEl = document.getElementById("results");
const infoEl = document.getElementById("info");
const submitBtn = document.getElementById("submit-btn");
const midiLink = document.getElementById("midi-link");
const xmlLink = document.getElementById("xml-link");
const previewBtn = document.getElementById("preview-btn");
const osmdContainer = document.getElementById("osmd-container");

let lastMusicXmlUrl = null;

function formatMaxDuration(sec) {
  if (sec >= 60 && sec % 60 === 0) return `${sec / 60} min`;
  if (sec >= 60) return `${(sec / 60).toFixed(1)} min`;
  return `${sec}s`;
}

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
  osmdContainer.classList.add("hidden");
  statusText.textContent = "Processing…";
  statusDetail.textContent = "Running Basic Pitch on full mix…";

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

    midiLink.href = data.midi_url;
    xmlLink.href = data.musicxml_url;
    lastMusicXmlUrl = data.musicxml_url;

    resultsEl.classList.remove("hidden");
  } catch (err) {
    statusText.textContent = "Error";
    statusDetail.textContent = err.message;
  } finally {
    submitBtn.disabled = false;
  }
});

previewBtn.addEventListener("click", async () => {
  if (!lastMusicXmlUrl) return;

  osmdContainer.classList.remove("hidden");
  osmdContainer.innerHTML = "";

  const resp = await fetch(lastMusicXmlUrl);
  const xml = await resp.text();

  const osmd = new opensheetmusicdisplay.OpenSheetMusicDisplay(osmdContainer, {
    autoResize: true,
    drawTitle: true,
  });
  await osmd.load(xml);
  osmd.render();
});
