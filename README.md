---
title: Score Transcriber Demo
emoji: 🎼
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Score Transcriber — Demo

Upload a short audio clip, preview **Demucs stem separation**, and play back a **multi-part piano roll** in the browser.

**Demo limits:** max **30 seconds**, **pop / classical** presets, in-browser preview only (no score export).

## Try it

1. Open the **App** tab above.
2. Upload wav/mp3/m4a (≤30s).
3. Choose pop or classical → **Transcribe**.
4. **Stems** — listen to or download each separated track. **Piano roll** — mute/solo transcribed parts.

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export DEMO_MAX_DURATION_SEC=30
uvicorn api.main:app --reload --port 7860
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860).

## Stack

Python · FastAPI · Demucs · Basic Pitch · pYIN · Magenta (browser piano roll)

This is a **limited public demo**. The full product adds more genres, advanced tuning, MIDI/PDF export, and longer audio — hosted separately.
