---
title: Score Transcriber Demo
emoji: 🎼
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Separate stems with Demucs and preview a multi-part piano roll
tags:
  - music
  - audio
  - transcription
  - demucs
  - basic-pitch
---

# Score Transcriber — Demo

Upload a short audio clip, preview **Demucs stem separation**, and play back a **multi-part piano roll** in the browser.

**Demo limits:** max **30 seconds**, **pop / classical** presets, in-browser preview only (no score export).

## Deploy on Hugging Face Spaces

This repo is ready for the **Docker** SDK (see `Dockerfile`).

1. Sign in at [huggingface.co](https://huggingface.co).
2. **Create Space** → SDK: **Docker** → name e.g. `polyphonic-music-transcriber-demo`.
3. **Settings → Repository** → link `e-stella/polyphonic-music-transcriber-demo` on GitHub (or push this repo to the Space git remote).
4. Under **Settings → Hardware**, pick **CPU upgrade** (16 GB RAM recommended). Demucs + PyTorch often runs out of memory on the free 2 GB tier.
5. Wait for the Docker build (first run can take several minutes). Open the Space **App** tab.

`DEMO_MAX_DURATION_SEC=30` is set in the Dockerfile. The app listens on port **7860**.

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
