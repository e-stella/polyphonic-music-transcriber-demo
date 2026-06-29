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

Upload a short audio clip and **view + play back the transcribed MIDI** in your browser (piano roll, like Basic Pitch).

**Demo limits:** max **30 seconds**, **jazz / classical** full-mix transcription (Basic Pitch).  
Full product — multi-part band scores, more genres, longer audio — coming soon.

## Try it

1. Open the **App** tab above.
2. Upload wav/mp3/m4a (≤30s).
3. Choose jazz or classical → **Transcribe**.
4. Play the transcription and switch tabs to compare **Piano roll**, **Staff (Magenta)**, and **Sheet (OSMD)**.

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export DEMO_MAX_DURATION_SEC=30
uvicorn api.main:app --reload --port 7860
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860).

## Stack

Python · FastAPI · Basic Pitch · music21

This is a **limited public demo**. The production pipeline adds stem separation, genre routing, and rhythm inference — not all features are exposed here.
