"""FastAPI server — demo export overlay (limits surface area when demo mode is on)."""

import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pipeline.runner import transcribe_mixed
from pipeline.config import get_max_duration_sec, is_demo_mode
from pipeline.genre_router import (
    resolve_transcription_route,
)

APP_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = APP_DIR / "web"
OUTPUT_DIR = APP_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DEMO_GENRES = frozenset({"jazz", "classical"})

app = FastAPI(title="Score Transcriber Demo", version="2.0-demo")

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
async def root():
    index = WEB_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return JSONResponse({"message": "Score Transcriber Demo. POST /api/transcribe"})


def _apply_demo_limits(genre_val, ensemble_val, piano):
    """Force safe demo pathway: full-mix Basic Pitch only."""
    if genre_val not in DEMO_GENRES:
        genre_val = "jazz"
    return genre_val, "multiple", False


def _build_demo_genre_routes() -> dict:
    routes = {}
    for genre in sorted(DEMO_GENRES):
        route = resolve_transcription_route(genre=genre, ensemble="multiple")
        routes[f"{genre}:multiple"] = {
            "pathway": route.pathway,
            "description": route.description,
        }
    return routes


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    title: str = Form(""),
    genre: str = Form("jazz"),
    ensemble: str = Form("multiple"),
    bpm: str = Form(""),
    time_signature: str = Form(""),
):
    suffix = Path(file.filename or "upload.wav").suffix or ".wav"
    job_id = uuid.uuid4().hex[:12]
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    input_path = job_dir / f"input{suffix}"
    out_base = str(job_dir / "score")

    genre_val = genre.strip().lower() or "jazz"
    ensemble_val = ensemble.strip().lower() or "multiple"
    genre_val, ensemble_val, piano = _apply_demo_limits(genre_val, ensemble_val, False)

    try:
        with open(input_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        bpm_val = float(bpm) if bpm.strip() else None

        _score, info, paths = transcribe_mixed(
            str(input_path),
            title=title or Path(file.filename or "Transcription").stem,
            out_base=out_base,
            genre=genre_val,
            ensemble=ensemble_val,
            bpm=bpm_val,
            time_signature=time_signature.strip() or None,
            piano_mode=piano,
        )
    except ValueError as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(e))

    return JSONResponse({
        "job_id": job_id,
        "info": info,
        "midi_url": f"/api/download/{job_id}/midi",
        "musicxml_url": f"/api/download/{job_id}/musicxml",
    })


@app.get("/api/download/{job_id}/midi")
async def download_midi(job_id: str):
    path = OUTPUT_DIR / job_id / "score.mid"
    if not path.exists():
        raise HTTPException(status_code=404, detail="MIDI not found")
    return FileResponse(path, media_type="audio/midi", filename="transcription.mid")


@app.get("/api/download/{job_id}/musicxml")
async def download_musicxml(job_id: str):
    path = OUTPUT_DIR / job_id / "score.musicxml"
    if not path.exists():
        raise HTTPException(status_code=404, detail="MusicXML not found")
    return FileResponse(path, media_type="application/xml", filename="transcription.musicxml")


@app.get("/api/config")
async def config():
    return {
        "max_duration_sec": get_max_duration_sec(),
        "demo_mode": is_demo_mode(),
        "genres": sorted(DEMO_GENRES),
        "genre_routes": _build_demo_genre_routes(),
    }
