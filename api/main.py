"""FastAPI server for the Score Transcriber demo."""

import base64
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pipeline.runner import transcribe_mixed
from pipeline.config import get_max_duration_sec, STEM_NAMES
from pipeline.separate import separate_stems, filter_active_stems

APP_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = APP_DIR / "web"
OUTPUT_DIR = APP_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DEMO_GENRES = frozenset({"pop", "classical"})

# Demo UI genre -> internal routing (pop keeps the former jazz pipeline).
DEMO_PIPELINE_GENRE = {"pop": "jazz"}

app = FastAPI(title="Score Transcriber Demo", version="2.0-demo")

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
async def root():
    index = WEB_DIR / "index.html"
    if index.exists():
        return FileResponse(
            index,
            headers={"Cache-Control": "no-cache, must-revalidate"},
        )
    return JSONResponse({"message": "Score Transcriber Demo. POST /api/transcribe"})


def _apply_demo_limits(genre_val):
    if genre_val not in DEMO_GENRES:
        genre_val = "pop"
    return genre_val


def _pipeline_genre(genre_val: str) -> str:
    return DEMO_PIPELINE_GENRE.get(genre_val, genre_val)


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    title: str = Form(""),
    genre: str = Form("pop"),
    bpm: str = Form(""),
    time_signature: str = Form(""),
):
    suffix = Path(file.filename or "upload.wav").suffix or ".wav"
    job_id = uuid.uuid4().hex[:12]
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    input_path = job_dir / f"input{suffix}"
    out_base = str(job_dir / "score")

    genre_val = _apply_demo_limits(genre.strip().lower() or "pop")
    pipeline_genre = _pipeline_genre(genre_val)

    try:
        with open(input_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        bpm_val = float(bpm) if bpm.strip() else None

        stems_error = None
        stem_paths_dict = None
        try:
            stem_dir = job_dir / "stems"
            stem_paths_dict = separate_stems(
                str(input_path),
                out_dir=stem_dir,
                stereo=True,
            )
        except Exception as e:
            stems_error = str(e)

        if not stem_paths_dict:
            raise ValueError(stems_error or "Stem separation failed.")

        _score, info, paths = transcribe_mixed(
            str(input_path),
            title=title or Path(file.filename or "Transcription").stem,
            out_base=out_base,
            genre=pipeline_genre,
            bpm=bpm_val,
            time_signature=time_signature.strip() or None,
            pre_separated_stems=stem_paths_dict,
        )

        transcribed = info.get("stems_transcribed") or []
        if transcribed:
            stems_available = transcribed
        else:
            active = filter_active_stems(stem_paths_dict)
            stems_available = [name for name in STEM_NAMES if name in active]

        stems_separated = [name for name in STEM_NAMES if name in stem_paths_dict]
    except ValueError as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(e))

    midi_path = paths.get("midi")
    if not midi_path or not Path(midi_path).exists():
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail="Score generation failed")

    midi_b64 = base64.b64encode(Path(midi_path).read_bytes()).decode("ascii")
    info["genre"] = genre_val

    return JSONResponse({
        "job_id": job_id,
        "info": info,
        "midi_b64": midi_b64,
        "stems": stems_available,
        "stems_separated": stems_separated,
        "stems_error": stems_error,
    })


@app.get("/api/jobs/{job_id}/stem/{stem_name}")
async def stream_stem(job_id: str, stem_name: str, download: bool = Query(False)):
    """Stream or download a separated Demucs stem WAV."""
    if stem_name not in STEM_NAMES:
        raise HTTPException(status_code=404, detail="Unknown stem")
    path = OUTPUT_DIR / job_id / "stems" / f"{stem_name}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Stem not found")
    return FileResponse(
        path,
        media_type="audio/wav",
        filename=f"{stem_name}.wav" if download else None,
    )


@app.get("/api/config")
async def config():
    return {"max_duration_sec": get_max_duration_sec()}
