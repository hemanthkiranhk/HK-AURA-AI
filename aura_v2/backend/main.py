
from pathlib import Path
from uuid import uuid4
import os

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

from database import (
    save_video,
    list_videos,
    get_video,
    update_video_status,
)

from video_indexer import index_video


# ==========================================================
# HK HYPERTECH — AURA AI 10.0
# CENTRAL BACKEND SERVER
# ==========================================================

APP_NAME = "HK AURA AI"
VERSION = "10.0"

BASE_DIR = Path(__file__).resolve().parent
VIDEO_DIR = BASE_DIR / "storage" / "videos"

VIDEO_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 200 * 1024 * 1024

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi"}

app = FastAPI(
    title=APP_NAME,
    description="AURA AI Visual Intelligence API",
    version=VERSION,
)

allowed_origins = os.getenv(
    "AURA_ALLOWED_ORIGINS",
    "http://localhost:3000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ==========================================================
# DATA MODELS
# ==========================================================

class SearchRequest(BaseModel):
    query: str


# ==========================================================
# HEALTH CHECK
# ==========================================================

@app.get("/health")
async def health_check():
    return {
        "status": "online",
        "application": APP_NAME,
        "version": VERSION,
    }


# ==========================================================
# VIDEO UPLOAD
# ==========================================================

@app.post("/videos/upload")
async def upload_video(file: UploadFile = File(...)):

    original_name = Path(
        (file.filename or "video").replace("\\", "/")
    ).name

    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only MP4, MOV and AVI files are supported."
        )

    video_id = str(uuid4())
    destination = VIDEO_DIR / f"{video_id}{extension}"

    total_size = 0

    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Maximum upload size is 200 MB."
                    )

                output.write(chunk)

        save_video(
            video_id=video_id,
            filename=original_name,
            storage_path=destination,
            size_bytes=total_size,
        )

    except HTTPException:
        destination.unlink(missing_ok=True)
        raise

    except Exception:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Video upload or registry operation failed."
        )

    finally:
        await file.close()

    return {
        "video_id": video_id,
        "filename": original_name,
        "status": "uploaded",
        "size_bytes": total_size,
        "message": "Video saved in the AURA AI registry."
    }


# ==========================================================
# VIDEO LIBRARY
# ==========================================================

@app.get("/videos")
async def get_video_library():

    videos = list_videos()

    return {
        "videos": videos,
        "count": len(videos),
    }


@app.get("/videos/{video_id}")
async def get_video_details(video_id: str):

    video = get_video(video_id)

    if video is None:
        raise HTTPException(
            status_code=404,
            detail="Video not found."
        )

    return video


# ==========================================================
# VIDEO PROCESSING
# ==========================================================

@app.post("/videos/{video_id}/process")
async def process_uploaded_video(video_id: str):

    video = get_video(video_id)

    if video is None:
        raise HTTPException(
            status_code=404,
            detail="Video not found."
        )

    video_path = Path(video["storage_path"])

    if not video_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Stored video file is missing."
        )

    update_video_status(video_id, "processing")

    try:
        result = await run_in_threadpool(
            index_video,
            video_id,
            str(video_path),
        )

        update_video_status(video_id, "indexed")

        return {
            "message": "Video indexing completed.",
            "result": result,
        }

    except Exception:
        update_video_status(video_id, "failed")

        raise HTTPException(
            status_code=500,
            detail="Video indexing failed. Check the backend logs."
        )


# ==========================================================
# NATURAL LANGUAGE SEARCH
# ==========================================================

@app.post("/search")
async def search_videos(request: SearchRequest):

    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Search query cannot be empty."
        )

    # Semantic retrieval will be connected in a later step.
    return []


# ==========================================================
# ROOT
# ==========================================================

@app.get("/")
async def root():
    return {
        "application": APP_NAME,
        "version": VERSION,
        "message": "AURA AI backend is running.",
        "documentation": "/docs",
    }
        
