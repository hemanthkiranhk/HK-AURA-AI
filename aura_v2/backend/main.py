from pathlib import Path
from uuid import uuid4
import os

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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

ALLOWED_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
}

app = FastAPI(
    title=APP_NAME,
    description="AURA AI visual intelligence API",
    version=VERSION,
)

# Local development only.
# Configure your actual frontend origin before deployment.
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

    original_name = Path(file.filename or "video").name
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

    except HTTPException:
        destination.unlink(missing_ok=True)
        raise

    except Exception:
        destination.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Video upload failed."
        )

    finally:
        await file.close()

    return {
        "video_id": video_id,
        "filename": original_name,
        "status": "uploaded",
        "size_bytes": total_size,
        "message": "Video received. Analysis is not yet enabled."
    }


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

    # Semantic video indexing will be connected later.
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
