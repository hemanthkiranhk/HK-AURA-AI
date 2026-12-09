
from pathlib import Path
import json
import cv2

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
FRAME_DIR = STORAGE_DIR / "frames"

SAMPLE_INTERVAL_SECONDS = 2
MAX_FRAMES_PER_VIDEO = 300


def index_video(video_id: str, video_path: str) -> dict:
    """
    Prepare an authorized video for visual search.
    Samples frames and records timestamps and basic visual metadata.
    Does not identify people or infer personal attributes.
    """

    source = Path(video_path).resolve()

    if not source.is_file():
        raise FileNotFoundError("Video file was not found.")

    output_dir = (FRAME_DIR / video_id).resolve()

    if not output_dir.is_relative_to(FRAME_DIR.resolve()):
        raise ValueError("Invalid video identifier.")

    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source))

    if not capture.isOpened():
        raise ValueError("Could not open this video.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or total_frames <= 0:
        capture.release()
        raise ValueError("Video metadata is invalid.")

    duration = total_frames / fps
    frame_step = max(1, int(fps * SAMPLE_INTERVAL_SECONDS))

    records = []
    frame_number = 0
    saved_count = 0

    try:
        while saved_count < MAX_FRAMES_PER_VIDEO:
            success, frame = capture.read()

            if not success:
                break

            if frame_number % frame_step == 0:
                timestamp = frame_number / fps

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                brightness = float(gray.mean())
                contrast = float(gray.std())

                filename = f"frame_{saved_count:04d}.jpg"
                frame_path = output_dir / filename

                saved = cv2.imwrite(
                    str(frame_path),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 85]
                )

                if saved:
                    records.append({
                        "frame_number": frame_number,
                        "timestamp_seconds": round(timestamp, 2),
                        "image_file": filename,
                        "brightness": round(brightness, 2),
                        "contrast": round(contrast, 2)
                    })

                    saved_count += 1

            frame_number += 1

    finally:
        capture.release()

    result = {
        "video_id": video_id,
        "status": "indexed",
        "duration_seconds": round(duration, 2),
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "sampled_frames": len(records),
        "sample_interval_seconds": SAMPLE_INTERVAL_SECONDS,
        "frames": records
    }

    metadata_path = output_dir / "index.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    return result
  
