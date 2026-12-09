
from pathlib import Path
import json
import re

BASE_DIR = Path(__file__).resolve().parent
FRAME_DIR = BASE_DIR / "storage" / "frames"


def normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", value.lower()).strip()


def search_indexed_frames(query: str, limit: int = 30) -> list:
    query = normalize_text(query)

    if not query:
        return []

    terms = set(query.split())
    results = []

    if not FRAME_DIR.exists():
        return results

    for index_file in FRAME_DIR.glob("*/index.json"):
        try:
            with index_file.open("r", encoding="utf-8") as file:
                data = json.load(file)

            video_id = data.get("video_id")

            for frame in data.get("frames", []):
                description = normalize_text(
                    frame.get("description", "")
                )

                matched_terms = terms.intersection(
                    set(description.split())
                )

                if not matched_terms:
                    continue

                score = len(matched_terms) / len(terms)

                results.append({
                    "video_id": video_id,
                    "timestamp_seconds": frame.get(
                        "timestamp_seconds", 0
                    ),
                    "frame_number": frame.get("frame_number"),
                    "image_file": frame.get("image_file"),
                    "description": description,
                    "confidence": round(score, 3),
                })

        except (OSError, ValueError, TypeError):
            continue

    results.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    return results[:max(1, min(limit, 100))]
  
