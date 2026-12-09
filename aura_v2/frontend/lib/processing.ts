
import { AURA_CONFIG } from "./config";

export interface VideoProcessingResult {
  video_id: string;
  status: string;
  duration_seconds: number;
  fps: number;
  width: number;
  height: number;
  total_frames: number;
  sampled_frames: number;
  sample_interval_seconds: number;
  frames: Array<{
    frame_number: number;
    timestamp_seconds: number;
    image_file: string;
    brightness: number;
    contrast: number;
  }>;
}

export async function processVideo(
  videoId: string
): Promise<VideoProcessingResult> {
  if (!videoId.trim()) {
    throw new Error("Video ID is required.");
  }

  const response = await fetch(
    `${AURA_CONFIG.API_BASE_URL}/videos/${encodeURIComponent(videoId)}/process`,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
      },
    }
  );

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(
      body?.detail || `Video processing failed (${response.status}).`
    );
  }

  const body = await response.json();

  return body.result as VideoProcessingResult;
}
