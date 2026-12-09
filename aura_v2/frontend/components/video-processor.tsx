
"use client";

import { useState } from "react";
import {
  processVideo,
  type VideoProcessingResult,
} from "../lib/processing";

interface VideoProcessorProps {
  videoId: string;
}

export default function VideoProcessor({
  videoId,
}: VideoProcessorProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] =
    useState<VideoProcessingResult | null>(null);

  async function handleProcess() {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const data = await processVideo(videoId);
      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to process this video."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="aura-card space-y-4">
      <div>
        <h3 className="text-lg font-semibold">
          Video Processing
        </h3>
        <p className="aura-muted text-sm">
          Sample frames and record video timestamps.
        </p>
      </div>

      <button
        type="button"
        onClick={handleProcess}
        disabled={loading || !videoId}
        className="rounded-lg bg-blue-600 px-4 py-2 text-white disabled:opacity-50"
      >
        {loading ? "Processing..." : "Process Video"}
      </button>

      {error && (
        <p role="alert" className="text-sm text-red-400">
          {error}
        </p>
      )}

      {result && (
        <div className="space-y-2 text-sm">
          <p className="font-medium text-green-400">
            Indexing completed
          </p>
          <p>Duration: {result.duration_seconds} seconds</p>
          <p>Resolution: {result.width} × {result.height}</p>
          <p>Total frames: {result.total_frames}</p>
          <p>Sampled frames: {result.sampled_frames}</p>
          <p>Sampling interval: {result.sample_interval_seconds} seconds</p>
        </div>
      )}
    </section>
  );
}
