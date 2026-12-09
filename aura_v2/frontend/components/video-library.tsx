
"use client";

import { useEffect, useState } from "react";
import { Database, RefreshCw, Video, AlertCircle } from "lucide-react";
import { AURA_CONFIG } from "../lib/config";
import VideoProcessor from "./video-processor";

interface AuraVideo {
  video_id: string;
  filename: string;
  size_bytes: number;
  status: string;
  uploaded_at: string;
}

interface VideoLibraryResponse {
  videos: AuraVideo[];
  count: number;
}

export default function VideoLibrary() {
  const [videos, setVideos] = useState<AuraVideo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadVideos() {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(
        `${AURA_CONFIG.API_BASE_URL}/videos`,
        { cache: "no-store" }
      );

      if (!response.ok) {
        throw new Error("Could not load video library.");
      }

      const data =
        (await response.json()) as VideoLibraryResponse;

      setVideos(data.videos || []);
    } catch {
      setError("Backend unavailable. Check server connection.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadVideos();
  }, []);

  return (
    <section className="aura-card">
      <div className="flex items-center justify-between gap-3">
        <div>
          <h3 className="text-lg font-semibold">
            <Database size={19} className="inline mr-2" />
            Video Library
          </h3>
          <p className="aura-muted text-xs mt-2">
            Uploaded footage registered by AURA AI.
          </p>
        </div>

        <button
          onClick={loadVideos}
          disabled={loading}
          aria-label="Refresh video library"
          className="border rounded-lg p-2"
        >
          <RefreshCw size={17} />
        </button>
      </div>

      {loading && <p className="aura-muted mt-5">Loading...</p>}

      {error && (
        <p role="alert" className="text-red-400 mt-5 text-sm">
          <AlertCircle size={15} className="inline mr-2" />
          {error}
        </p>
      )}

      {!loading && !error && videos.length === 0 && (
        <p className="aura-muted mt-5 text-sm">
          No videos uploaded yet.
        </p>
      )}

      {!loading && !error && videos.map((video) => (
        <div key={video.video_id} className="mt-5 border rounded-xl p-4">
          <div className="flex items-center gap-3 mb-4">
            <Video size={21} color="#a995ff" />
            <div className="min-w-0 flex-1">
              <strong className="text-sm break-words">
                {video.filename}
              </strong>
              <p className="aura-muted text-xs mt-1">
                {(video.size_bytes / (1024 * 1024)).toFixed(1)} MB
                {" · "}{video.status}
              </p>
            </div>
          </div>

          <VideoProcessor videoId={video.video_id} />
        </div>
      ))}
    </section>
  );
}
