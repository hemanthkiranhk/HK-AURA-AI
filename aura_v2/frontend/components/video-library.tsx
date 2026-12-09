
"use client";

import { useEffect, useState } from "react";
import {
  Database,
  RefreshCw,
  Video,
  AlertCircle,
  Upload,
} from "lucide-react";

import { AURA_CONFIG } from "../lib/config";
import { uploadAuraVideo } from "../lib/upload";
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
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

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
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Backend unavailable."
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleUpload(
    event: React.ChangeEvent<HTMLInputElement>
  ) {
    const files = Array.from(event.target.files || []);

    if (!files.length) return;

    setError("");
    setMessage("");
    setUploading(true);

    try {
      for (const file of files) {
        if (file.size > 200 * 1024 * 1024) {
          throw new Error(
            `${file.name} exceeds the 200 MB limit.`
          );
        }

        await uploadAuraVideo(file);
      }

      setMessage(`${files.length} video(s) uploaded successfully.`);
      await loadVideos();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Video upload failed."
      );
    } finally {
      setUploading(false);
      event.target.value = "";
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
            Upload and process your authorized video footage.
          </p>
        </div>

        <button
          onClick={loadVideos}
          disabled={loading}
          className="border rounded-lg p-2"
          aria-label="Refresh video library"
        >
          <RefreshCw size={17} />
        </button>
      </div>

      <div className="mt-5 border border-dashed rounded-xl p-5 text-center">
        <Upload size={30} className="mx-auto mb-3" />

        <h4 className="font-semibold">
          Upload videos to AURA AI
        </h4>

        <p className="aura-muted text-xs mt-2">
          MP4, MOV and AVI · Maximum 200 MB per video
        </p>

        <label className="inline-block mt-4">
          <span className="inline-flex items-center gap-2 rounded-lg px-5 py-3 bg-purple-600 text-white cursor-pointer">
            <Upload size={17} />
            {uploading ? "Uploading..." : "Choose Videos"}
          </span>

          <input
            type="file"
            accept=".mp4,.mov,.avi,video/mp4,video/quicktime,video/x-msvideo"
            multiple
            disabled={uploading}
            onChange={handleUpload}
            className="hidden"
          />
        </label>
      </div>

      {uploading && (
        <p className="text-sm mt-4">
          Uploading videos. Please wait...
        </p>
      )}

      {message && (
        <p className="text-green-400 text-sm mt-4">
          {message}
        </p>
      )}

      {error && (
        <p role="alert" className="text-red-400 mt-4 text-sm">
          <AlertCircle size={15} className="inline mr-2" />
          {error}
        </p>
      )}

      {loading && (
        <p className="aura-muted mt-5">Loading videos...</p>
      )}

      {!loading && videos.length === 0 && (
        <p className="aura-muted mt-5 text-sm">
          No videos uploaded yet.
        </p>
      )}

      {videos.map((video) => (
        <div
          key={video.video_id}
          className="mt-5 border rounded-xl p-4"
        >
          <div className="flex items-center gap-3 mb-4">
            <Video size={21} color="#a995ff" />

            <div className="min-w-0 flex-1">
              <strong className="text-sm break-words">
                {video.filename}
              </strong>

              <p className="aura-muted text-xs mt-1">
                {(video.size_bytes / (1024 * 1024)).toFixed(1)}
                {" MB · "}
                {video.status}
              </p>
            </div>
          </div>

          <VideoProcessor videoId={video.video_id} />
        </div>
      ))}
    </section>
  );
}
