"use client";

import { useEffect, useState } from "react";
import { Database, RefreshCw, Video, AlertCircle } from "lucide-react";
import { AURA_CONFIG } from "../lib/config";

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
        throw new Error("Could not load the video library.");
      }

      const data =
        (await response.json()) as VideoLibraryResponse;

      setVideos(data.videos || []);
    } catch {
      setError("Backend unavailable. Check the server connection.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadVideos();
  }, []);

  return (
    <section className="aura-card">
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
        }}
      >
        <div>
          <h3 style={{ fontSize: 19 }}>
            <Database
              size={19}
              style={{ display: "inline", marginRight: 9 }}
            />
            Video Library
          </h3>
          <p className="aura-muted" style={{ fontSize: 12, marginTop: 8 }}>
            Uploaded footage registered by AURA AI.
          </p>
        </div>

        <button
          onClick={loadVideos}
          disabled={loading}
          aria-label="Refresh video library"
          style={{
            background: "transparent",
            color: "white",
            border: "1px solid var(--border)",
            borderRadius: 9,
            padding: 10,
          }}
        >
          <RefreshCw size={17} />
        </button>
      </div>

      {loading && (
        <p className="aura-muted" style={{ marginTop: 22 }}>
          Loading video library...
        </p>
      )}

      {error && (
        <p style={{ color: "#ff9b9b", marginTop: 22, fontSize: 13 }}>
          <AlertCircle
            size={15}
            style={{ display: "inline", marginRight: 7 }}
          />
          {error}
        </p>
      )}

      {!loading && !error && videos.length === 0 && (
        <p className="aura-muted" style={{ marginTop: 22, fontSize: 13 }}>
          No videos uploaded yet.
        </p>
      )}

      {!loading && !error && videos.length > 0 && (
        <div style={{ marginTop: 20 }}>
          <p className="aura-muted" style={{ fontSize: 12, marginBottom: 12 }}>
            {videos.length} video(s) registered
          </p>

          {videos.map((video) => (
            <div
              key={video.video_id}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 12,
                padding: 14,
                marginBottom: 9,
                border: "1px solid var(--border)",
                borderRadius: 10,
              }}
            >
              <Video size={21} color="#a995ff" />

              <div style={{ flex: 1, minWidth: 0 }}>
                <strong
                  style={{
                    display: "block",
                    fontSize: 13,
                    overflowWrap: "anywhere",
                  }}
                >
                  {video.filename}
                </strong>

                <p className="aura-muted" style={{ fontSize: 11, marginTop: 6 }}>
                  {(video.size_bytes / (1024 * 1024)).toFixed(1)} MB
                  {" · "}
                  {video.status}
                </p>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
