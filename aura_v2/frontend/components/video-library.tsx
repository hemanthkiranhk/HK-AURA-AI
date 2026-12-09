
"use client";

import { useEffect, useState, useRef } from "react";
import {
  Database,
  RefreshCw,
  Video,
  AlertCircle,
  Upload,
  FileVideo,
  CheckCircle2,
  CloudUpload,
  Loader2,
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
  const [dragging, setDragging] = useState(false);
  const [uploadCount, setUploadCount] = useState(0);
  const [completedCount, setCompletedCount] = useState(0);

  const inputRef = useRef<HTMLInputElement>(null);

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

  async function processFiles(files: FileList | File[]) {
    const selectedFiles = Array.from(files);

    if (!selectedFiles.length || uploading) return;

    setError("");
    setMessage("");
    setCompletedCount(0);
    setUploadCount(selectedFiles.length);
    setUploading(true);

    try {
      for (const file of selectedFiles) {
        const extension = file.name
          .split(".")
          .pop()
          ?.toLowerCase();

        if (!["mp4", "mov", "avi"].includes(extension || "")) {
          throw new Error(
            `${file.name}: Only MP4, MOV and AVI are supported.`
          );
        }

        if (file.size > 200 * 1024 * 1024) {
          throw new Error(
            `${file.name} exceeds the 200 MB limit.`
          );
        }

        await uploadAuraVideo(file);
        setCompletedCount((count) => count + 1);
      }

      setMessage(
        `${selectedFiles.length} video(s) uploaded successfully.`
      );

      await loadVideos();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Video upload failed. Please try again."
      );

      await loadVideos();
    } finally {
      setUploading(false);

      if (inputRef.current) {
        inputRef.current.value = "";
      }
    }
  }

  function handleFileChange(
    event: React.ChangeEvent<HTMLInputElement>
  ) {
    if (event.target.files) {
      processFiles(event.target.files);
    }
  }

  function handleDrop(event: React.DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);

    if (event.dataTransfer.files.length) {
      processFiles(event.dataTransfer.files);
    }
  }

  useEffect(() => {
    loadVideos();
  }, []);

  const progress =
    uploadCount > 0
      ? Math.round((completedCount / uploadCount) * 100)
      : 0;

  return (
    <section className="aura-card space-y-6">

      {/* HEADER */}
      <div className="flex items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-3">
            <div className="rounded-xl p-3 bg-purple-500/10 border border-purple-400/20">
              <Database size={21} color="#a995ff" />
            </div>

            <div>
              <h3 className="text-xl font-semibold">
                Video Library
              </h3>

              <p className="aura-muted text-sm mt-1">
                Manage and analyse your video collection.
              </p>
            </div>
          </div>
        </div>

        <button
          onClick={loadVideos}
          disabled={loading}
          className="border border-white/10 rounded-xl p-3 hover:bg-white/5"
          aria-label="Refresh video library"
        >
          <RefreshCw
            size={17}
            className={loading ? "animate-spin" : ""}
          />
        </button>
      </div>

      {/* UPLOAD PANEL */}
      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        className={`rounded-2xl border border-dashed p-7 sm:p-10 text-center transition-all ${
          dragging
            ? "border-purple-400 bg-purple-500/10"
            : "border-purple-400/25 bg-white/[0.02]"
        }`}
      >
        <div className="mx-auto mb-5 flex h-16 w-16 items-center justify-center rounded-2xl bg-purple-500/10 border border-purple-400/20">
          <CloudUpload size={32} color="#a995ff" />
        </div>

        <h4 className="text-xl font-semibold">
          Upload Your Footage
        </h4>

        <p className="aura-muted text-sm mt-2">
          Add authorized video footage to your AURA AI workspace.
        </p>

        <div className="mt-5 flex flex-wrap justify-center gap-2">
          {["MP4", "MOV", "AVI"].map((format) => (
            <span
              key={format}
              className="rounded-lg border border-white/10 bg-white/5 px-3 py-1 text-xs text-slate-300"
            >
              {format}
            </span>
          ))}

          <span className="rounded-lg border border-white/10 bg-white/5 px-3 py-1 text-xs text-slate-300">
            MAX 200 MB
          </span>
        </div>

        <button
          type="button"
          disabled={uploading}
          onClick={() => inputRef.current?.click()}
          className="mt-7 inline-flex items-center justify-center gap-3 rounded-xl px-7 py-3.5 font-semibold text-white disabled:opacity-50"
          style={{
            background:
              "linear-gradient(110deg, #7357e8, #477de9)",
            boxShadow: "0 8px 28px rgba(105, 83, 220, 0.22)",
          }}
        >
          {uploading ? (
            <Loader2 size={19} className="animate-spin" />
          ) : (
            <Upload size={19} />
          )}

          {uploading ? "Uploading..." : "Select Video Files"}
        </button>

        <input
          ref={inputRef}
          type="file"
          accept=".mp4,.mov,.avi,video/mp4,video/quicktime,video/x-msvideo"
          multiple
          disabled={uploading}
          onChange={handleFileChange}
          className="hidden"
        />

        <p className="aura-muted text-xs mt-4">
          Or drag and drop your files here.
        </p>
      </div>

      {/* UPLOAD PROGRESS */}
      {uploading && (
        <div className="rounded-xl border border-purple-400/20 bg-purple-500/5 p-4">
          <div className="flex items-center justify-between text-sm mb-3">
            <span className="flex items-center gap-2">
              <Loader2
                size={16}
                className="animate-spin text-purple-400"
              />
              Uploading videos...
            </span>

            <span className="text-purple-300">
              {completedCount}/{uploadCount} completed
            </span>
          </div>

          <div className="h-2 rounded-full bg-white/10 overflow-hidden">
            <div
              className="h-full rounded-full bg-purple-500 transition-all"
              style={{ width: `${progress}%` }}
            />
          </div>

          <p className="aura-muted text-xs mt-2">
            Please keep this page open while uploading.
          </p>
        </div>
      )}

      {/* SUCCESS */}
      {message && (
        <div className="flex items-center gap-3 rounded-xl border border-green-400/20 bg-green-400/5 p-4 text-green-300 text-sm">
          <CheckCircle2 size={19} />
          {message}
        </div>
      )}

      {/* ERROR */}
      {error && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-red-400/20 bg-red-400/5 p-4 text-red-300 text-sm"
        >
          <AlertCircle size={19} className="shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {/* VIDEO COLLECTION */}
      <div>
        <div className="flex items-center justify-between mb-4">
          <h4 className="font-semibold text-base">
            Your Video Collection
          </h4>

          <span className="text-xs rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-slate-300">
            {videos.length} Videos
          </span>
        </div>

        {loading && (
          <p className="aura-muted text-sm py-5">
            Loading your video collection...
          </p>
        )}

        {!loading && videos.length === 0 && (
          <div className="rounded-xl border border-white/10 bg-white/[0.02] py-8 text-center">
            <FileVideo
              size={30}
              className="mx-auto mb-3 text-slate-500"
            />

            <p className="text-sm text-slate-300">
              No videos uploaded yet.
            </p>

            <p className="aura-muted text-xs mt-2">
              Your uploaded videos will appear here.
            </p>
          </div>
        )}

        {videos.map((video) => (
          <div
            key={video.video_id}
            className="mt-4 rounded-xl border border-white/10 bg-white/[0.025] p-4"
          >
            <div className="flex items-center gap-3 mb-4">
              <div className="rounded-xl bg-purple-500/10 p-3">
                <Video size={21} color="#a995ff" />
              </div>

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
      </div>
    </section>
  );
                    }
