"use client";

import { useState } from "react";
import { Upload, FileVideo, CheckCircle, AlertCircle } from "lucide-react";
import { uploadAuraVideo } from "../lib/upload";

export default function VideoUpload() {
  const [file, setFile] = useState<File | null>(null);
  const [authorized, setAuthorized] = useState(false);
  const [progress, setProgress] = useState(0);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(false);

  async function handleUpload() {
    if (!file || !authorized || loading) return;

    setLoading(true);
    setError(false);
    setMessage("Uploading video...");
    setProgress(0);

    try {
      const result = await uploadAuraVideo(
        file,
        setProgress
      );

      setMessage(
        `Upload received: ${result.filename} (${result.status})`
      );
    } catch (err) {
      setError(true);
      setMessage(
        err instanceof Error
          ? err.message
          : "Upload failed. Check the backend connection."
      );
    } finally {
      setLoading(false);
    }
  }

  function handleFileChange(
    event: React.ChangeEvent<HTMLInputElement>
  ) {
    const selected = event.target.files?.[0];

    setMessage("");
    setProgress(0);

    if (!selected) return;

    if (selected.size > 200 * 1024 * 1024) {
      setFile(null);
      setError(true);
      setMessage("Maximum file size is 200 MB.");
      return;
    }

    setFile(selected);
    setError(false);
  }

  return (
    <section className="aura-card">
      <h3 style={{ fontSize: 19, marginBottom: 10 }}>
        Video Upload
      </h3>

      <p className="aura-muted" style={{ fontSize: 13, marginBottom: 20 }}>
        Upload footage you have permission to analyse.
        Supported formats: MP4, MOV and AVI. Maximum size: 200 MB.
      </p>

      <label
        style={{
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 12,
          padding: 28,
          border: "1px dashed rgba(169,149,255,0.5)",
          borderRadius: 14,
          cursor: "pointer",
          background: "rgba(124,92,255,0.05)",
        }}
      >
        <Upload size={28} color="#a995ff" />

        <span style={{ fontSize: 14 }}>
          Choose a video file
        </span>

        <span className="aura-muted" style={{ fontSize: 11 }}>
          MP4 / MOV / AVI
        </span>

        <input
          type="file"
          accept="video/mp4,video/quicktime,video/x-msvideo,.mp4,.mov,.avi"
          onChange={handleFileChange}
          style={{ display: "none" }}
        />
      </label>

      {file && (
        <div style={{ marginTop: 18, fontSize: 13 }}>
          <FileVideo
            size={17}
            style={{ display: "inline", marginRight: 8 }}
          />
          {file.name}
          <span className="aura-muted">
            {" "}— {(file.size / (1024 * 1024)).toFixed(1)} MB
          </span>
        </div>
      )}

      <label
        style={{
          display: "flex",
          gap: 10,
          alignItems: "flex-start",
          marginTop: 20,
          fontSize: 12,
          lineHeight: 1.6,
        }}
      >
        <input
          type="checkbox"
          checked={authorized}
          onChange={(event) => setAuthorized(event.target.checked)}
        />
        I confirm that I have permission to analyse this footage.
      </label>

      <button
        onClick={handleUpload}
        disabled={!file || !authorized || loading}
        style={{
          marginTop: 20,
          padding: "12px 20px",
          border: 0,
          borderRadius: 9,
          color: "white",
          background: "#7658ed",
          opacity: !file || !authorized || loading ? 0.5 : 1,
        }}
      >
        {loading ? "Uploading..." : "Upload Video"}
      </button>

      {loading && (
        <div style={{ marginTop: 15 }}>
          <progress value={progress} max={100} style={{ width: "100%" }} />
          <p className="aura-muted" style={{ fontSize: 11 }}>
            {progress}% uploaded
          </p>
        </div>
      )}

      {message && (
        <p style={{ marginTop: 15, fontSize: 12 }}>
          {error ? (
            <AlertCircle
              size={15}
              style={{ display: "inline", marginRight: 7 }}
            />
          ) : (
            <CheckCircle
              size={15}
              style={{ display: "inline", marginRight: 7 }}
            />
          )}
          {message}
        </p>
      )}
    </section>
  );
}
