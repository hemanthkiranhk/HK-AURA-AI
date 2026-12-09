

"use client";
import { AURA_CONFIG } from "../lib/config";
import { useState } from "react";
import VideoLibrary from "../components/video-library";
import {
  Activity,
  BrainCircuit,
  Database,
  Search,
  Video,
  ShieldCheck,
  Globe,
  Layers3,
  Settings,
  Menu,
  Sparkles,
  Loader2,
} from "lucide-react";

import { semanticSearch, type SemanticSearchResult } from "../lib/semantic-search";

const modules = [
  { name: "Visual Analysis", icon: Video, status: "Foundation" },
  { name: "Semantic Retrieval", icon: Search, status: "AI Search" },
  { name: "AI Intelligence", icon: BrainCircuit, status: "Foundation" },
  { name: "Video Processing", icon: Layers3, status: "Foundation" },
  { name: "Knowledge Search", icon: Globe, status: "Foundation" },
  { name: "Evidence Reports", icon: Database, status: "Foundation" },
];

export default function Home() {
  const [query, setQuery] = useState("");
  const [menuOpen, setMenuOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [results, setResults] = useState<SemanticSearchResult[]>([]);
  const [searched, setSearched] = useState(false);

  async function handleSearch() {
    if (!query.trim() || loading) return;

    setLoading(true);
    setError("");
    setSearched(true);
    setResults([]);

    try {
      const response = await semanticSearch(query);
      setResults(response.results);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to connect to AURA AI backend."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="aura-shell">
      <aside className={`aura-sidebar ${menuOpen ? "mobile-open" : ""}`}>
        <div style={{ marginBottom: 38 }}>
          <h2 style={{ fontSize: 24, letterSpacing: 2 }}>
            HK <span style={{ color: "#9b83ff" }}>AURA</span>
          </h2>
          <p className="aura-muted" style={{ fontSize: 11 }}>
            ONE VISION. ONE INTELLIGENCE.
          </p>
        </div>

        <p className="aura-muted" style={{ fontSize: 11, marginBottom: 14 }}>
          PLATFORM
        </p>

        {modules.map((module) => {
          const Icon = module.icon;
          return (
            <div
              key={module.name}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 12,
                padding: "13px 10px",
                borderRadius: 10,
                marginBottom: 5,
                background: "rgba(255,255,255,0.035)",
              }}
            >
              <Icon size={18} color="#a995ff" />
              <span style={{ fontSize: 13 }}>{module.name}</span>
            </div>
          );
        })}

        <div style={{ marginTop: 35 }}>
          <p className="aura-muted" style={{ fontSize: 11 }}>SYSTEM</p>
          <p style={{ padding: "14px 8px", fontSize: 13 }}>
            <Settings size={16} style={{ display: "inline", marginRight: 10 }} />
            Settings
          </p>
          <p style={{ padding: "8px", fontSize: 13 }}>
            <ShieldCheck size={16} style={{ display: "inline", marginRight: 10 }} />
            Privacy & Security
          </p>
        </div>
      </aside>

      <main className="aura-main">
        <button
          onClick={() => setMenuOpen(!menuOpen)}
          aria-label="Toggle navigation"
          className="mobile-menu"
          style={{
            display: "none",
            marginBottom: 20,
            background: "transparent",
            border: 0,
            color: "white",
          }}
        >
          <Menu size={24} />
        </button>

        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: 15,
            marginBottom: 42,
          }}
        >
          <div>
            <p className="aura-muted" style={{ fontSize: 12 }}>
              HK HYPERTECH / INTELLIGENCE PLATFORM
            </p>
            <h1 style={{ fontSize: 30, marginTop: 9 }}>
              AURA AI <span style={{ color: "#9b83ff" }}>10.0</span>
            </h1>
          </div>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 8,
              border: "1px solid var(--border)",
              borderRadius: 30,
              padding: "9px 15px",
              fontSize: 12,
            }}
          >
            <Activity size={15} color="#65e6a3" />
            AI search interface
          </div>
        </div>

        <section style={{ marginBottom: 35 }}>
          <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
            <Sparkles size={20} color="#a995ff" />
            <p className="aura-muted" style={{ fontSize: 13 }}>
              CENTRAL INTELLIGENCE
            </p>
          </div>

          <h2 style={{ fontSize: 34, marginTop: 16, lineHeight: 1.25 }}>
            See beyond the
            <br />
            <span style={{ color: "#a995ff" }}>visible.</span>
          </h2>

          <p className="aura-muted" style={{ marginTop: 15, maxWidth: 580, lineHeight: 1.7 }}>
            Search authorized video footage using natural language. Explore
            visual evidence, objects, scenes and observable activities.
          </p>
        </section>

        <section className="aura-card" style={{ marginBottom: 35, maxWidth: 850 }}>
          <label htmlFor="aura-query" style={{ display: "block", marginBottom: 14, fontSize: 14 }}>
            What are you looking for?
          </label>

          <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
            <input
              id="aura-query"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") handleSearch();
              }}
              placeholder="Example: Find a red backpack in uploaded videos..."
              style={{
                flex: 1,
                minWidth: 180,
                padding: 15,
                borderRadius: 10,
                border: "1px solid var(--border)",
                background: "#090d18",
                color: "white",
                outline: "none",
              }}
            />

            <button
              onClick={handleSearch}
              disabled={loading || !query.trim()}
              style={{
                padding: "14px 22px",
                borderRadius: 10,
                border: 0,
                color: "white",
                background: "linear-gradient(135deg,#7254ef,#a16bff)",
                fontWeight: 600,
                opacity: loading || !query.trim() ? 0.6 : 1,
              }}
            >
              {loading ? (
                <Loader2 size={16} className="animate-spin" style={{ display: "inline", marginRight: 7 }} />
              ) : (
                <Search size={16} style={{ display: "inline", marginRight: 7 }} />
              )}
              {loading ? "Searching..." : "Search"}
            </button>
          </div>

          {error && (
            <p style={{ color: "#ff7777", marginTop: 15, fontSize: 13 }}>
              {error}
            </p>
          )}

          {searched && !loading && !error && (
            <p className="aura-muted" style={{ marginTop: 15, fontSize: 13 }}>
              {results.length} matching frames found.
            </p>
          )}

          {results.map((result, index) => (
            <div
              key={`${result.video_id}-${result.frame_number}-${index}`}
              style={{
                marginTop: 14,
                padding: 15,
                border: "1px solid var(--border)",
                borderRadius: 10,
              }}
            >
              <p>Video: {result.video_id}</p>
              <img
  src={`${AURA_CONFIG.API_BASE_URL}/videos/${encodeURIComponent(
    result.video_id
  )}/frames/${encodeURIComponent(result.image_file)}`}
  alt={`Matching video frame at ${result.timestamp_seconds} seconds`}
  loading="lazy"
  style={{
    width: "100%",
    maxWidth: 500,
    borderRadius: 10,
    marginTop: 12,
  }}
/>
              <p className="aura-muted" style={{ fontSize: 12, marginTop: 7 }}>
                Timestamp: {result.timestamp_seconds.toFixed(2)} seconds
              </p>
              <p className="aura-muted" style={{ fontSize: 12 }}>
                Similarity: {result.confidence.toFixed(4)}
              </p>
              <p className="aura-muted" style={{ fontSize: 12 }}>
                Frame: {result.frame_number}
              </p>
            </div>
          ))}
        </section>

        <section>
          <h3 style={{ fontSize: 19, marginBottom: 17 }}>
            Intelligence Modules

                    <section style={{ marginBottom: 35 }}>
          <VideoLibrary />
        </section>
          </h3>

          <div style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit,minmax(220px,1fr))",
            gap: 15,
          }}>
            {modules.map((module) => {
              const Icon = module.icon;
              return (
                <div className="aura-card" key={module.name}>
                  <Icon size={23} color="#a995ff" />
                  <h4 style={{ marginTop: 17, fontSize: 15 }}>{module.name}</h4>
                  <p className="aura-muted" style={{ fontSize: 11, marginTop: 9 }}>
                    {module.status}
                  </p>
                </div>
              );
            })}
          </div>
        </section>

        <footer className="aura-muted" style={{
          marginTop: 45,
          paddingTop: 20,
          borderTop: "1px solid var(--border)",
          fontSize: 11,
        }}>
          HK HYPERTECH © 2026 — AURA AI 10.0 | Frontend Build
          <br />
          Analyse only footage you are authorized to use.
        </footer>
      </main>

      <style jsx>{`
        @media (max-width: 760px) {
          .mobile-menu {
            display: block !important;
          }
          aside {
            display: none;
          }
          aside.mobile-open {
            display: block;
          }
        }
      `}</style>
    </div>
  );
        }
