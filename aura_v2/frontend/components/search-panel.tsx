"use client";

import { useState } from "react";
import { Search, Loader2, AlertCircle, Clock } from "lucide-react";
import { searchAura } from "../lib/api";
import type { AuraSearchResult } from "../lib/api";

export default function SearchPanel() {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<AuraSearchResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleSearch() {
    if (!query.trim() || loading) return;

    setLoading(true);
    setError("");
    setResults([]);

    try {
      const data = await searchAura(query.trim());
      setResults(data);
    } catch {
      setError(
        "Search service unavailable. Check the AURA AI backend."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="aura-card">
      <h3 style={{ fontSize: 19, marginBottom: 10 }}>
        Natural Language Visual Search
      </h3>

      <p className="aura-muted" style={{ fontSize: 13, marginBottom: 20 }}>
        Describe an observable object, clothing item, scene or activity
        in your authorized video footage.
      </p>

      <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") handleSearch();
          }}
          placeholder="Example: Find a person carrying a red backpack"
          style={{
            flex: 1,
            minWidth: 180,
            padding: 14,
            borderRadius: 9,
            border: "1px solid var(--border)",
            background: "#090d18",
            color: "white",
          }}
        />

        <button
          onClick={handleSearch}
          disabled={!query.trim() || loading}
          style={{
            padding: "12px 20px",
            border: 0,
            borderRadius: 9,
            background: "#7658ed",
            color: "white",
            opacity: !query.trim() || loading ? 0.5 : 1,
          }}
        >
          {loading ? (
            <Loader2 size={17} />
          ) : (
            <Search size={17} />
          )}
        </button>
      </div>

      {error && (
        <p style={{ marginTop: 18, color: "#ff9b9b", fontSize: 13 }}>
          <AlertCircle
            size={15}
            style={{ display: "inline", marginRight: 7 }}
          />
          {error}
        </p>
      )}

      {results.length > 0 && (
        <div style={{ marginTop: 24 }}>
          <h4 style={{ marginBottom: 14 }}>
            Search Results ({results.length})
          </h4>

          {results.map((result, index) => (
            <div
              key={`${result.video_name}-${result.timestamp}-${index}`}
              style={{
                padding: 15,
                marginBottom: 10,
                border: "1px solid var(--border)",
                borderRadius: 10,
              }}
            >
              <strong style={{ fontSize: 14 }}>
                {result.video_name}
              </strong>

              <p className="aura-muted" style={{ marginTop: 8, fontSize: 12 }}>
                {result.description}
              </p>

              <p className="aura-muted" style={{ marginTop: 9, fontSize: 11 }}>
                <Clock
                  size={13}
                  style={{ display: "inline", marginRight: 5 }}
                />
                {result.timestamp.toFixed(2)} seconds
              </p>
            </div>
          ))}
        </div>
      )}

      {!loading && !error && results.length === 0 && (
        <p className="aura-muted" style={{ marginTop: 20, fontSize: 12 }}>
          Search results will appear here when the backend is connected.
        </p>
      )}
    </section>
  );
}
