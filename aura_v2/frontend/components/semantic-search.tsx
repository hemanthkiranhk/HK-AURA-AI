
"use client";

import { useState } from "react";
import { Search, Loader2, Image as ImageIcon } from "lucide-react";
import {
  semanticSearch,
  type SemanticSearchResult,
} from "../lib/semantic-search";

export default function SemanticSearch() {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SemanticSearchResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [searched, setSearched] = useState(false);

  async function handleSearch() {
    if (!query.trim() || loading) return;

    setLoading(true);
    setError("");
    setSearched(true);

    try {
      const data = await semanticSearch(query);
      setResults(data.results);
    } catch (err) {
      setResults([]);
      setError(
        err instanceof Error
          ? err.message
          : "Unable to search video frames."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="aura-card">
      <div className="mb-5 flex items-center gap-3">
        <ImageIcon className="h-6 w-6" />
        <div>
          <h2 className="text-xl font-semibold">
            AI Visual Search
          </h2>
          <p className="text-sm opacity-70">
            Search indexed footage using natural language.
          </p>
        </div>
      </div>

      <div className="flex flex-col gap-3 sm:flex-row">
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") handleSearch();
          }}
          placeholder="Example: a person carrying a red bag"
          className="min-w-0 flex-1 rounded-xl border border-white/15 bg-black/20 px-4 py-3 outline-none focus:border-blue-400"
        />

        <button
          onClick={handleSearch}
          disabled={loading || !query.trim()}
          className="flex items-center justify-center gap-2 rounded-xl bg-blue-600 px-5 py-3 font-medium text-white disabled:opacity-50"
        >
          {loading ? (
            <Loader2 className="h-5 w-5 animate-spin" />
          ) : (
            <Search className="h-5 w-5" />
          )}
          Search
        </button>
      </div>

      {error && (
        <p className="mt-4 text-sm text-red-400">{error}</p>
      )}

      {searched && !loading && !error && (
        <p className="mt-4 text-sm opacity-70">
          {results.length} matching frames found.
        </p>
      )}

      <div className="mt-4 space-y-3">
        {results.map((result, index) => (
          <div
            key={`${result.video_id}-${result.frame_number}-${index}`}
            className="rounded-xl border border-white/10 p-4"
          >
            <p className="font-medium">
              Video: {result.video_id}
            </p>
            <p className="mt-1 text-sm opacity-70">
              Timestamp: {result.timestamp_seconds.toFixed(2)} seconds
            </p>
            <p className="text-sm opacity-70">
              Similarity score: {result.confidence.toFixed(4)}
            </p>
            <p className="text-xs opacity-50">
              Frame: {result.frame_number}
            </p>
          </div>
        ))}
      </div>
    </section>
  );
}
