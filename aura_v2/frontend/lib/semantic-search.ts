
import { AURA_CONFIG } from "./config";

export interface SemanticSearchResult {
  video_id: string;
  timestamp_seconds: number;
  frame_number: number;
  image_file: string;
  confidence: number;
}

export interface SemanticSearchResponse {
  query: string;
  count: number;
  results: SemanticSearchResult[];
}

export async function semanticSearch(
  query: string
): Promise<SemanticSearchResponse> {
  const response = await fetch(
    `${AURA_CONFIG.API_BASE_URL}/search/semantic`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ query }),
      cache: "no-store",
    }
  );

  if (!response.ok) {
    const error = await response.json().catch(() => null);

    throw new Error(
      error?.detail || "Semantic search failed."
    );
  }

  return response.json() as Promise<SemanticSearchResponse>;
}
