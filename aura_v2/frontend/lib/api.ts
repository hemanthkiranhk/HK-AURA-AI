import {
  AURA_CONFIG,
  API_ENDPOINTS,
} from "./config";

export interface AuraSearchResult {
  video_name: string;
  timestamp: number;
  confidence: number;
  description: string;
  image_url?: string;
}

export interface AuraHealth {
  status: string;
  version?: string;
}

async function auraFetch<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const controller = new AbortController();

  const timeout = setTimeout(
    () => controller.abort(),
    AURA_CONFIG.REQUEST_TIMEOUT
  );

  try {
    const response = await fetch(
      `${AURA_CONFIG.API_BASE_URL}${endpoint}`,
      {
        ...options,
        signal: controller.signal,
        headers: {
          ...(options.headers || {}),
        },
      }
    );

    if (!response.ok) {
      throw new Error(
        `AURA API error: ${response.status}`
      );
    }

    return (await response.json()) as T;
  } finally {
    clearTimeout(timeout);
  }
}

export async function checkAuraHealth() {
  return auraFetch<AuraHealth>(
    API_ENDPOINTS.HEALTH
  );
}

export async function searchAura(
  query: string
) {
  return auraFetch<AuraSearchResult[]>(
    API_ENDPOINTS.SEARCH,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ query }),
    }
  );
}
