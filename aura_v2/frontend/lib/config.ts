
export const AURA_CONFIG = {
  APP_NAME: "HK AURA AI",
  VERSION: "10.0",
  API_BASE_URL:
    process.env.NEXT_PUBLIC_AURA_API_URL ||
    "http://localhost:8000",
  REQUEST_TIMEOUT: 30000,
  FEATURES: {
    VISUAL_SEARCH: true,
    VIDEO_ANALYSIS: true,
    SEMANTIC_RETRIEVAL: true,
    KNOWLEDGE_SEARCH: false,
    EVIDENCE_REPORTS: false,
  },
};

export const API_ENDPOINTS = {
  HEALTH: "/health",
  SEARCH: "/search",
  VIDEO_UPLOAD: "/videos/upload",
  VIDEOS: "/videos",
  SEMANTIC_SEARCH: "/search/semantic",
};
