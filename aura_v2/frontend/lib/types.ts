export interface AuraVideo {
  id: string;
  filename: string;
  duration: number;
  size: number;
  uploadedAt: string;
  status: "uploaded" | "processing" | "completed" | "failed";
}

export interface AuraDetection {
  id: string;
  label: string;
  confidence: number;
  timestamp: number;
  boundingBox?: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
}

export interface AuraSearchMatch {
  id: string;
  videoId: string;
  filename: string;
  timestamp: number;
  description: string;
  confidence: number;
  thumbnailUrl?: string;
}

export interface AuraSearchRequest {
  query: string;
  videoIds?: string[];
  limit?: number;
}

export interface AuraApiError {
  message: string;
  code?: string;
}

export interface AuraSystemStatus {
  status: "online" | "offline" | "degraded";
  version: string;
  uptime?: number;
}
