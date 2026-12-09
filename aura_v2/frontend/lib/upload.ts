
import { AURA_CONFIG, API_ENDPOINTS } from "./config";

export interface AuraUploadResponse {
  video_id: string;
  filename: string;
  status: string;
  message?: string;
  size_bytes?: number;
}

export async function uploadAuraVideo(
  file: File,
  onProgress?: (progress: number) => void
): Promise<AuraUploadResponse> {
  const allowedExtensions = [".mp4", ".mov", ".avi"];

  const filename = file.name.toLowerCase();
  const isValidExtension = allowedExtensions.some(
    (extension) => filename.endsWith(extension)
  );

  if (!isValidExtension) {
    throw new Error("Please upload an MP4, MOV, or AVI video.");
  }

  const formData = new FormData();
  formData.append("file", file);

  onProgress?.(0);

  let response: Response;

  try {
    response = await fetch(
      `${AURA_CONFIG.API_BASE_URL}${API_ENDPOINTS.VIDEO_UPLOAD}`,
      {
        method: "POST",
        body: formData,
      }
    );
  } catch {
    throw new Error(
      "Cannot connect to AURA AI server. Check your internet connection and backend status."
    );
  }

  const responseText = await response.text();

  let result: any;

  try {
    result = responseText ? JSON.parse(responseText) : {};
  } catch {
    throw new Error("The server returned an invalid response.");
  }

  if (!response.ok) {
    throw new Error(
      result.detail || `Upload failed with status ${response.status}.`
    );
  }

  onProgress?.(100);

  return result as AuraUploadResponse;
}
