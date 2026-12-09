import { AURA_CONFIG, API_ENDPOINTS } from "./config";

export interface AuraUploadResponse {
  video_id: string;
  filename: string;
  status: string;
  message?: string;
}

export async function uploadAuraVideo(
  file: File,
  onProgress?: (progress: number) => void
): Promise<AuraUploadResponse> {
  const allowedTypes = [
    "video/mp4",
    "video/quicktime",
    "video/x-msvideo",
  ];

  if (!allowedTypes.includes(file.type)) {
    throw new Error("Please upload an MP4, MOV, or AVI video.");
  }

  const formData = new FormData();
  formData.append("file", file);

  onProgress?.(0);

  const response = await fetch(
    `${AURA_CONFIG.API_BASE_URL}${API_ENDPOINTS.VIDEO_UPLOAD}`,
    {
      method: "POST",
      body: formData,
    }
  );

  if (!response.ok) {
    throw new Error(`Upload failed: ${response.status}`);
  }

  const result =
    (await response.json()) as AuraUploadResponse;

  onProgress?.(100);

  return result;
}
