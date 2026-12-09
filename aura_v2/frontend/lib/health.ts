import { checkAuraHealth } from "./api";

export interface HealthCheckResult {
  online: boolean;
  message: string;
  version?: string;
}

export async function getAuraSystemStatus(): Promise<HealthCheckResult> {
  try {
    const result = await checkAuraHealth();

    return {
      online: result.status === "online",
      message: result.status,
      version: result.version,
    };
  } catch {
    return {
      online: false,
      message: "Backend unavailable",
    };
  }
}
