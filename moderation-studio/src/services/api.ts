const configuredUrl = import.meta.env["VITE_API_BASE_URL"]?.trim();

export const API_BASE_URL = (
  configuredUrl || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export type BackendStatus = "online" | "offline" | "not_configured";

export class ApiError extends Error {
  status: number | undefined;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function isApiConfigured(): boolean {
  return API_BASE_URL.length > 0;
}

export async function apiRequest<T = unknown>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  let response: Response;

  try {
    response = await fetch(`${API_BASE_URL}${path}`, options);
  } catch {
    throw new ApiError(
      "Impossible de joindre FastAPI. Vérifiez que le backend est démarré.",
    );
  }

  const contentType = response.headers.get("content-type") ?? "";
  let payload: unknown = null;

  try {
    if (response.status !== 204) {
      payload = contentType.includes("application/json")
        ? await response.json()
        : await response.text();
    }
  } catch {
    throw new ApiError("La réponse du backend est illisible.", response.status);
  }

  if (!response.ok) {
    let message = `Erreur API HTTP ${response.status}.`;

    if (typeof payload === "string" && payload.length > 0) {
      message = payload;
    } else if (payload && typeof payload === "object") {
      const detail = (payload as Record<string, unknown>)["detail"];
      if (typeof detail === "string") message = detail;
    }

    throw new ApiError(message, response.status);
  }

  return payload as T;
}

export async function checkBackendHealth(): Promise<BackendStatus> {
  if (!isApiConfigured()) return "not_configured";

  try {
    const data = await apiRequest<Record<string, unknown>>("/health");

    return data["status"] === "ok" && data["model_loaded"] === true
      ? "online"
      : "offline";
  } catch {
    return "offline";
  }
}

