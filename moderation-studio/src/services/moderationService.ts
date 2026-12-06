import { apiRequest, ApiError } from "./api";

export type ModerationLabel = "Contenu haineux" | "Contenu non haineux";

export interface ModerationResult {
  label: ModerationLabel | string;
  probability: number | null;
  threshold: number | null;
  decision: string | null;
  modelName: string | null;
  modelVersion: string | null;
}

/**
 * Maps the raw /predict payload to the UI model.
 * The backend schema is not finalized: adapt only this function when it is.
 */
export function mapPredictionResponse(raw: unknown): ModerationResult {
  if (!raw || typeof raw !== "object") {
    throw new ApiError("Réponse du backend dans un format inattendu.");
  }
  const r = raw as Record<string, unknown>;
  const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
  const str = (v: unknown) => (typeof v === "string" && v.length > 0 ? v : null);

  const rawLabel = r["label"] ?? r["predicted_class"] ?? r["prediction"];
  let label: string | null = null;
  if (rawLabel === 1 || rawLabel === "1" || rawLabel === "hateful") label = "Contenu haineux";
  else if (rawLabel === 0 || rawLabel === "0" || rawLabel === "not_hateful") label = "Contenu non haineux";
  else label = str(rawLabel);
  if (!label) throw new ApiError("La réponse du backend ne contient pas de classe prédite.");

  return {
    label,
    probability: num(r["probability"] ?? r["score"]),
    threshold: num(r["threshold"]),
    decision: str(r["decision"]),
    modelName: str(r["model_name"] ?? r["model"]),
    modelVersion: str(r["model_version"]),
  };
}

export async function predictModeration(image: File, text: string): Promise<ModerationResult> {
  const form = new FormData();
  form.append("image", image);
  form.append("text", text);
  const raw = await apiRequest("/predict", { method: "POST", body: form });
  return mapPredictionResponse(raw);
}
