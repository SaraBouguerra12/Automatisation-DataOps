import { apiRequest, API_BASE_URL } from "./api";

export type ReviewFilter =
  | "all"
  | "pending"
  | "validated"
  | "rejected"
  | "check";

export type ReviewAction =
  | "approved"
  | "rejected"
  | "verification_requested";

export interface ReviewRecord {
  id: number;
  created_at: string;
  image_filename: string;
  image_url: string;
  text: string;
  label: number;
  probability: number;
  threshold: number;
  decision: "review_required" | "no_flag";
  model_name: string;
  model_version: string;
  status: string;
  review_action: string | null;
  review_note: string | null;
  reviewed_at: string | null;
}

export interface ReviewListResponse {
  items: ReviewRecord[];
  total: number;
  status: ReviewFilter;
}

export interface HistoryResponse {
  items: ReviewRecord[];
  total: number;
}

export function getReviewImageUrl(imageUrl: string): string {
  return `${API_BASE_URL}${imageUrl}`;
}

export async function getReviews(
  status: ReviewFilter,
): Promise<ReviewListResponse> {
  return apiRequest<ReviewListResponse>(
    `/reviews?status=${encodeURIComponent(status)}`,
  );
}

export async function updateReview(
  id: number,
  action: ReviewAction,
  note?: string,
): Promise<{ id: number; status: string; message: string }> {
  return apiRequest(`/reviews/${id}`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ action, note }),
  });
}

export async function getHistory(
  limit = 100,
): Promise<HistoryResponse> {
  return apiRequest<HistoryResponse>(`/history?limit=${limit}`);
}
