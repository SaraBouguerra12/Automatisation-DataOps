import { apiRequest, API_BASE_URL } from "./api";

export type ReviewFilter = "all" | "pending" | "validated" | "rejected" | "check";

export type ReviewAction = "approved" | "rejected" | "verification_requested";

export interface ReviewRecord {
  id: number;
  created_at: string;
  image_filename: string | null;
  image_url: string | null;
  text: string;
  label: number;
  ground_truth: number | null;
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

export function getReviewImageUrl(imageUrl: string | null): string {
  return imageUrl ? `${API_BASE_URL}${imageUrl}` : "";
}

export async function getReviews(status: ReviewFilter): Promise<ReviewListResponse> {
  return apiRequest<ReviewListResponse>(`/reviews?status=${encodeURIComponent(status)}`);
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

export async function setGroundTruth(
  id: number,
  ground_truth: 0 | 1,
): Promise<{ id: number; ground_truth: number; message: string }> {
  return apiRequest(`/reviews/${id}/ground-truth`, {
    method: "PUT",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ ground_truth }),
  });
}

export async function getHistory(limit = 100): Promise<HistoryResponse> {
  return apiRequest<HistoryResponse>(`/history?limit=${limit}`);
}
