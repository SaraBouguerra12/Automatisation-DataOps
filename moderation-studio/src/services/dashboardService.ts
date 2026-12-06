import { apiRequest } from "./api";
import type { ReviewRecord } from "./reviewService";

export interface DashboardStats {
  total: number;
  flagged: number;
  not_flagged: number;
  pending_review: number;
  approved: number;
  rejected: number;
  verification_requested: number;
}

export interface DashboardResponse {
  stats: DashboardStats;
  recent: ReviewRecord[];
}

export interface DashboardModelHealth {
  status: string;
  model_loaded: boolean;
  model_name: string;
  model_version: string;
  threshold: number;
  device: string;
}

export function getDashboardStats(): Promise<DashboardResponse> {
  return apiRequest<DashboardResponse>("/dashboard/stats");
}

export function getDashboardModelHealth(): Promise<DashboardModelHealth> {
  return apiRequest<DashboardModelHealth>("/health");
}

