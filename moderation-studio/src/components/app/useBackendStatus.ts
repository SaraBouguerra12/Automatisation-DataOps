import { useQuery } from "@tanstack/react-query";
import { checkBackendHealth, isApiConfigured, type BackendStatus } from "@/services/api";

export function useBackendStatus(): BackendStatus | "checking" {
  const q = useQuery({ queryKey: ["backend-health"], queryFn: checkBackendHealth, refetchInterval: 60_000, retry: false, enabled: isApiConfigured() });
  if (!isApiConfigured()) return "not_configured";
  return q.data ?? "checking";
}
