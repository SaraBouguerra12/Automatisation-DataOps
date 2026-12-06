import { StatusBadge } from "./StatusBadge";
import { useBackendStatus } from "./useBackendStatus";

export function BackendStatusBadge() {
  const s = useBackendStatus();
  if (s === "online") return <StatusBadge tone="success">Backend connecté</StatusBadge>;
  if (s === "offline") return <StatusBadge tone="danger">Backend injoignable</StatusBadge>;
  if (s === "checking") return <StatusBadge>Vérification…</StatusBadge>;
  return <StatusBadge tone="warning">Backend non connecté</StatusBadge>;
}
