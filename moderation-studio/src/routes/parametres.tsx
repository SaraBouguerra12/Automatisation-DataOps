import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import {
  Info,
  Server,
  Activity,
  Cpu,
  SlidersHorizontal,
} from "lucide-react";

import { PageHeader } from "@/components/app/PageHeader";
import { SectionCard } from "@/components/app/SectionCard";
import { BackendStatusBadge } from "@/components/app/BackendStatusBadge";
import { StatusBadge } from "@/components/app/StatusBadge";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import { useSidebar } from "@/components/ui/sidebar";
import { API_BASE_URL } from "@/services/api";
import { getDashboardModelHealth } from "@/services/dashboardService";
import { pageHead } from "@/lib/page-head";

export const Route = createFileRoute("/parametres")({
  head: () =>
    pageHead(
      "Paramètres",
      "Configuration de l'application et de la connexion au backend.",
    ),
  component: SettingsPage,
});

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="grid grid-cols-1 gap-1 py-2.5 text-sm sm:grid-cols-[200px_minmax(0,1fr)]">
      <dt className="text-muted-foreground">{k}</dt>
      <dd className="min-w-0 break-all font-medium">{v}</dd>
    </div>
  );
}

function SettingsPage() {
  const { open, setOpen } = useSidebar();

  const healthQuery = useQuery({
    queryKey: ["dashboard-model-health"],
    queryFn: getDashboardModelHealth,
    retry: false,
    refetchInterval: 60_000,
  });

  const model = healthQuery.data;

  function formatThreshold(value?: number): string {
    return typeof value === "number"
      ? `${(value * 100).toLocaleString("fr-FR", { maximumFractionDigits: 2 })} %`
      : "Indisponible";
  }

  return (
    <>
      <PageHeader
        title="Paramètres"
        description="Configuration de l'interface et de l'intégration avec le backend FastAPI."
      />

      <div className="grid gap-5 lg:grid-cols-2">
        <SectionCard title="Application" icon={Info}>
          <dl className="divide-y">
            <Row k="Nom" v="Moderation Studio" />
            <Row
              k="Description"
              v="Plateforme intelligente de modération multimodale"
            />
            <Row k="Langue" v="Français" />
          </dl>
        </SectionCard>

        <SectionCard title="Configuration de l'API" icon={Server}>
          <dl className="divide-y">
            <Row
              k="URL du backend"
              v={API_BASE_URL || "Non configurée"}
            />
            <Row
              k="Point de prédiction"
              v={<code className="font-mono text-xs">POST /predict</code>}
            />
            <Row
              k="Variable d'environnement"
              v={<code className="font-mono text-xs">VITE_API_BASE_URL</code>}
            />
          </dl>
        </SectionCard>

        <SectionCard title="État de la connexion" icon={Activity}>
          <div className="flex flex-wrap items-center gap-2">
            <BackendStatusBadge />
            {model && (
              <StatusBadge tone={model.model_loaded ? "success" : "danger"}>
                {model.model_loaded ? "Modèle chargé" : "Modèle non chargé"}
              </StatusBadge>
            )}
          </div>
          <p className="mt-3 text-sm text-muted-foreground">
            Vérification via <code className="font-mono text-xs">GET /health</code>
            {" "}toutes les 60 secondes.
          </p>
        </SectionCard>

        <SectionCard title="Configuration du modèle" icon={Cpu}>
          {healthQuery.isLoading && (
            <p className="text-sm text-muted-foreground">
              Chargement des informations du modèle...
            </p>
          )}

          {healthQuery.isError && (
            <div className="rounded-lg border border-destructive/30 bg-destructive/5 p-3">
              <p className="text-sm font-medium text-destructive">
                Informations indisponibles
              </p>
              <p className="mt-1 text-sm text-muted-foreground">
                Impossible de récupérer la configuration du modèle. Vérifiez la
                connexion au backend.
              </p>
            </div>
          )}

          {model && (
            <>
              <div className="mb-3">
                <StatusBadge tone={model.model_loaded ? "success" : "warning"}>
                  {model.model_loaded ? "Opérationnel" : "Non chargé"}
                </StatusBadge>
              </div>
              <dl className="divide-y">
                <Row k="Architecture" v={model.model_name} />
                <Row k="Version" v={model.model_version} />
                <Row k="Seuil de décision" v={formatThreshold(model.threshold)} />
                <Row k="Périphérique d'exécution" v={model.device.toUpperCase()} />
              </dl>
              <p className="mt-3 text-xs text-muted-foreground">
                Ces informations sont récupérées directement depuis le backend.
                Le seuil affiché correspond au seuil utilisé pour les prédictions.
              </p>
            </>
          )}
        </SectionCard>

        <SectionCard
          title="Préférences d'interface"
          icon={SlidersHorizontal}
          className="lg:col-span-2"
        >
          <div className="flex items-center justify-between gap-4">
            <Label htmlFor="sidebar-pref">Menu latéral déplié</Label>
            <Switch
              id="sidebar-pref"
              checked={open}
              onCheckedChange={setOpen}
            />
          </div>
        </SectionCard>
      </div>
    </>
  );
}
