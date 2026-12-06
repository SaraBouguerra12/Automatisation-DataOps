import { createFileRoute, Link } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import {
  Image as ImageIcon,
  Type,
  Cpu,
  BarChart3,
  Activity,
  ArrowRight,
  RefreshCw,
  AlertTriangle,
  CheckCircle2,
  Clock3,
  ShieldAlert,
} from "lucide-react";

import { PageHeader } from "@/components/app/PageHeader";
import { SectionCard } from "@/components/app/SectionCard";
import { EmptyState } from "@/components/app/EmptyState";
import { BackendStatusBadge } from "@/components/app/BackendStatusBadge";
import { StatusBadge } from "@/components/app/StatusBadge";
import { Button } from "@/components/ui/button";
import { pageHead } from "@/lib/page-head";

import {
  getDashboardStats,
  getDashboardModelHealth,
} from "@/services/dashboardService";

export const Route = createFileRoute("/")({
  head: () =>
    pageHead(
      "Tableau de bord",
      "Vue d'ensemble de la plateforme de modération multimodale.",
    ),
  component: Dashboard,
});

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Date indisponible"
    : date.toLocaleString("fr-FR");
}

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)} %`;
}

function getDecisionLabel(decision: string): string {
  return decision === "review_required" ? "Signalé" : "Non signalé";
}

function getDecisionTone(
  decision: string,
): "warning" | "success" {
  return decision === "review_required" ? "warning" : "success";
}

function getStatusLabel(status: string): string {
  const labels: Record<string, string> = {
    pending: "En attente",
    approved: "Validé",
    rejected: "Rejeté",
    verification_requested: "À vérifier",
    not_required: "Sans révision",
  };
  return labels[status] ?? status;
}

function Dashboard() {
  const statsQuery = useQuery({
    queryKey: ["dashboard-stats"],
    queryFn: getDashboardStats,
    retry: 1,
    refetchInterval: 30_000,
  });

  const modelQuery = useQuery({
    queryKey: ["dashboard-model-health"],
    queryFn: getDashboardModelHealth,
    retry: false,
    refetchInterval: 60_000,
  });

  const stats = statsQuery.data?.stats;
  const recent = statsQuery.data?.recent ?? [];
  const model = modelQuery.data;

  const indicators = [
    {
      title: "Analyses totales",
      value: stats?.total ?? 0,
      description: "Contenus analysés",
      icon: BarChart3,
      tone: "text-primary",
    },
    {
      title: "Contenus signalés",
      value: stats?.flagged ?? 0,
      description: "À examiner ou déjà révisés",
      icon: ShieldAlert,
      tone: "text-warning",
    },
    {
      title: "Non signalés",
      value: stats?.not_flagged ?? 0,
      description: "Aucun signalement du modèle",
      icon: CheckCircle2,
      tone: "text-success",
    },
    {
      title: "En attente",
      value: stats?.pending_review ?? 0,
      description: "Révisions humaines à traiter",
      icon: Clock3,
      tone: "text-muted-foreground",
    },
  ];

  return (
    <>
      <PageHeader
        title="Bienvenue sur Moderation Studio"
        description="Plateforme intelligente de modération multimodale : elle aide les modérateurs à repérer les contenus potentiellement haineux en analysant conjointement une image et le texte qui l'accompagne."
        action={
          <Button asChild>
            <Link to="/moderation">
              Analyser un contenu <ArrowRight />
            </Link>
          </Button>
        }
      />

      <div className="grid gap-5 lg:grid-cols-3">
        <SectionCard
          className="lg:col-span-2"
          title="La modération multimodale"
          description="Pourquoi combiner image et texte ?"
        >
          <p className="text-sm leading-relaxed text-muted-foreground">
            Un même texte peut être anodin ou haineux selon l'image associée,
            et inversement. Le modèle encode chaque modalité avec des
            encodeurs CLIP, puis fusionne les représentations pour produire
            une décision unique.
          </p>

          <div className="mt-5 grid gap-3 sm:grid-cols-2">
            {[
              {
                icon: ImageIcon,
                title: "Image",
                description:
                  "Photo, mème ou visuel publié. Formats JPG, PNG et WEBP.",
              },
              {
                icon: Type,
                title: "Texte",
                description:
                  "Légende, description ou contenu de la publication.",
              },
            ].map((item) => (
              <div
                key={item.title}
                className="flex gap-3 rounded-lg border bg-muted/30 p-4"
              >
                <item.icon className="mt-0.5 size-5 shrink-0 text-primary" />
                <div>
                  <p className="text-sm font-medium">{item.title}</p>
                  <p className="text-sm text-muted-foreground">
                    {item.description}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard title="État du modèle" icon={Cpu}>
          <div className="flex flex-wrap items-center gap-2">
            <BackendStatusBadge />
            {modelQuery.isLoading && (
              <StatusBadge>Vérification du modèle</StatusBadge>
            )}
            {model?.model_loaded && (
              <StatusBadge tone="success">Modèle chargé</StatusBadge>
            )}
            {model && !model.model_loaded && (
              <StatusBadge tone="danger">Modèle non chargé</StatusBadge>
            )}
          </div>

          {modelQuery.isError ? (
            <p className="mt-4 text-sm text-muted-foreground">
              Impossible de récupérer les informations du modèle.
              Vérifiez la connexion au backend.
            </p>
          ) : model ? (
            <div className="mt-4 space-y-3">
              <div>
                <p className="text-xs text-muted-foreground">Architecture</p>
                <p className="text-sm font-medium">{model.model_name}</p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">Version</p>
                <p className="break-all text-sm font-medium">
                  {model.model_version}
                </p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">Serveur</p>
                <p className="text-sm font-medium">
                  {model.status === "ok" ? "Opérationnel" : "Indisponible"}
                </p>
              </div>
            </div>
          ) : (
            <p className="mt-4 text-sm text-muted-foreground">
              Chargement des informations du modèle...
            </p>
          )}

          <Button
            asChild
            variant="outline"
            size="sm"
            className="mt-4"
          >
            <Link to="/parametres">Configurer la connexion</Link>
          </Button>
        </SectionCard>

        <SectionCard
          className="lg:col-span-2"
          title="Statistiques de modération"
          description="Indicateurs calculés à partir de toutes les analyses enregistrées."
          icon={BarChart3}
          action={
            <Button
              variant="ghost"
              size="icon"
              onClick={() => statsQuery.refetch()}
              disabled={statsQuery.isFetching}
              title="Actualiser les statistiques"
            >
              <RefreshCw
                className={statsQuery.isFetching ? "animate-spin" : ""}
              />
            </Button>
          }
        >
          {statsQuery.isLoading ? (
            <p className="py-6 text-center text-sm text-muted-foreground">
              Chargement des statistiques...
            </p>
          ) : statsQuery.isError ? (
            <div className="flex items-center gap-2 rounded-lg border border-destructive/30 bg-destructive/5 p-4 text-sm text-destructive">
              <AlertTriangle className="size-5 shrink-0" />
              Impossible de charger les statistiques. Vérifiez le backend.
            </div>
          ) : (
            <>
              <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
                {indicators.map((item) => (
                  <div
                    key={item.title}
                    className="rounded-lg border bg-card p-4"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <p className="text-xs font-medium text-muted-foreground">
                        {item.title}
                      </p>
                      <item.icon className={`size-4 ${item.tone}`} />
                    </div>
                    <p className="mt-3 text-2xl font-semibold tabular-nums">
                      {item.value}
                    </p>
                    <p className="mt-1 text-xs text-muted-foreground">
                      {item.description}
                    </p>
                  </div>
                ))}
              </div>

              <div className="mt-4 flex flex-wrap gap-x-5 gap-y-2 border-t pt-4 text-xs text-muted-foreground">
                <span>Validés : {stats?.approved ?? 0}</span>
                <span>Rejetés : {stats?.rejected ?? 0}</span>
                <span>
                  Vérification demandée : {stats?.verification_requested ?? 0}
                </span>
              </div>

              {stats?.total === 0 && (
                <p className="mt-4 text-sm text-muted-foreground">
                  Aucune analyse enregistrée pour le moment.
                </p>
              )}
            </>
          )}
        </SectionCard>

        <SectionCard
          title="Activité récente"
          description="Les cinq dernières analyses enregistrées."
          icon={Activity}
          action={
            <Button asChild variant="ghost" size="sm">
              <Link to="/revision">Voir la révision</Link>
            </Button>
          }
        >
          {statsQuery.isLoading ? (
            <p className="py-6 text-center text-sm text-muted-foreground">
              Chargement de l'activité...
            </p>
          ) : statsQuery.isError ? (
            <EmptyState
              title="Activité indisponible"
              description="Impossible de récupérer les dernières analyses."
            />
          ) : recent.length === 0 ? (
            <EmptyState
              title="Aucune activité"
              description="Aucune analyse n'a encore été enregistrée."
            />
          ) : (
            <div className="space-y-4">
              {recent.map((record) => (
                <div
                  key={record.id}
                  className="border-b pb-4 last:border-0 last:pb-0"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-sm font-medium">
                      Analyse #{record.id}
                    </span>
                    <StatusBadge tone={getDecisionTone(record.decision)}>
                      {getDecisionLabel(record.decision)}
                    </StatusBadge>
                  </div>

                  <p className="mt-2 line-clamp-2 text-sm text-muted-foreground">
                    {record.text}
                  </p>

                  <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs text-muted-foreground">
                      {formatDate(record.created_at)}
                    </span>
                    <span className="text-xs font-medium tabular-nums">
                      {formatPercent(record.probability)}
                    </span>
                  </div>

                  <div className="mt-2">
                    <StatusBadge
                      tone={
                        record.status === "rejected"
                          ? "danger"
                          : record.status === "approved"
                            ? "success"
                            : record.status === "verification_requested" ||
                                record.status === "pending"
                              ? "warning"
                              : "neutral"
                      }
                    >
                      {getStatusLabel(record.status)}
                    </StatusBadge>
                  </div>
                </div>
              ))}
            </div>
          )}
        </SectionCard>
      </div>
    </>
  );
}
