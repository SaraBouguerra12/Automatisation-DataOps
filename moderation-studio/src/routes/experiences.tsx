import { useState } from "react";
import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Clock,
  Database,
  FileSearch,
  GitCompare,
  History,
  Layers,
  RefreshCw,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { PageHeader } from "@/components/app/PageHeader";
import { SectionCard } from "@/components/app/SectionCard";
import { StatusBadge } from "@/components/app/StatusBadge";
import { Button } from "@/components/ui/button";
import { getMlflowExperiments, type MlflowRun } from "@/services/mlflowService";
import { pageHead } from "@/lib/page-head";

export const Route = createFileRoute("/experiences")({
  head: () =>
    pageHead(
      "Expériences ML",
      "Suivi des variantes, entraînements et performances depuis MLflow.",
    ),
  component: ExperimentsPage,
});

const VARIANT_LABELS: Record<string, string> = {
  unimodal_image: "Image seule",
  unimodal_text: "Texte seul",
  fusion_simple: "Fusion simple",
  fusion_retenue: "Fusion retenue",
};

function percent(value?: number): string {
  return typeof value === "number" ? `${(value * 100).toFixed(2)} %` : "—";
}

function metric(value?: number): string {
  return typeof value === "number" ? value.toFixed(4) : "—";
}

function formatDate(value: number | null): string {
  if (value === null || value === undefined) return "Date indisponible";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Date indisponible"
    : date.toLocaleString("fr-FR");
}

function getVariant(run: MlflowRun): string {
  return run.params["variant"] || run.run_name.replace(/_seed\d+$/, "");
}

function getStatusTone(status: string): "success" | "warning" | "danger" | "neutral" {
  if (status === "FINISHED") return "success";
  if (status === "RUNNING") return "warning";
  if (status === "FAILED") return "danger";
  return "neutral";
}

function getMetric(run: MlflowRun, name: string): string {
  return metric(run.metrics[name]);
}

function MetricCard({
  label,
  value,
  icon: Icon,
  description,
}: {
  label: string;
  value: string;
  icon: React.ElementType;
  description: string;
}) {
  return (
    <div className="rounded-xl border bg-card p-4">
      <div className="flex items-center justify-between gap-2">
        <p className="text-sm text-muted-foreground">{label}</p>
        <Icon className="size-4 text-muted-foreground" />
      </div>
      <p className="mt-2 text-2xl font-semibold tracking-tight">{value}</p>
      <p className="mt-1 text-xs text-muted-foreground">{description}</p>
    </div>
  );
}

function ExperimentsPage() {
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);

  const query = useQuery({
    queryKey: ["mlflow-experiments"],
    queryFn: getMlflowExperiments,
    retry: 1,
    refetchInterval: 60_000,
  });

  const data = query.data;
  const runs = data?.runs ?? [];
  const selectedRun =
    runs.find((run) => run.run_id === selectedRunId) ?? runs[0] ?? null;

  const chartData = (data?.variants ?? []).map((variant) => ({
    name: VARIANT_LABELS[variant.id] ?? variant.id,
    Accuracy: (variant.metrics["test_accuracy_mean"] ?? 0) * 100,
    "F1 macro": (variant.metrics["test_f1_macro_mean"] ?? 0) * 100,
    AUROC: (variant.metrics["test_auroc_mean"] ?? 0) * 100,
  }));

  return (
    <>
      <PageHeader
        title="Expériences ML"
        description="Performances réelles, historique des entraînements et comparaison des modèles."
      />

      <div className="space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            {data ? (
              <>
                <StatusBadge tone="success">
                  <CheckCircle2 className="mr-1 size-3" />
                  MLflow connecté
                </StatusBadge>
                <StatusBadge tone="info">
                  Expérience #{data.experiment.id}
                </StatusBadge>
              </>
            ) : (
              <StatusBadge tone={query.isError ? "danger" : "neutral"}>
                {query.isError ? "Connexion indisponible" : "Chargement MLflow"}
              </StatusBadge>
            )}
          </div>

          <Button
            variant="outline"
            size="sm"
            onClick={() => void query.refetch()}
            disabled={query.isFetching}
          >
            <RefreshCw className={`mr-2 size-4 ${query.isFetching ? "animate-spin" : ""}`} />
            Actualiser
          </Button>
        </div>

        {query.isLoading && (
          <div className="rounded-xl border p-8 text-center text-sm text-muted-foreground">
            Chargement des expériences et des métriques MLflow...
          </div>
        )}

        {query.isError && (
          <div className="rounded-xl border border-destructive/30 bg-destructive/5 p-5">
            <p className="font-semibold text-destructive">
              Impossible de charger les expériences MLflow.
            </p>
            <p className="mt-1 text-sm text-muted-foreground">
              {(query.error as Error).message}
            </p>
            <p className="mt-2 text-sm text-muted-foreground">
              Vérifiez que FastAPI fonctionne sur le port 8000.
            </p>
            <Button className="mt-3" size="sm" onClick={() => void query.refetch()}>
              Réessayer
            </Button>
          </div>
        )}

        {data && (
          <>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
              <MetricCard
                label="Variantes évaluées"
                value={String(data.variants.length)}
                icon={Layers}
                description="Configurations comparées"
              />
              <MetricCard
                label="Runs MLflow"
                value={String(data.total_runs)}
                icon={History}
                description="Entraînements et évaluation"
              />
              <MetricCard
                label="Meilleur AUROC"
                value={percent(
                  data.variants.find((v) => v.id === "fusion_retenue")
                    ?.metrics["test_auroc_mean"],
                )}
                icon={TrendingUp}
                description="Fusion retenue, moyenne de 3 seeds"
              />
              <MetricCard
                label="Paramètres du modèle"
                value={(
                  data.variants.find((v) => v.id === "fusion_retenue")
                    ?.metrics["n_params"] ?? 0
                ).toLocaleString("fr-FR")}
                icon={Database}
                description="Nombre de paramètres entraînables"
              />
            </div>

            <SectionCard
              title="Variantes de modèle"
              description="Métriques moyennes sur les seeds enregistrées dans le run evaluation."
              icon={Layers}
            >
              <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
                {data.variants.map((variant) => {
                  const isBest = variant.id === "fusion_retenue";

                  return (
                    <div
                      key={variant.id}
                      className={`rounded-lg border p-4 ${
                        isBest ? "border-primary/50 bg-primary/5" : "bg-muted/20"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <p className="font-mono text-sm font-semibold">
                          {variant.id}
                        </p>
                        {isBest && <StatusBadge tone="success">Meilleure variante</StatusBadge>}
                      </div>
                      <p className="mt-1 min-h-10 text-xs text-muted-foreground">
                        {variant.description}
                      </p>
                      <div className="mt-4 space-y-3">
                        <div className="flex justify-between text-sm">
                          <span className="text-muted-foreground">Accuracy</span>
                          <strong>{percent(variant.metrics["test_accuracy_mean"])}</strong>
                        </div>
                        <div className="flex justify-between text-sm">
                          <span className="text-muted-foreground">F1 macro</span>
                          <strong>{percent(variant.metrics["test_f1_macro_mean"])}</strong>
                        </div>
                        <div className="flex justify-between text-sm">
                          <span className="text-muted-foreground">AUROC</span>
                          <strong>{percent(variant.metrics["test_auroc_mean"])}</strong>
                        </div>
                        <div className="flex justify-between border-t pt-2 text-xs text-muted-foreground">
                          <span>Seeds</span>
                          <span>{variant.metrics["n_seeds"] ?? "—"}</span>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </SectionCard>

            <SectionCard
              title="Comparaison des performances"
              description="Comparaison des métriques moyennes sur le jeu de test."
              icon={BarChart3}
            >
              <div className="h-[320px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} margin={{ top: 12, right: 12, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip formatter={(value) => `${Number(value).toFixed(2)} %`} />
                    <Legend />
                    <Bar dataKey="Accuracy" fill="#64748b" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="F1 macro" fill="#0d9488" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="AUROC" fill="#6366f1" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </SectionCard>

            <div className="grid gap-5 xl:grid-cols-2">
              <SectionCard
                title="Historique des entraînements"
                description={`${runs.length} runs individuels récupérés depuis MLflow.`}
                icon={History}
              >
                <div className="space-y-2">
                  {runs.map((run) => (
                    <button
                      type="button"
                      key={run.run_id}
                      onClick={() => setSelectedRunId(run.run_id)}
                      className={`w-full rounded-lg border p-3 text-left transition-colors hover:bg-muted/50 ${
                        selectedRun?.run_id === run.run_id
                          ? "border-primary bg-primary/5"
                          : "bg-card"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-mono text-sm font-semibold">
                          {run.run_name}
                        </span>
                        <StatusBadge tone={getStatusTone(run.status)}>
                          {run.status}
                        </StatusBadge>
                      </div>
                      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
                        <span>{VARIANT_LABELS[getVariant(run)] ?? getVariant(run)}</span>
                        <span>Seed : {run.params["seed"] ?? "—"}</span>
                        <span>{formatDate(run.start_time)}</span>
                      </div>
                    </button>
                  ))}
                </div>
              </SectionCard>

              <SectionCard
                title="Détails de l'entraînement"
                description="Sélectionnez un run pour examiner ses résultats."
                icon={FileSearch}
              >
                {selectedRun ? (
                  <div className="space-y-4">
                    <div>
                      <p className="font-mono text-sm font-semibold break-all">
                        {selectedRun.run_name}
                      </p>
                      <p className="mt-1 break-all text-xs text-muted-foreground">
                        ID : {selectedRun.run_id}
                      </p>
                      <div className="mt-2">
                        <StatusBadge tone={getStatusTone(selectedRun.status)}>
                          {selectedRun.status}
                        </StatusBadge>
                      </div>
                    </div>

                    <div>
                      <h3 className="mb-2 text-sm font-semibold">Paramètres</h3>
                      <div className="grid grid-cols-2 gap-2">
                        {Object.entries(selectedRun.params).map(([key, value]) => (
                          <div key={key} className="rounded-md bg-muted/40 p-2">
                            <p className="text-xs text-muted-foreground">{key}</p>
                            <p className="mt-1 break-all text-sm font-medium">{value}</p>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div>
                      <h3 className="mb-2 text-sm font-semibold">Métriques du run</h3>
                      <div className="grid grid-cols-2 gap-2">
                        {Object.entries(selectedRun.metrics).map(([key, value]) => (
                          <div key={key} className="rounded-md border p-2">
                            <p className="text-xs text-muted-foreground">{key}</p>
                            <p className="mt-1 text-sm font-semibold">{metric(value)}</p>
                          </div>
                        ))}
                        {Object.keys(selectedRun.metrics).length === 0 && (
                          <p className="text-sm text-muted-foreground">
                            Aucune métrique enregistrée pour ce run.
                          </p>
                        )}
                      </div>
                    </div>

                    <div className="border-t pt-3 text-xs text-muted-foreground">
                      <p>Début : {formatDate(selectedRun.start_time)}</p>
                      <p className="mt-1">Fin : {formatDate(selectedRun.end_time)}</p>
                      <p className="mt-1 break-all">
                        URI des artefacts : {selectedRun.artifact_uri}
                      </p>
                    </div>
                  </div>
                ) : (
                  <p className="text-sm text-muted-foreground">
                    Aucun run disponible.
                  </p>
                )}
              </SectionCard>
            </div>

            <SectionCard
              title="Analyse du masquage des modalités"
              description="AUROC mesuré avec les deux modalités ou après masquage d'une modalité."
              icon={GitCompare}
            >
              <div className="overflow-x-auto">
                <table className="w-full min-w-[520px] text-sm">
                  <thead>
                    <tr className="border-b text-left text-muted-foreground">
                      <th className="px-3 py-3 font-medium">Variante</th>
                      <th className="px-3 py-3 font-medium">Complète</th>
                      <th className="px-3 py-3 font-medium">Image masquée</th>
                      <th className="px-3 py-3 font-medium">Texte masqué</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.variants.filter((v) =>
                      typeof v.metrics["auroc_complet_mean"] === "number"
                    ).map((variant) => (
                      <tr key={variant.id} className="border-b last:border-0">
                        <td className="px-3 py-3 font-medium">{variant.id}</td>
                        <td className="px-3 py-3">{percent(variant.metrics["auroc_complet_mean"])}</td>
                        <td className="px-3 py-3">{percent(variant.metrics["auroc_image_masquée_mean"])}</td>
                        <td className="px-3 py-3">{percent(variant.metrics["auroc_texte_masqué_mean"])}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {data.variants.every((v) =>
                typeof v.metrics["auroc_complet_mean"] !== "number"
              ) && (
                <p className="text-sm text-muted-foreground">
                  Aucune mesure de masquage disponible dans cette expérience.
                </p>
              )}
            </SectionCard>

            <SectionCard
              title="Significativité statistique"
              description="Comparaisons statistiques enregistrées pendant l'évaluation."
              icon={Activity}
            >
              {Object.keys(data.significance).length > 0 ? (
                <div className="grid gap-3 sm:grid-cols-2">
                  {Object.entries(data.significance)
                    .filter(([key]) => key.endsWith(".diff"))
                    .map(([key, value]) => {
                      const prefix = key.slice(0, -5);
                      const pValue = data.significance[`${prefix}.p_value`];
                      const ciLow = data.significance[`${prefix}.ci_low`];
                      const ciHigh = data.significance[`${prefix}.ci_high`];

                      return (
                        <div key={key} className="rounded-lg border p-4">
                          <p className="text-sm font-semibold">{prefix.replaceAll("_", " ")}</p>
                          <p className="mt-2 text-lg font-semibold">{metric(value)}</p>
                          <p className="mt-1 text-xs text-muted-foreground">
                            IC : [{metric(ciLow)}, {metric(ciHigh)}]
                          </p>
                          <p className="mt-1 text-xs text-muted-foreground">
                            p-value : {metric(pValue)}
                          </p>
                          {typeof pValue === "number" && (
                            <StatusBadge tone={pValue < 0.05 ? "success" : "neutral"}>
                              {pValue < 0.05 ? "Significatif" : "Non significatif"}
                            </StatusBadge>
                          )}
                        </div>
                      );
                    })}
                </div>
              ) : (
                <p className="text-sm text-muted-foreground">
                  Aucune comparaison statistique enregistrée.
                </p>
              )}
            </SectionCard>

            <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
              <Clock className="size-3.5" />
              Données chargées depuis l'expérience MLflow : {data.experiment.name}
              <span>•</span>
              Actualisation automatique toutes les 60 secondes
            </div>
          </>
        )}
      </div>
    </>
  );
}


