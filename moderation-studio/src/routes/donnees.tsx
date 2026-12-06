import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import {
  Image as ImageIcon,
  Type,
  Database,
  Workflow,
  ShieldCheck,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  RefreshCw,
  Layers3,
  FileCheck,
} from "lucide-react";
import { PageHeader } from "@/components/app/PageHeader";
import { SectionCard } from "@/components/app/SectionCard";
import { StatusBadge } from "@/components/app/StatusBadge";
import { Button } from "@/components/ui/button";
import { getDataQuality } from "@/services/dataService";
import { pageHead } from "@/lib/page-head";

export const Route = createFileRoute("/donnees")({
  head: () =>
    pageHead(
      "Données et qualité",
      "Qualité et validation du jeu de données multimodal.",
    ),
  component: DataPage,
});

const numberFormat = new Intl.NumberFormat("fr-FR");

function formatNumber(value: number) {
  return numberFormat.format(value);
}

function percentage(value: number, total: number) {
  return total > 0 ? `${((value / total) * 100).toFixed(1)} %` : "—";
}

function Metric({
  label,
  value,
  description,
  icon: Icon,
}: {
  label: string;
  value: string;
  description: string;
  icon: typeof Database;
}) {
  return (
    <div className="rounded-xl border bg-card p-5">
      <div className="flex items-center justify-between gap-3">
        <p className="text-sm text-muted-foreground">{label}</p>
        <Icon className="h-5 w-5 text-muted-foreground" />
      </div>
      <p className="mt-3 text-2xl font-semibold tracking-tight">{value}</p>
      <p className="mt-1 text-xs text-muted-foreground">{description}</p>
    </div>
  );
}

function DistributionTable({
  title,
  rows,
}: {
  title: string;
  rows: Array<{
    source: string;
    split: string;
    label: string;
    count: number;
  }>;
}) {
  return (
    <div className="space-y-3">
      <h3 className="text-sm font-semibold">{title}</h3>
      <div className="overflow-x-auto rounded-lg border">
        <table className="w-full text-sm">
          <thead className="bg-muted/50 text-left text-muted-foreground">
            <tr>
              <th className="px-3 py-2 font-medium">Ensemble</th>
              <th className="px-3 py-2 font-medium">Classe</th>
              <th className="px-3 py-2 text-right font-medium">Volume</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr
                key={`${row.source}-${row.split}-${row.label}-${index}`}
                className="border-t"
              >
                <td className="px-3 py-2">{row.split}</td>
                <td className="px-3 py-2">
                  {row.label === "hate"
                    ? "Haine"
                    : row.label === "non_hate"
                      ? "Non haine"
                      : row.label === "negative"
                        ? "Négatif"
                        : row.label === "positive"
                          ? "Positif"
                          : "Non annoté"}
                </td>
                <td className="px-3 py-2 text-right font-medium tabular-nums">
                  {formatNumber(row.count)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function DataPage() {
  const query = useQuery({
    queryKey: ["data-quality"],
    queryFn: getDataQuality,
    retry: 1,
    refetchInterval: 60000,
  });

  const data = query.data;

  if (query.isPending) {
    return (
      <>
        <PageHeader
          title="Données et qualité"
          description="Suivi du jeu de données multimodal et de sa validation."
        />
        <div className="flex items-center gap-3 rounded-xl border p-6 text-sm text-muted-foreground">
          <RefreshCw className="h-5 w-5 animate-spin" />
          Chargement des rapports réels du dataset...
        </div>
      </>
    );
  }

  if (query.isError || !data) {
    return (
      <>
        <PageHeader
          title="Données et qualité"
          description="Suivi du jeu de données multimodal et de sa validation."
        />
        <div className="rounded-xl border border-destructive/30 p-6">
          <div className="flex items-center gap-3">
            <AlertTriangle className="h-5 w-5 text-destructive" />
            <p className="font-medium">Données indisponibles</p>
          </div>
          <p className="mt-2 text-sm text-muted-foreground">
            Impossible de charger le rapport. Vérifiez que FastAPI est démarré
            et que la route /data/quality est accessible.
          </p>
          <Button
            className="mt-4"
            variant="outline"
            onClick={() => void query.refetch()}
          >
            <RefreshCw className="mr-2 h-4 w-4" />
            Réessayer
          </Button>
        </div>
      </>
    );
  }

  const counters = data.preprocessing.counters;
  const rawSentiment = counters.find(
    (item) => item.source === "sentiment140" && item.kind === "raw",
  );
  const rejectedSentiment = counters
    .filter(
      (item) => item.source === "sentiment140" && item.kind === "rejected",
    )
    .reduce((sum, item) => sum + item.n, 0);
  const notSampled = counters.find(
    (item) => item.source === "sentiment140" && item.kind === "not_sampled",
  );

  return (
    <>
      <PageHeader
        title="Données et qualité"
        description="Suivi du jeu de données multimodal utilisé pour l'entraînement et l'évaluation."
      />

      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <StatusBadge tone="success">
            <CheckCircle2 className="mr-1 inline h-3.5 w-3.5" />
            Backend connecté
          </StatusBadge>
          <StatusBadge tone={data.validation.status === "PASS" ? "success" : "warning"}>
            Validation {data.validation.status}
          </StatusBadge>
        </div>
        <Button
          size="sm"
          variant="outline"
          onClick={() => void query.refetch()}
          disabled={query.isFetching}
        >
          <RefreshCw className={`mr-2 h-4 w-4 ${query.isFetching ? "animate-spin" : ""}`} />
          Actualiser
        </Button>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Metric
          label="Échantillons du manifeste"
          value={formatNumber(data.dataset.manifest_rows)}
          description="Volume total traité"
          icon={Database}
        />
        <Metric
          label="Images"
          value={formatNumber(data.images.total)}
          description="Source Hateful Memes"
          icon={ImageIcon}
        />
        <Metric
          label="Textes"
          value={formatNumber(data.text.total)}
          description="Source Sentiment140"
          icon={Type}
        />
        <Metric
          label="Tests réussis"
          value={`${data.quality.passed}/${data.quality.tests_total}`}
          description={`${data.quality.failed} échec · ${data.quality.warnings} avertissement`}
          icon={ShieldCheck}
        />
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-2">
        <SectionCard
          title="Jeu de données d'images"
          description="Source Hateful Memes · données image et texte."
          icon={ImageIcon}
        >
          <div className="space-y-3">
            <div className="flex items-baseline justify-between">
              <span className="text-sm text-muted-foreground">Images traitées</span>
              <strong className="text-xl">{formatNumber(data.images.total)}</strong>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-muted">
              <div className="h-full w-full rounded-full bg-primary" />
            </div>
            <div className="grid grid-cols-2 gap-3 text-sm">
              <div className="rounded-lg bg-muted/40 p-3">
                <p className="text-muted-foreground">Dimension minimale</p>
                <p className="mt-1 font-semibold">
                  {data.images.minimum_side_pixels} px
                </p>
              </div>
              <div className="rounded-lg bg-muted/40 p-3">
                <p className="text-muted-foreground">Images trop petites</p>
                <p className="mt-1 font-semibold">{data.images.below_minimum}</p>
              </div>
            </div>
            <p className="text-xs text-muted-foreground">
              Formats détaillés : non fournis par le rapport de qualité.
            </p>
          </div>
        </SectionCard>

        <SectionCard
          title="Jeu de données textuel"
          description="Source Sentiment140 · classification de sentiment."
          icon={Type}
        >
          <div className="mb-4 flex items-baseline justify-between">
            <span className="text-sm text-muted-foreground">Textes retenus</span>
            <strong className="text-xl">{formatNumber(data.text.total)}</strong>
          </div>
          <DistributionTable
            title="Répartition par ensemble et classe"
            rows={data.text.distributions}
          />
        </SectionCard>

        <SectionCard
          title="Répartition Hateful Memes"
          description="Classification de haine sur les données annotées."
          icon={Layers3}
        >
          <DistributionTable
            title="Répartition par ensemble et classe"
            rows={data.images.distributions}
          />
        </SectionCard>

        <SectionCard
          title="Prétraitement"
          description="Compteurs issus des journaux du pipeline."
          icon={Workflow}
        >
          <div className="space-y-3">
            <div className="flex justify-between gap-3 text-sm">
              <span className="text-muted-foreground">Sentiment140 brut</span>
              <strong>{formatNumber(rawSentiment?.n ?? 0)}</strong>
            </div>
            <div className="flex justify-between gap-3 text-sm">
              <span className="text-muted-foreground">Rejets enregistrés</span>
              <strong>{formatNumber(rejectedSentiment)}</strong>
            </div>
            <div className="flex justify-between gap-3 text-sm">
              <span className="text-muted-foreground">Non échantillonnés</span>
              <strong>{formatNumber(notSampled?.n ?? 0)}</strong>
            </div>
            <div className="border-t pt-3">
              <p className="mb-2 text-sm font-medium">Étapes du pipeline</p>
              {data.preprocessing.events.map((event, index) => (
                <div
                  key={`${event.step}-${event.source ?? ""}-${index}`}
                  className="flex items-center justify-between gap-3 border-b py-2 last:border-0"
                >
                  <div>
                    <p className="text-sm font-medium">
                      {event.step.replaceAll("_", " ")}
                    </p>
                    <p className="text-xs text-muted-foreground">
                      {event.source ?? "Pipeline"}
                    </p>
                  </div>
                  <span className="text-sm text-muted-foreground">
                    {event.kept !== undefined
                      ? `${formatNumber(event.kept)} conservés`
                      : event.rows !== undefined
                        ? `${formatNumber(event.rows)} lignes`
                        : event.status ?? "Journal"}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </SectionCard>

        <SectionCard
          title="Modalités du dataset"
          description="Distinction entre données multimodales et données textuelles."
          icon={Layers3}
        >
          <div className="space-y-4">
            <div className="rounded-lg border p-4">
              <div className="flex items-center justify-between gap-3">
                <span className="text-sm font-medium">Image + texte</span>
                <strong>{formatNumber(data.modalities.image_and_text)}</strong>
              </div>
              <div className="mt-2 h-2 overflow-hidden rounded-full bg-muted">
                <div
                  className="h-full rounded-full bg-primary"
                  style={{
                    width: percentage(
                      data.modalities.image_and_text,
                      data.dataset.manifest_rows,
                    ),
                  }}
                />
              </div>
              <p className="mt-1 text-xs text-muted-foreground">
                Hateful Memes · source multimodale
              </p>
            </div>
            <div className="rounded-lg border p-4">
              <div className="flex items-center justify-between gap-3">
                <span className="text-sm font-medium">Texte seul</span>
                <strong>{formatNumber(data.modalities.text_only)}</strong>
              </div>
              <div className="mt-2 h-2 overflow-hidden rounded-full bg-muted">
                <div
                  className="h-full rounded-full bg-sky-600"
                  style={{
                    width: percentage(
                      data.modalities.text_only,
                      data.dataset.manifest_rows,
                    ),
                  }}
                />
              </div>
              <p className="mt-1 text-xs text-muted-foreground">
                Sentiment140 · absence d'image prévue par la source
              </p>
            </div>
            <div className="flex items-center justify-between border-t pt-3 text-sm">
              <span className="text-muted-foreground">Textes manquants</span>
              <strong>{formatNumber(data.modalities.without_text)}</strong>
            </div>
            <p className="text-xs text-muted-foreground">
              Les deux sources ont des tâches différentes. Les textes seuls ne
              sont donc pas considérés comme des images manquantes.
            </p>
          </div>
        </SectionCard>

        <SectionCard
          title="Indicateurs de qualité"
          description="Résultats des contrôles automatisés du manifeste."
          icon={FileCheck}
        >
          <div className="grid grid-cols-3 gap-2 text-center">
            <div className="rounded-lg bg-emerald-500/10 p-3">
              <p className="text-xl font-semibold text-emerald-600">
                {data.quality.passed}
              </p>
              <p className="text-xs text-muted-foreground">Réussis</p>
            </div>
            <div className="rounded-lg bg-destructive/10 p-3">
              <p className="text-xl font-semibold text-destructive">
                {data.quality.failed}
              </p>
              <p className="text-xs text-muted-foreground">Échecs</p>
            </div>
            <div className="rounded-lg bg-amber-500/10 p-3">
              <p className="text-xl font-semibold text-amber-600">
                {data.quality.warnings}
              </p>
              <p className="text-xs text-muted-foreground">Alertes</p>
            </div>
          </div>
          <div className="mt-4 space-y-2 text-sm">
            <p className="flex justify-between gap-3">
              <span className="text-muted-foreground">Images trop petites</span>
              <strong>{data.images.below_minimum}</strong>
            </p>
            <p className="flex justify-between gap-3">
              <span className="text-muted-foreground">Lignes du manifeste</span>
              <strong>{formatNumber(data.quality.manifest_rows)}</strong>
            </p>
            {data.preprocessing.alignment.map((item) => (
              <p key={item.step} className="flex justify-between gap-3">
                <span className="text-muted-foreground">Groupes alignés</span>
                <strong>{formatNumber(item.n_groups)}</strong>
              </p>
            ))}
          </div>
        </SectionCard>

        <SectionCard
          title="Statut de validation"
          description="Détail des tests exécutés par le pipeline."
          icon={ShieldCheck}
        >
          <div className="mb-4 flex items-center gap-2">
            {data.validation.status === "PASS" ? (
              <CheckCircle2 className="h-5 w-5 text-emerald-600" />
            ) : (
              <AlertTriangle className="h-5 w-5 text-amber-600" />
            )}
            <span className="font-semibold">
              {data.validation.status === "PASS"
                ? "Tous les contrôles sont validés"
                : "Validation à vérifier"}
            </span>
          </div>
          <div className="max-h-[420px] space-y-2 overflow-y-auto pr-1">
            {data.quality.tests.map((test, index) => (
              <div
                key={`${test.name}-${index}`}
                className="flex items-start justify-between gap-3 rounded-lg border p-3"
              >
                <div className="min-w-0">
                  <p className="text-sm font-medium">
                    <span className="mr-2 text-muted-foreground">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    {test.name}
                  </p>
                  {test.detail && (
                    <p className="mt-1 break-words text-xs text-muted-foreground">
                      {test.detail}
                    </p>
                  )}
                </div>
                {test.status === "PASS" ? (
                  <StatusBadge tone="success">
                    <CheckCircle2 className="mr-1 inline h-3 w-3" />
                    PASS
                  </StatusBadge>
                ) : test.status === "FAIL" ? (
                  <StatusBadge tone="danger">
                    <XCircle className="mr-1 inline h-3 w-3" />
                    FAIL
                  </StatusBadge>
                ) : (
                  <StatusBadge tone="warning">
                    <AlertTriangle className="mr-1 inline h-3 w-3" />
                    {test.status}
                  </StatusBadge>
                )}
              </div>
            ))}
          </div>
        </SectionCard>
      </div>

      <p className="mt-5 text-xs text-muted-foreground">
        Sources : rapports de qualité, manifeste et journaux du pipeline de
        prétraitement. Actualisation automatique toutes les 60 secondes.
      </p>
    </>
  );
}
