import { createFileRoute } from "@tanstack/react-router";
import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Check,
  X,
  HelpCircle,
  ListChecks,
  PanelRight,
  RefreshCw,
  Clock,
  Image as ImageIcon,
} from "lucide-react";
import { toast } from "sonner";

import { PageHeader } from "@/components/app/PageHeader";
import { SectionCard } from "@/components/app/SectionCard";
import { EmptyState } from "@/components/app/EmptyState";
import { Button } from "@/components/ui/button";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { pageHead } from "@/lib/page-head";

import {
  getReviews,
  getReviewImageUrl,
  updateReview,
  setGroundTruth,
  type ReviewAction,
  type ReviewFilter,
  type ReviewRecord,
} from "@/services/reviewService";

export const Route = createFileRoute("/revision")({
  head: () =>
    pageHead("Révision humaine", "Espace de révision des contenus signalés par le modèle."),
  component: ReviewPage,
});

const FILTERS = [
  ["all", "Tous"],
  ["pending", "En attente"],
  ["validated", "Validés"],
  ["rejected", "Rejetés"],
  ["check", "À vérifier"],
] as const;

function formatDate(value: string): string {
  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return "Date indisponible";
  }

  return date.toLocaleString("fr-FR");
}

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)} %`;
}

function getStatusLabel(status: string): string {
  const labels: Record<string, string> = {
    pending: "En attente",
    approved: "Validé",
    rejected: "Rejeté",
    verification_requested: "À vérifier",
    not_required: "Non signalé",
  };

  return labels[status] ?? status;
}

function getActionMessage(action: ReviewAction): string {
  const messages: Record<ReviewAction, string> = {
    approved: "Contenu validé.",
    rejected: "Contenu rejeté.",
    verification_requested: "Vérification demandée.",
  };

  return messages[action];
}

function ReviewPage() {
  const [filter, setFilter] = useState<ReviewFilter>("pending");
  const [selectedId, setSelectedId] = useState<number | null>(null);

  const queryClient = useQueryClient();

  const reviewsQuery = useQuery({
    queryKey: ["reviews", filter],
    queryFn: () => getReviews(filter),
  });

  const items = reviewsQuery.data?.items ?? [];

  const selected: ReviewRecord | null =
    items.find((item) => item.id === selectedId) ?? items[0] ?? null;

  const reviewMutation = useMutation({
    mutationFn: ({ id, action }: { id: number; action: ReviewAction }) => updateReview(id, action),

    onSuccess: async (_data, variables) => {
      toast.success(getActionMessage(variables.action));

      await queryClient.invalidateQueries({
        queryKey: ["reviews"],
      });

      await queryClient.invalidateQueries({
        queryKey: ["history"],
      });
    },

    onError: (error) => {
      toast.error(error.message || "Impossible d'enregistrer cette décision.");
    },
  });

  const groundTruthMutation = useMutation({
    mutationFn: ({ id, ground_truth }: { id: number; ground_truth: 0 | 1 }) =>
      setGroundTruth(id, ground_truth),

    onSuccess: async () => {
      toast.success("Annotation de r?f?rence enregistr?e.");

      await queryClient.invalidateQueries({ queryKey: ["reviews"] });
      await queryClient.invalidateQueries({ queryKey: ["history"] });
      await queryClient.invalidateQueries({ queryKey: ["performance"] });
    },

    onError: (error) => {
      toast.error(error.message || "Impossible d'enregistrer l'annotation.");
    },
  });

  function handleGroundTruth(ground_truth: 0 | 1) {
    if (!selected || groundTruthMutation.isPending) {
      return;
    }

    groundTruthMutation.mutate({
      id: selected.id,
      ground_truth,
    });
  }

  const canModerate = selected?.decision === "review_required" && selected?.status === "pending";

  function handleAction(action: ReviewAction) {
    if (!selected || !canModerate || reviewMutation.isPending) {
      return;
    }

    reviewMutation.mutate({
      id: selected.id,
      action,
    });
  }

  return (
    <>
      <PageHeader
        title="Révision humaine"
        description="Consultez les contenus signalés par le modèle et prenez une décision de modération."
      />

      <div className="grid gap-5 lg:grid-cols-5">
        <SectionCard
          className="lg:col-span-2"
          title="File de révision"
          description={`${reviewsQuery.data?.total ?? 0} contenu(s)`}
          icon={ListChecks}
          action={
            <Button
              variant="ghost"
              size="icon"
              onClick={() => reviewsQuery.refetch()}
              disabled={reviewsQuery.isFetching}
              title="Actualiser la file"
            >
              <RefreshCw className={reviewsQuery.isFetching ? "animate-spin" : ""} />
            </Button>
          }
        >
          <ToggleGroup
            type="single"
            value={filter}
            onValueChange={(value) => {
              if (value) {
                setFilter(value as ReviewFilter);
                setSelectedId(null);
              }
            }}
            className="mb-4 flex-wrap justify-start"
            variant="outline"
            size="sm"
          >
            {FILTERS.map(([value, label]) => (
              <ToggleGroupItem key={value} value={value}>
                {label}
              </ToggleGroupItem>
            ))}
          </ToggleGroup>

          {reviewsQuery.isPending ? (
            <EmptyState
              title="Chargement des contenus..."
              description="Récupération des analyses depuis le backend."
              icon={RefreshCw}
            />
          ) : reviewsQuery.isError ? (
            <div className="space-y-3">
              <EmptyState
                title="Impossible de charger les contenus"
                description={reviewsQuery.error.message}
              />
              <Button variant="outline" className="w-full" onClick={() => reviewsQuery.refetch()}>
                <RefreshCw />
                Réessayer
              </Button>
            </div>
          ) : items.length === 0 ? (
            <EmptyState
              title="Aucun contenu dans cette file"
              description={
                filter === "pending"
                  ? "Les analyses signalées par le modèle apparaîtront ici lorsqu'elles nécessiteront une révision humaine."
                  : "Aucune analyse ne correspond à ce filtre pour le moment."
              }
            />
          ) : (
            <div className="max-h-[650px] space-y-3 overflow-y-auto pr-1">
              {items.map((item) => {
                const isSelected = selected?.id === item.id;

                return (
                  <button
                    key={item.id}
                    type="button"
                    aria-pressed={isSelected}
                    onClick={() => setSelectedId(item.id)}
                    className={`flex w-full gap-3 rounded-lg border p-3 text-left transition-colors ${
                      isSelected ? "border-primary bg-accent" : "border-border hover:bg-muted/50"
                    }`}
                  >
                    {item.image_url ? (
                      <img
                        src={getReviewImageUrl(item.image_url)}
                        alt="Contenu à modérer"
                        className="size-16 shrink-0 rounded-md border bg-muted object-cover"
                      />
                    ) : (
                      <div className="flex size-16 shrink-0 items-center justify-center rounded-md border bg-muted text-center text-[10px] text-muted-foreground">
                        Image non fournie
                      </div>
                    )}

                    <div className="min-w-0 flex-1">
                      <div className="mb-1 flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-foreground">
                          Analyse #{item.id}
                        </span>
                        <span className="shrink-0 text-xs font-medium text-primary">
                          {formatPercent(item.probability)}
                        </span>
                      </div>

                      <p className="line-clamp-2 text-sm text-muted-foreground">{item.text}</p>

                      <div className="mt-2 flex items-center gap-1 text-xs text-muted-foreground">
                        <Clock className="size-3" />
                        {formatDate(item.created_at)}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </SectionCard>

        <SectionCard
          className="lg:col-span-3"
          title="Détail du contenu"
          description={
            selected
              ? `Analyse #${selected.id}`
              : "Sélectionnez un contenu dans la file de révision."
          }
          icon={PanelRight}
        >
          {!selected ? (
            <EmptyState
              title={reviewsQuery.isPending ? "Chargement..." : "Aucun contenu sélectionné"}
              description="Sélectionnez un élément de la file pour afficher son image, son texte et la prédiction du modèle."
            />
          ) : (
            <div className="space-y-5">
              <div className="overflow-hidden rounded-lg border bg-muted/30">
                {selected.image_url ? (
                  <img
                    src={getReviewImageUrl(selected.image_url)}
                    alt="Image du contenu analysé"
                    className="max-h-[350px] w-full object-contain"
                  />
                ) : (
                  <div className="flex min-h-48 items-center justify-center text-sm text-muted-foreground">
                    Image non fournie pour cette analyse.
                  </div>
                )}
              </div>

              <div>
                <h3 className="mb-2 text-sm font-semibold text-foreground">Texte associé</h3>
                <p className="whitespace-pre-wrap break-words rounded-lg border bg-muted/30 p-4 text-sm text-foreground">
                  {selected.text}
                </p>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <div className="rounded-lg border p-4">
                  <p className="text-xs text-muted-foreground">Classification du modèle</p>
                  <p className="mt-1 font-semibold text-foreground">
                    {selected.label === 1 ? "Contenu haineux" : "Contenu non haineux"}
                  </p>
                </div>

                <div className="rounded-lg border p-4">
                  <p className="text-xs text-muted-foreground">Probabilité prédite</p>
                  <p className="mt-1 text-xl font-semibold tabular-nums text-foreground">
                    {formatPercent(selected.probability)}
                  </p>
                </div>

                <div className="rounded-lg border p-4">
                  <p className="text-xs text-muted-foreground">Seuil de décision</p>
                  <p className="mt-1 font-semibold text-foreground">
                    {formatPercent(selected.threshold)}
                  </p>
                </div>

                <div className="rounded-lg border p-4">
                  <p className="text-xs text-muted-foreground">Statut de révision</p>
                  <p className="mt-1 font-semibold text-foreground">
                    {getStatusLabel(selected.status)}
                  </p>
                </div>
              </div>

              <div className="rounded-lg bg-muted/40 p-4">
                <div className="flex items-center gap-2 text-sm font-medium text-foreground">
                  <ImageIcon className="size-4" />
                  Informations du modèle
                </div>
                <p className="mt-2 text-xs text-muted-foreground">Modèle : {selected.model_name}</p>
                <p className="mt-1 text-xs text-muted-foreground">
                  Version : {selected.model_version}
                </p>
                <p className="mt-1 text-xs text-muted-foreground">
                  Date d'analyse : {formatDate(selected.created_at)}
                </p>
              </div>

              {selected.review_note && (
                <div className="rounded-lg border p-4">
                  <p className="text-sm font-semibold text-foreground">Note de révision</p>
                  <p className="mt-1 whitespace-pre-wrap text-sm text-muted-foreground">
                    {selected.review_note}
                  </p>
                </div>
              )}

              <div className="border-t pt-4">
                <p className="mb-2 text-sm font-semibold text-foreground">
                  Annotation de reference
                </p>
                <p className="mb-3 text-xs text-muted-foreground">
                  Indiquez la veritable classe du contenu pour evaluer les performances du modele.
                </p>

                <p className="mb-3 text-sm">
                  Etiquette actuelle :{" "}
                  <span className="font-semibold">
                    {selected.ground_truth === null
                      ? "Non annote"
                      : selected.ground_truth === 1
                        ? "Haineux"
                        : "Non haineux"}
                  </span>
                </p>

                <div className="flex flex-wrap gap-2">
                  <Button
                    variant={selected.ground_truth === 0 ? "default" : "outline"}
                    disabled={groundTruthMutation.isPending}
                    onClick={() => handleGroundTruth(0)}
                  >
                    <Check />
                    Non haineux (0)
                  </Button>

                  <Button
                    variant={selected.ground_truth === 1 ? "default" : "outline"}
                    disabled={groundTruthMutation.isPending}
                    onClick={() => handleGroundTruth(1)}
                  >
                    <X />
                    Haineux (1)
                  </Button>
                </div>
              </div>

              <div className="border-t pt-4">
                <p className="mb-3 text-sm font-semibold text-foreground">Décision du modérateur</p>

                {!canModerate && (
                  <p className="mb-3 text-xs text-muted-foreground">
                    Ce contenu ne nécessite plus de décision de modération.
                  </p>
                )}

                <div className="flex flex-wrap gap-2">
                  <Button
                    disabled={!canModerate || reviewMutation.isPending}
                    onClick={() => handleAction("approved")}
                  >
                    <Check />
                    Valider
                  </Button>

                  <Button
                    variant="destructive"
                    disabled={!canModerate || reviewMutation.isPending}
                    onClick={() => handleAction("rejected")}
                  >
                    <X />
                    Rejeter
                  </Button>

                  <Button
                    variant="outline"
                    disabled={!canModerate || reviewMutation.isPending}
                    onClick={() => handleAction("verification_requested")}
                  >
                    <HelpCircle />
                    Demander une vérification
                  </Button>
                </div>
              </div>
            </div>
          )}
        </SectionCard>
      </div>
    </>
  );
}
