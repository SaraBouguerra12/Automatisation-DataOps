import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { UploadCloud, X, RefreshCw, Loader2, AlertCircle, FileText, Image as ImageIcon, Gauge } from "lucide-react";
import { PageHeader } from "@/components/app/PageHeader";
import { SectionCard } from "@/components/app/SectionCard";
import { StatusBadge } from "@/components/app/StatusBadge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import { pageHead } from "@/lib/page-head";
import { cn } from "@/lib/utils";
import { canSubmitAnalysis, formatBytes, MAX_TEXT_LENGTH, validateImageFile } from "@/lib/moderation-validation";
import { predictModeration, type ModerationResult } from "@/services/moderationService";
import { isApiConfigured } from "@/services/api";

export const Route = createFileRoute("/moderation")({
  head: () => pageHead("Modération", "Analysez une image et son texte avec le modèle multimodal."),
  component: ModerationPage,
});

function ModerationPage() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const mutation = useMutation({ mutationFn: (v: { file: File; text: string }) => predictModeration(v.file, v.text) });

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  const pick = (f: File | undefined) => {
    if (!f) return;
    const err = validateImageFile(f);
    setFileError(err);
    if (err) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    mutation.reset();
  };
  const remove = () => { setFile(null); setPreview(null); setFileError(null); mutation.reset(); };
  const ready = canSubmitAnalysis(file, text);

  return (
    <>
      <PageHeader title="Modération" description="Fournissez une image et le texte associé. Les deux modalités sont analysées ensemble par le modèle." />
      <div className="grid gap-5 lg:grid-cols-5">
        <div className="space-y-5 lg:col-span-3">
          <SectionCard title="Image" icon={ImageIcon} description="JPG, JPEG, PNG ou WEBP — 10 Mo maximum.">
            <input ref={inputRef} type="file" accept=".jpg,.jpeg,.png,.webp" className="sr-only" aria-label="Choisir une image"
              onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
            {file && preview ? (
              <div className="space-y-3">
                <div className="overflow-hidden rounded-lg border bg-muted/40">
                  <img src={preview} alt="Aperçu de l'image importée" className="mx-auto max-h-80 object-contain" />
                </div>
                <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-3">
                  <div className="min-w-0">
                    <p className="truncate text-sm font-medium">{file.name}</p>
                    <p className="text-xs text-muted-foreground">{formatBytes(file.size)}</p>
                  </div>
                  <div className="flex gap-2">
                    <Button variant="outline" size="sm" onClick={() => inputRef.current?.click()}><RefreshCw /> Remplacer</Button>
                    <Button variant="ghost" size="sm" onClick={remove}><X /> Retirer</Button>
                  </div>
                </div>
              </div>
            ) : (
              <button type="button" onClick={() => inputRef.current?.click()}
                onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => { e.preventDefault(); setDragging(false); pick(e.dataTransfer.files[0]); }}
                className={cn("flex w-full flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-12 text-center transition-colors",
                  dragging ? "border-primary bg-accent" : "border-input bg-muted/30 hover:bg-muted/60")}>
                <UploadCloud className="size-8 text-primary" />
                <span className="mt-3 text-sm font-medium">Glissez-déposez une image ici</span>
                <span className="mt-1 text-sm text-muted-foreground">ou cliquez pour parcourir vos fichiers</span>
              </button>
            )}
            {fileError && <p role="alert" className="mt-3 flex items-center gap-2 text-sm text-destructive"><AlertCircle className="size-4" />{fileError}</p>}
          </SectionCard>

          <SectionCard title="Texte" icon={FileText}>
            <Label htmlFor="post-text">Texte de la publication</Label>
            <Textarea id="post-text" value={text} maxLength={MAX_TEXT_LENGTH} rows={6} className="mt-2 resize-y"
              placeholder="Saisissez la légende ou le contenu de la publication à analyser…"
              onChange={(e) => { setText(e.target.value); mutation.reset(); }} />
            <p className="mt-2 text-right text-xs text-muted-foreground">{text.length} / {MAX_TEXT_LENGTH} caractères</p>
          </SectionCard>

          <div className="grid gap-2 sm:flex sm:items-center sm:justify-between">
            <p className="text-sm text-muted-foreground">
              {ready ? "Prêt pour l'analyse." : "Ajoutez une image et un texte pour lancer l'analyse."}
            </p>
            <Button size="lg" disabled={!ready || mutation.isPending}
              onClick={() => file && mutation.mutate({ file, text })}>
              {mutation.isPending && <Loader2 className="animate-spin" />}
              {mutation.isPending ? "Analyse en cours…" : "Analyser le contenu"}
            </Button>
          </div>
        </div>

        <div className="lg:col-span-2">
          <SectionCard title="Résultats" icon={Gauge} className="lg:sticky lg:top-20">
            <ResultsPanel pending={mutation.isPending} error={mutation.error} result={mutation.data ?? null} />
          </SectionCard>
        </div>
      </div>
    </>
  );
}

function ResultsPanel({ pending, error, result }: { pending: boolean; error: Error | null; result: ModerationResult | null }) {
  const rows: [string, string][] = [];
  if (result) {
    rows.push(["Classe prédite", result.label]);
    if (result.probability != null) rows.push(["Probabilité", `${(result.probability * 100).toFixed(1)} %`]);
    if (result.threshold != null) rows.push(["Seuil de décision", result.threshold.toFixed(2)]);
    if (result.decision) rows.push(["Décision finale", result.decision]);
    if (result.modelName) rows.push(["Modèle", `${result.modelName}${result.modelVersion ? ` (${result.modelVersion})` : ""}`]);
  }
  return (
    <div className="space-y-4">
      {pending && <p className="flex items-center gap-2 text-sm text-muted-foreground"><Loader2 className="size-4 animate-spin" />Analyse en cours par le modèle…</p>}
      {error && !pending && (
        <div role="alert" className="flex gap-2 rounded-lg border border-destructive/30 bg-destructive/5 p-3 text-sm text-destructive">
          <AlertCircle className="mt-0.5 size-4 shrink-0" />{error.message}
        </div>
      )}
      {!result && !pending && !error && (
        <p className="rounded-lg bg-muted/50 p-4 text-sm text-muted-foreground">
          Les résultats apparaîtront ici après connexion au modèle.
          {!isApiConfigured() && " Le backend n'est pas encore configuré."}
        </p>
      )}
      {result && (
        <StatusBadge tone={result.label === "Contenu haineux" ? "danger" : "success"}>{result.label}</StatusBadge>
      )}
      {rows.length > 0 && <dl className="divide-y rounded-lg border">
        {rows.map(([k, v]) => (
          <div key={k} className="grid grid-cols-[minmax(0,1fr)_auto] gap-3 px-4 py-2.5 text-sm">
            <dt className="text-muted-foreground">{k}</dt><dd className="font-medium">{v}</dd>
          </div>
        ))}
      </dl>}
    </div>
  );
}
