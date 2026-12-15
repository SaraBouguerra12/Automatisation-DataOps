
"""Tâche 5 — Évaluation rigoureuse du modèle multimodal.

- Seuil sélectionné sur validation uniquement.
- Évaluation finale sur test.
- Analyse des erreurs et calibration.
- Intervalles de confiance bootstrap.
- Comparaison des trois graines.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

from src.models.multimodal import build_model
from src.train import make_loader_ex, models_dir
from src.data.dataset import model_inputs


ROOT = Path(__file__).resolve().parents[2]
FEATURES_DIR = ROOT / "data" / "features"
REPORT_DIR = ROOT / "reports" / "task5"
PLOTS_DIR = REPORT_DIR / "plots"
VARIANT = "fusion_retenue"
SEEDS = [1, 2, 3]
DEVICE = "cpu"
N_BOOT = 1000


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def choose_threshold(y, logits):
    """Choisit le seuil maximisant le F1 sur validation."""
    probs = sigmoid(logits)
    thresholds = np.linspace(0.05, 0.95, 181)

    scores = [
        f1_score(y, (probs >= threshold).astype(int), zero_division=0)
        for threshold in thresholds
    ]

    best_idx = int(np.argmax(scores))
    return float(thresholds[best_idx])


@torch.no_grad()
def predict_detailed(model, loader):
    """Récupère les logits et les sorties auxiliaires."""
    model.eval()

    logits = []
    logits_img = []
    logits_txt = []
    labels = []
    ids = []
    gates = []

    for batch in loader:
        inputs = {
            key: value.to(DEVICE)
            for key, value in model_inputs(batch).items()
        }

        output = model(**inputs)

        logits.extend(output["logit"].cpu().numpy().reshape(-1))
        labels.extend(batch["y"].numpy().reshape(-1))
        ids.extend(batch["sample_id"])

        if output.get("logit_i") is not None:
            logits_img.extend(output["logit_i"].cpu().numpy().reshape(-1))

        if output.get("logit_t") is not None:
            logits_txt.extend(output["logit_t"].cpu().numpy().reshape(-1))

        if output.get("gate") is not None:
            gates.append(output["gate"].cpu().numpy())

    return {
        "logits": np.asarray(logits),
        "y": np.asarray(labels).astype(int),
        "ids": ids,
        "logits_img": np.asarray(logits_img),
        "logits_txt": np.asarray(logits_txt),
        "gates": np.concatenate(gates, axis=0) if gates else None,
    }


def bootstrap_ci(y, probs, metric_fn, n_boot=N_BOOT, seed=42):
    """IC percentile à 95 % par rééchantillonnage des exemples."""
    rng = np.random.default_rng(seed)
    values = []

    for _ in range(n_boot):
        indices = rng.integers(0, len(y), len(y))
        y_sample = y[indices]

        if len(np.unique(y_sample)) < 2:
            continue

        try:
            values.append(metric_fn(y_sample, probs[indices]))
        except ValueError:
            continue

    if not values:
        return [None, None]

    return [
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    ]


def evaluate_metrics(y, logits, threshold):
    probs = sigmoid(logits)
    predictions = (probs >= threshold).astype(int)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "auroc": float(roc_auc_score(y, probs)),
        "average_precision": float(average_precision_score(y, probs)),
        "brier_score": float(brier_score_loss(y, probs)),
        "confusion_matrix": confusion_matrix(y, predictions).tolist(),
        "classification_report": classification_report(
            y,
            predictions,
            labels=[0, 1],
            target_names=["non_hate", "hate"],
            output_dict=True,
            zero_division=0,
        ),
    }

    metrics["auroc_ci95"] = bootstrap_ci(
        y, probs, roc_auc_score
    )
    metrics["average_precision_ci95"] = bootstrap_ci(
        y, probs, average_precision_score
    )
    metrics["f1_ci95"] = bootstrap_ci(
        y,
        probs,
        lambda yy, pp: f1_score(
            yy, (pp >= threshold).astype(int), zero_division=0
        ),
    )

    return metrics, probs, predictions


def save_plots(all_results, y, probs, predictions):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Matrice de confusion
    cm = confusion_matrix(y, predictions)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Non haineux", "Haineux"])
    ax.set_yticks([0, 1], ["Non haineux", "Haineux"])
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vérité terrain")
    ax.set_title("Matrice de confusion — fusion retenue")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Courbe ROC
    fpr, tpr, _ = roc_curve(y, probs)
    auc = roc_auc_score(y, probs)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUROC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title("Courbe ROC — fusion retenue")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_curve.png", dpi=160)
    plt.close(fig)

    # Courbe précision-rappel
    precision, recall, _ = precision_recall_curve(y, probs)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision)
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Précision")
    ax.set_title("Courbe précision-rappel")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "precision_recall_curve.png", dpi=160)
    plt.close(fig)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(ROOT / "configs" / "model.yaml", encoding="utf-8") as file:
        model_cfg = yaml.safe_load(file)

    batch_size = model_cfg["data"]["batch_size"]

    val_loader = make_loader_ex(
        "val", FEATURES_DIR, batch_size, False
    )
    test_loader = make_loader_ex(
        "test", FEATURES_DIR, batch_size, False
    )

    results = {}
    detailed_test = []

    print("\n===== TÂCHE 5 : ÉVALUATION RIGOUREUSE =====")

    for seed in SEEDS:
        checkpoint = models_dir() / f"{VARIANT}_seed{seed}.pt"

        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint absent : {checkpoint}")

        print(f"\n--- Évaluation seed {seed} ---")

        model = build_model(model_cfg, VARIANT).to(DEVICE)
        checkpoint_data = torch.load(
            checkpoint, map_location=DEVICE, weights_only=False
        )
        model.load_state_dict(checkpoint_data["state_dict"])
        model.eval()

        val_output = predict_detailed(model, val_loader)
        threshold = choose_threshold(
            val_output["y"], val_output["logits"]
        )

        test_output = predict_detailed(model, test_loader)

        metrics, probs, predictions = evaluate_metrics(
            test_output["y"],
            test_output["logits"],
            threshold,
        )

        results[f"seed_{seed}"] = metrics

        print(
            f"Seuil validation : {threshold:.3f} | "
            f"AUROC test : {metrics['auroc']:.4f} | "
            f"F1 test : {metrics['f1']:.4f}"
        )

        if seed == 2:
            save_plots(results, test_output["y"], probs, predictions)

            test_index = pd.read_parquet(
                FEATURES_DIR / "test_index.parquet"
            )

            error_df = test_index.copy()
            error_df["probability_hate"] = probs
            error_df["prediction"] = predictions
            error_df["error_type"] = "correct"

            error_df.loc[
                (error_df["hate_binary"] == 0)
                & (error_df["prediction"] == 1),
                "error_type",
            ] = "false_positive"

            error_df.loc[
                (error_df["hate_binary"] == 1)
                & (error_df["prediction"] == 0),
                "error_type",
            ] = "false_negative"

            error_df.to_csv(
                REPORT_DIR / "error_analysis_seed2.csv",
                index=False,
                encoding="utf-8-sig",
            )

            print("\nClassification report :")
            print(
                classification_report(
                    test_output["y"],
                    predictions,
                    target_names=["Non haineux", "Haineux"],
                    zero_division=0,
                )
            )

        detailed_test.append({
            "seed": seed,
            "threshold": threshold,
            "auroc": metrics["auroc"],
            "f1": metrics["f1"],
            "average_precision": metrics["average_precision"],
        })

        del model

    # Résumé multi-graines
    summary = {}

    for metric in ["accuracy", "precision", "recall", "f1", "auroc",
                   "average_precision", "brier_score"]:
        values = [results[f"seed_{s}"][metric] for s in SEEDS]
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "per_seed": values,
        }

    output = {
        "model": VARIANT,
        "device": DEVICE,
        "n_seeds": len(SEEDS),
        "bootstrap_replicates": N_BOOT,
        "results_per_seed": results,
        "summary_across_seeds": summary,
        "interpretation": (
            "Les IC bootstrap quantifient l'incertitude liée aux exemples "
            "du test pour chaque modèle entraîné. L'écart-type entre graines "
            "mesure séparément la variabilité liée à l'entraînement."
        ),
    }

    with open(
        REPORT_DIR / "evaluation_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    pd.DataFrame(detailed_test).to_csv(
        REPORT_DIR / "seed_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n===== RÉSUMÉ MULTI-GRAINES =====")

    for metric, values in summary.items():
        print(
            f"{metric:20} : "
            f"{values['mean']:.4f} ± {values['std']:.4f}"
        )

    print("\nRésultats enregistrés dans :", REPORT_DIR)


if __name__ == "__main__":
    main()
