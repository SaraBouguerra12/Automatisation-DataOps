
"""Tâche 5 — Calibration des probabilités du modèle multimodal."""

import json
from pathlib import Path

import numpy as np
import torch
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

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
N_BINS = 10


@torch.no_grad()
def predict_probabilities(model, loader):
    model.eval()
    probabilities = []
    labels = []

    for batch in loader:
        inputs = {
            key: value.to(DEVICE)
            for key, value in model_inputs(batch).items()
        }

        output = model(**inputs)
        logits = output["logit"].cpu().numpy().reshape(-1)

        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))

        probabilities.extend(probs)
        labels.extend(batch["y"].numpy().reshape(-1))

    return np.asarray(labels).astype(int), np.asarray(probabilities)


def expected_calibration_error(y, probabilities, n_bins=N_BINS):
    """ECE avec des intervalles de probabilité de largeur égale."""
    boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    details = []

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (
                (probabilities >= boundaries[i])
                & (probabilities <= boundaries[i + 1])
            )
        else:
            mask = (
                (probabilities >= boundaries[i])
                & (probabilities < boundaries[i + 1])
            )

        count = int(mask.sum())

        if count == 0:
            continue

        mean_probability = float(probabilities[mask].mean())
        observed_frequency = float(y[mask].mean())

        gap = abs(mean_probability - observed_frequency)
        ece += (count / len(y)) * gap

        details.append({
            "bin": i + 1,
            "count": count,
            "mean_probability": mean_probability,
            "observed_frequency": observed_frequency,
            "absolute_gap": gap,
        })

    return float(ece), details


def plot_calibration(all_results):
    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Calibration parfaite",
    )

    for seed, result in all_results.items():
        y = np.asarray(result["labels"])
        probs = np.asarray(result["probabilities"])

        observed, predicted = calibration_curve(
            y,
            probs,
            n_bins=N_BINS,
            strategy="uniform",
        )

        ax.plot(
            predicted,
            observed,
            marker="o",
            label=f"Seed {seed} (ECE={result['ece']:.4f})",
        )

    ax.set_xlabel("Probabilité moyenne prédite")
    ax.set_ylabel("Fréquence réelle de la classe haineuse")
    ax.set_title("Courbes de calibration — Fusion retenue")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        PLOTS_DIR / "calibration_curves.png",
        dpi=160,
    )
    plt.close(fig)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(ROOT / "configs" / "model.yaml", encoding="utf-8") as file:
        model_cfg = yaml.safe_load(file)

    batch_size = model_cfg["data"]["batch_size"]

    test_loader = make_loader_ex(
        "test",
        FEATURES_DIR,
        batch_size,
        shuffle=False,
    )

    all_results = {}

    print("\n===== TÂCHE 5 : CALIBRATION =====")

    for seed in SEEDS:
        checkpoint = models_dir() / f"{VARIANT}_seed{seed}.pt"

        print(f"\n--- Calibration seed {seed} ---")

        model = build_model(model_cfg, VARIANT).to(DEVICE)

        checkpoint_data = torch.load(
            checkpoint,
            map_location=DEVICE,
            weights_only=False,
        )

        model.load_state_dict(checkpoint_data["state_dict"])

        y, probabilities = predict_probabilities(
            model,
            test_loader,
        )

        brier = float(brier_score_loss(y, probabilities))

        ece, bins = expected_calibration_error(
            y,
            probabilities,
        )

        all_results[str(seed)] = {
            "brier_score": brier,
            "ece": ece,
            "n_samples": len(y),
            "labels": y.tolist(),
            "probabilities": probabilities.tolist(),
            "bins": bins,
        }

        print(f"Brier Score : {brier:.4f}")
        print(f"ECE         : {ece:.4f}")

        del model

    plot_calibration(all_results)

    summary = {}

    for metric in ["brier_score", "ece"]:
        values = [
            all_results[str(seed)][metric]
            for seed in SEEDS
        ]

        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
        }

    output = {
        "model": VARIANT,
        "dataset": "test",
        "n_bins": N_BINS,
        "results_per_seed": all_results,
        "summary_across_seeds": summary,
        "interpretation": (
            "Un Brier Score et un ECE plus faibles indiquent "
            "une meilleure calibration. L'ECE dépend du nombre "
            "de bins et de leur définition."
        ),
    }

    output_path = REPORT_DIR / "calibration_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print("\n===== RÉSUMÉ CALIBRATION =====")

    for metric, values in summary.items():
        print(
            f"{metric:15} : "
            f"{values['mean']:.4f} ± {values['std']:.4f}"
        )

    print("\nFichiers générés :")
    print(output_path)
    print(PLOTS_DIR / "calibration_curves.png")


if __name__ == "__main__":
    main()
