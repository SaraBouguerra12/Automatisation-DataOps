"""Tâche 5D — Visualisation des résultats de robustesse."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "reports" / "task5" / "robustness" / "robustness_summary.csv"
OUTPUT_DIR = ROOT / "reports" / "task5" / "robustness" / "plots"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    # 1. Sensibilité au bruit gaussien.
    noise = df[df["scenario"].str.startswith("noise_")].copy()
    noise["modality"] = noise["scenario"].str.extract(r"noise_(image|text)_")
    noise["level"] = noise["scenario"].str.extract(r"_(5|10|20)pct$").astype(int)

    plt.figure(figsize=(9, 5))
    for modality in ("image", "text"):
        subset = noise[noise["modality"] == modality].sort_values("level")
        plt.errorbar(
            subset["level"],
            subset["auroc_mean"],
            yerr=subset["auroc_std"],
            marker="o",
            capsize=4,
            label=f"Modalité {modality}",
        )

    plt.xlabel("Niveau de bruit (% de l'écart-type)")
    plt.ylabel("AUROC moyen")
    plt.title("Sensibilité au bruit gaussien")
    plt.xticks([5, 10, 20])
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "robustesse_bruit.png", dpi=300)
    plt.close()

    # 2. Sensibilité au masquage des tokens.
    masking = df[df["scenario"].str.startswith("mask_")].copy()
    masking["modality"] = masking["scenario"].str.extract(r"mask_(image|text)_")
    masking["level"] = masking["scenario"].str.extract(r"_(10|25|50)pct$").astype(int)

    plt.figure(figsize=(9, 5))
    for modality in ("image", "text"):
        subset = masking[masking["modality"] == modality].sort_values("level")
        plt.errorbar(
            subset["level"],
            subset["auroc_mean"],
            yerr=subset["auroc_std"],
            marker="o",
            capsize=4,
            label=f"Modalité {modality}",
        )

    plt.xlabel("Tokens masqués (%)")
    plt.ylabel("AUROC moyen")
    plt.title("Sensibilité au masquage des tokens")
    plt.xticks([10, 25, 50])
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "robustesse_masquage.png", dpi=300)
    plt.close()

    # 3. Comparaison des modalités disponibles.
    selected = df[df["scenario"].isin(
        ["clean", "image_missing", "text_missing"]
    )].copy()

    labels = {
        "clean": "Données propres",
        "image_missing": "Sans image",
        "text_missing": "Sans texte",
    }
    selected["label"] = selected["scenario"].map(labels)
    selected = selected.set_index("scenario").loc[
        ["clean", "image_missing", "text_missing"]
    ].reset_index()

    plt.figure(figsize=(8, 5))
    bars = plt.bar(
        selected["label"],
        selected["auroc_mean"],
        yerr=selected["auroc_std"],
        capsize=5,
    )

    plt.ylabel("AUROC moyen")
    plt.title("Impact de l'absence d'une modalité")
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, selected["auroc_mean"]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.025,
            f"{value:.3f}",
            ha="center",
        )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "robustesse_modalites.png", dpi=300)
    plt.close()

    print("===== VISUALISATIONS ROBUSTESSE =====")
    print("Graphiques générés :", OUTPUT_DIR)
    for path in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"- {path.name} ({path.stat().st_size} octets)")


if __name__ == "__main__":
    main()
