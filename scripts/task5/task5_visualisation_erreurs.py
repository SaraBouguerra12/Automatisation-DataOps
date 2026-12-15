
"""Visualisation qualitative des erreurs — Tâche 5."""

from pathlib import Path
import textwrap

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = ROOT / "reports" / "task5" / "error_analysis_seed2.csv"
IMAGE_DIR = (
    ROOT / "data" / "raw" / "hateful_memes"
    / "2026-11-06" / "extracted" / "data" / "img"
)
OUTPUT_DIR = ROOT / "reports" / "task5" / "plots"

N_EXAMPLES = 10


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    errors = df[df["error_type"] != "correct"].head(N_EXAMPLES)

    fig, axes = plt.subplots(
        nrows=len(errors),
        ncols=1,
        figsize=(13, 4 * len(errors)),
    )

    if len(errors) == 1:
        axes = [axes]

    for ax, (_, row) in zip(axes, errors.iterrows()):
        ax.axis("off")

        sample_id = str(row["sample_id"])
        image_path = IMAGE_DIR / f"{sample_id.replace('hm_', '')}.png"

        if image_path.exists():
            image = Image.open(image_path).convert("RGB")
            ax.imshow(image)
        else:
            ax.text(
                0.5, 0.5,
                f"Image introuvable : {image_path.name}",
                ha="center",
                va="center",
            )

        probability = float(row["probability_hate"])
        real_label = int(float(row["hate_binary"]))
        prediction = int(float(row["prediction"]))

        error_type = str(row["error_type"])
        text = str(row.get("text_clean", ""))

        description = (
            f"ID : {sample_id}\n"
            f"Erreur : {error_type}\n"
            f"Étiquette réelle : {'Haineux' if real_label else 'Non haineux'}\n"
            f"Prédiction : {'Haineux' if prediction else 'Non haineux'}\n"
            f"Probabilité de haine : {probability:.2%}\n\n"
            f"Texte : {textwrap.fill(text, width=75)}"
        )

        ax.set_title(
            description,
            loc="left",
            fontsize=10,
            pad=12,
        )

    fig.suptitle(
        "Analyse qualitative des erreurs — Fusion multimodale (Seed 2)",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.99])

    output_path = OUTPUT_DIR / "analyse_erreurs_multimodales.png"
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    print("\n===== VISUALISATION DES ERREURS =====")
    print(f"Exemples visualisés : {len(errors)}")
    print(f"Fichier généré : {output_path}")


if __name__ == "__main__":
    main()
