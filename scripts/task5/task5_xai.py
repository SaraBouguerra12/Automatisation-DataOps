
"""Tâche 5E — Explicabilité multimodale (XAI).

Méthodes :
- Ablation des tokens textuels CLIP.
- Ablation des patches visuels CLIP.
- Carte thermique 7x7.
- Superposition de la heatmap sur l'image prétraitée par CLIP.

Les checkpoints et embeddings originaux ne sont jamais modifiés.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from transformers import CLIPProcessor

from src.common.config import load_config, get_paths
from src.data.dataset import model_inputs
from src.models.multimodal import build_model
from src.train import make_loader_ex, models_dir


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

VARIANT = "fusion_retenue"
SEED = 2
DEVICE = "cpu"

SAMPLE_ID = "hm_01236"
TEXT = "meanwhile at the isis strip club"

CLIP_NAME = "openai/clip-vit-base-patch32"

FEATURES_DIR = ROOT / "data" / "features"
REPORT_DIR = ROOT / "reports" / "task5" / "xai"


# ============================================================
# CHARGEMENT DU MODELE
# ============================================================

def load_xai_model():
    """Charge le checkpoint de la seed 2 sans le modifier."""

    with open(ROOT / "configs" / "model.yaml", encoding="utf-8") as file:
        model_cfg = yaml.safe_load(file)

    checkpoint_path = models_dir() / f"{VARIANT}_seed{SEED}.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {checkpoint_path}"
        )

    model = build_model(model_cfg, VARIANT).to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    print(f"Modèle chargé : {VARIANT}")
    print(f"Seed : {SEED}")
    print(f"Checkpoint : {checkpoint_path}")
    print(f"Device : {DEVICE}")

    return model


# ============================================================
# CHARGEMENT DE L'EXEMPLE
# ============================================================

def load_test_example():
    """Retrouve un exemple précis dans le jeu de test."""

    loader = make_loader_ex(
        "test",
        FEATURES_DIR,
        1,
        False
    )

    for batch in loader:
        sample_id = str(batch["sample_id"][0])

        if sample_id == SAMPLE_ID:
            return batch

    raise ValueError(
        f"Exemple {SAMPLE_ID} introuvable dans le jeu de test."
    )


# ============================================================
# PREDICTION INITIALE
# ============================================================

def test_single_example(model, batch):
    """Affiche la prédiction et les sorties multimodales."""

    inputs = {
        key: value.to(DEVICE)
        for key, value in model_inputs(batch).items()
    }

    with torch.inference_mode():
        output = model(**inputs)

    probability = torch.sigmoid(output["logit"]).item()

    print("\n===== TEST INITIAL XAI =====")
    print("Sample ID :", batch["sample_id"][0])
    print("Label réel :", int(batch["y"][0].item()))
    print(f"Logit : {output['logit'].item():.6f}")
    print(f"Probabilité de haine : {probability:.6f}")

    gate = output.get("gate")

    if gate is not None:
        print(f"Porte GMU moyenne : {gate.mean().item():.6f}")

    print("Dimensions image :", tuple(inputs["img_tokens"].shape))
    print("Dimensions texte :", tuple(inputs["txt_tokens"].shape))
    print("Tokens image valides :", int(inputs["img_mask"].sum().item()))
    print("Tokens texte valides :", int(inputs["txt_mask"].sum().item()))

    if output.get("logit_i") is not None:
        print(f"Logit auxiliaire image : {output['logit_i'].item():.6f}")

    if output.get("logit_t") is not None:
        print(f"Logit auxiliaire texte : {output['logit_t'].item():.6f}")

    return inputs


# ============================================================
# EXPLICABILITE TEXTUELLE
# ============================================================

def explain_text_tokens(model, inputs, text):
    """Mesure l'influence de chaque token textuel par ablation."""

    processor = CLIPProcessor.from_pretrained(
        CLIP_NAME,
        local_files_only=True
    )

    encoded = processor.tokenizer(
        text,
        truncation=True,
        max_length=77,
        padding="max_length",
        return_tensors="pt"
    )

    token_ids = encoded["input_ids"][0]
    token_mask = encoded["attention_mask"][0].bool()

    tokens = processor.tokenizer.convert_ids_to_tokens(
        token_ids[token_mask].tolist()
    )

    valid_positions = torch.where(
        inputs["txt_mask"][0]
    )[0].tolist()

    if len(valid_positions) != len(tokens):
        raise ValueError(
            f"Désalignement : {len(valid_positions)} positions "
            f"mais {len(tokens)} tokens CLIP."
        )

    content_indices = [
        i for i, token in enumerate(tokens)
        if token not in (
            "<|startoftext|>",
            "<|endoftext|>"
        )
    ]

    with torch.inference_mode():
        baseline_probability = torch.sigmoid(
            model(**inputs)["logit"]
        ).item()

    results = []

    for token_index in content_indices:

        position = valid_positions[token_index]

        modified = {
            key: value.clone()
            for key, value in inputs.items()
        }

        modified["txt_mask"][0, position] = False
        modified["txt_tokens"][0, position] = 0

        with torch.inference_mode():
            probability = torch.sigmoid(
                model(**modified)["logit"]
            ).item()

        results.append({
            "token": tokens[token_index],
            "position": position,
            "baseline_probability": baseline_probability,
            "masked_probability": probability,
            "influence": baseline_probability - probability
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "influence",
        ascending=False
    )

    print("\n===== EXPLICABILITE TEXTUELLE =====")
    print(f"Probabilité initiale : {baseline_probability:.6f}")
    print(results_df.to_string(index=False))

    output_path = REPORT_DIR / "text_token_importance.csv"

    results_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nCSV sauvegardé : {output_path}")

    return results_df


# ============================================================
# EXPLICABILITE VISUELLE : ABLATION DES PATCHES
# ============================================================

def explain_image_patches(model, inputs):
    """Mesure l'influence des 49 patches visuels."""

    if inputs["img_tokens"].shape[1] != 50:
        raise ValueError(
            "Le modèle doit recevoir 50 tokens image."
        )

    with torch.inference_mode():
        baseline_probability = torch.sigmoid(
            model(**inputs)["logit"]
        ).item()

    results = []

    # Position 0 : CLS.
    # Positions 1 à 49 : patches visuels 7x7.

    for patch_index in range(1, 50):

        modified = {
            key: value.clone()
            for key, value in inputs.items()
        }

        modified["img_mask"][0, patch_index] = False
        modified["img_tokens"][0, patch_index] = 0

        with torch.inference_mode():
            probability = torch.sigmoid(
                model(**modified)["logit"]
            ).item()

        results.append({
            "patch_index": patch_index,
            "row": (patch_index - 1) // 7,
            "column": (patch_index - 1) % 7,
            "baseline_probability": baseline_probability,
            "masked_probability": probability,
            "influence": baseline_probability - probability
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "influence",
        ascending=False
    )

    print("\n===== EXPLICABILITE VISUELLE =====")
    print(f"Probabilité initiale : {baseline_probability:.6f}")

    print("\nTop 10 patches les plus influents :")
    print(results_df.head(10).to_string(index=False))

    csv_path = REPORT_DIR / "image_patch_importance.csv"

    results_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Création de la heatmap 7x7.

    heatmap = np.zeros((7, 7), dtype=np.float32)

    for _, patch in results_df.iterrows():
        heatmap[
            int(patch["row"]),
            int(patch["column"])
        ] = float(patch["influence"])

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(
        heatmap,
        cmap="coolwarm",
        interpolation="nearest"
    )

    ax.set_title("Influence des patches visuels — Ablation")
    ax.set_xlabel("Colonne du patch")
    ax.set_ylabel("Ligne du patch")

    ax.set_xticks(range(7))
    ax.set_yticks(range(7))

    fig.colorbar(
        image,
        ax=ax,
        label="Variation de probabilité"
    )

    fig.tight_layout()

    heatmap_path = REPORT_DIR / "image_patch_heatmap.png"

    fig.savefig(
        heatmap_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nCSV sauvegardé : {csv_path}")
    print(f"Heatmap sauvegardée : {heatmap_path}")

    return results_df


# ============================================================
# SUPERPOSITION DE LA HEATMAP SUR L'IMAGE CLIP
# ============================================================

def create_image_patch_overlay():
    """Superpose la heatmap sur l'image prétraitée par CLIP."""

    cfg = load_config()
    paths = get_paths(cfg)

    manifest_path = paths.processed / "manifest.parquet"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifeste introuvable : {manifest_path}"
        )

    manifest = pd.read_parquet(manifest_path)

    sample = manifest[
        (manifest["sample_id"] == SAMPLE_ID)
        & (manifest["source"] == "hateful_memes")
    ]

    if sample.empty:
        raise ValueError(
            f"Exemple {SAMPLE_ID} absent du manifeste."
        )

    row = sample.iloc[0]

    image_path = paths.base / row["img_path"]

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image introuvable : {image_path}"
        )

    original_image = Image.open(image_path).convert("RGB")

    processor = CLIPProcessor.from_pretrained(
        CLIP_NAME,
        local_files_only=True
    )

    processed = processor.image_processor(
        images=original_image,
        return_tensors="pt"
    )

    pixel_values = processed["pixel_values"][0]

    mean = torch.tensor(
        processor.image_processor.image_mean,
        dtype=pixel_values.dtype
    ).view(3, 1, 1)

    std = torch.tensor(
        processor.image_processor.image_std,
        dtype=pixel_values.dtype
    ).view(3, 1, 1)

    display_image = (
        pixel_values.cpu() * std + mean
    ).clamp(0, 1)

    display_image = display_image.permute(
        1, 2, 0
    ).numpy()

    # Récupération de la heatmap calculée précédemment.

    importance_path = REPORT_DIR / "image_patch_importance.csv"

    if not importance_path.exists():
        raise FileNotFoundError(
            f"CSV des patches introuvable : {importance_path}"
        )

    importance_df = pd.read_csv(importance_path)

    heatmap = np.zeros((7, 7), dtype=np.float32)

    for _, patch in importance_df.iterrows():
        heatmap[
            int(patch["row"]),
            int(patch["column"])
        ] = float(patch["influence"])

    # Superposition sur l'image 224x224 prétraitée.

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.imshow(display_image)

    overlay = ax.imshow(
        heatmap,
        cmap="jet",
        alpha=0.45,
        interpolation="nearest",
        extent=(-0.5, 223.5, 223.5, -0.5)
    )

    ax.set_title(
        f"Explicabilité visuelle CLIP — {SAMPLE_ID}"
    )

    ax.axis("off")

    fig.colorbar(
        overlay,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        label="Influence du patch"
    )

    fig.tight_layout()

    output_path = REPORT_DIR / "image_patch_overlay.png"

    fig.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n===== SUPERPOSITION IMAGE + HEATMAP =====")
    print("Image source :", image_path)
    print("Visualisation sauvegardée :", output_path)


# ============================================================
# EXECUTION PRINCIPALE
# ============================================================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n===== TÂCHE 5E : EXPLICABILITÉ MULTIMODALE =====")

    model = load_xai_model()

    batch = load_test_example()

    inputs = test_single_example(
        model,
        batch
    )

    explain_text_tokens(
        model,
        inputs,
        TEXT
    )

    explain_image_patches(
        model,
        inputs
    )

    create_image_patch_overlay()

    print("\n===== TÂCHE 5E TERMINÉE =====")

    print("\nFichiers générés :")
    print(REPORT_DIR / "text_token_importance.csv")
    print(REPORT_DIR / "image_patch_importance.csv")
    print(REPORT_DIR / "image_patch_heatmap.png")
    print(REPORT_DIR / "image_patch_overlay.png")


if __name__ == "__main__":
    main()
