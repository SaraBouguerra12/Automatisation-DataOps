"""Tâche 5D — Tests de robustesse du modèle multimodal.

Évalue la résistance du modèle aux perturbations des représentations CLIP :
- bruit gaussien sur les embeddings image et texte ;
- masquage de tokens image et texte ;
- absence complète d'une modalité.

Le seuil est sélectionné sur la validation propre uniquement.
Les évaluations sont effectuées sur le test.
Les fichiers .npy et les checkpoints originaux ne sont jamais modifiés.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.models.multimodal import build_model
from src.train import make_loader_ex, models_dir
from src.data.dataset import model_inputs


ROOT = Path(__file__).resolve().parents[2]
FEATURES_DIR = ROOT / "data" / "features"
OUTPUT_DIR = ROOT / "reports" / "task5" / "robustness"

VARIANT = "fusion_retenue"
SEEDS = [1, 2, 3]
DEVICE = "cpu"
BATCH_SIZE = None

# Niveaux de bruit proportionnels aux écarts-types estimés sur train.
IMAGE_STD = 0.6162
TEXT_STD = 1.0691
NOISE_LEVELS = [0.05, 0.10, 0.20]
MASK_LEVELS = [0.10, 0.25, 0.50]


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def choose_threshold(y, logits):
    """Seuil F1 optimal sur validation propre uniquement."""
    probs = sigmoid(logits)
    thresholds = np.linspace(0.05, 0.95, 181)
    scores = [
        f1_score(y, (probs >= t).astype(int), zero_division=0)
        for t in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def compute_metrics(y, logits, threshold):
    probs = sigmoid(logits)
    pred = (probs >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auroc": float(roc_auc_score(y, probs)),
        "average_precision": float(average_precision_score(y, probs)),
    }


def make_scenarios():
    scenarios = [{"name": "clean", "type": "clean"}]

    for modality in ("image", "text"):
        for level in NOISE_LEVELS:
            scenarios.append({
                "name": f"noise_{modality}_{int(level * 100)}pct",
                "type": "noise",
                "modality": modality,
                "level": level,
            })

    for modality in ("image", "text"):
        for level in MASK_LEVELS:
            scenarios.append({
                "name": f"mask_{modality}_{int(level * 100)}pct",
                "type": "mask",
                "modality": modality,
                "level": level,
            })

    scenarios.extend([
        {
            "name": "image_missing",
            "type": "missing",
            "modality": "image",
        },
        {
            "name": "text_missing",
            "type": "missing",
            "modality": "text",
        },
    ])

    return scenarios


def perturb_batch(batch, scenario, rng):
    """Construit une copie perturbée du batch, sans modifier les données."""
    inputs = {
        key: value.clone()
        for key, value in model_inputs(batch).items()
    }

    kind = scenario["type"]

    if kind == "clean":
        return inputs

    if kind == "missing":
        modality = scenario["modality"]
        if modality == "image":
            inputs["has_img"].zero_()
            inputs["img_mask"].zero_()
            inputs["img_tokens"].zero_()
        else:
            inputs["has_txt"].zero_()
            inputs["txt_mask"].zero_()
            inputs["txt_tokens"].zero_()
        return inputs

    modality = scenario["modality"]
    level = scenario["level"]

    if modality == "image":
        tokens = inputs["img_tokens"]
        mask = inputs["img_mask"]
        present = inputs["has_img"]
        scale = IMAGE_STD
    else:
        tokens = inputs["txt_tokens"]
        mask = inputs["txt_mask"]
        present = inputs["has_txt"]
        scale = TEXT_STD

    valid = mask & present[:, None]

    if kind == "noise":
        sigma = level * scale
        noise = torch.from_numpy(
            rng.normal(0.0, sigma, size=tuple(tokens.shape)).astype(np.float32)
        )
        tokens.add_(noise * valid.unsqueeze(-1))

    elif kind == "mask":
        # Sélection aléatoire reproductible des tokens valides.
        # Au moins un token reste valide pour chaque exemple présent.
        for i in range(tokens.size(0)):
            positions = torch.where(valid[i])[0].cpu().numpy()
            if len(positions) <= 1:
                continue

            n_remove = min(
                len(positions) - 1,
                int(round(len(positions) * level)),
            )

            if n_remove <= 0:
                continue

            removed = rng.choice(positions, size=n_remove, replace=False)
            tokens[i, removed, :] = 0.0
            mask[i, removed] = False

    return inputs


@torch.no_grad()
def predict(model, loader, scenario, seed):
    model.eval()

    all_logits = []
    all_y = []
    rng = np.random.default_rng(seed)

    for batch in loader:
        inputs = perturb_batch(batch, scenario, rng)
        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        output = model(**inputs)
        all_logits.extend(output["logit"].cpu().numpy().reshape(-1))
        all_y.extend(batch["y"].numpy().reshape(-1))

    return np.asarray(all_y).astype(int), np.asarray(all_logits)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(ROOT / "configs" / "model.yaml", encoding="utf-8") as file:
        model_cfg = yaml.safe_load(file)

    batch_size = model_cfg["data"]["batch_size"]
    val_loader = make_loader_ex(
        "val", FEATURES_DIR, batch_size, False
    )
    test_loader = make_loader_ex(
        "test", FEATURES_DIR, batch_size, False
    )

    scenarios = make_scenarios()
    rows = []

    print("\n===== TÂCHE 5D : TESTS DE ROBUSTESSE =====")
    print("Modèle :", VARIANT)
    print("Seeds :", SEEDS)
    print("Scénarios :", len(scenarios))

    for seed in SEEDS:
        checkpoint = models_dir() / f"{VARIANT}_seed{seed}.pt"

        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint absent : {checkpoint}")

        print(f"\n--- Seed {seed} ---")

        model = build_model(model_cfg, VARIANT).to(DEVICE)
        checkpoint_data = torch.load(
            checkpoint,
            map_location=DEVICE,
            weights_only=False,
        )
        model.load_state_dict(checkpoint_data["state_dict"])
        model.eval()

        # Seuil sélectionné sur validation propre.
        val_clean = {
            "name": "clean",
            "type": "clean",
        }
        y_val, logits_val = predict(
            model, val_loader, val_clean, seed=seed + 1000
        )
        threshold = choose_threshold(y_val, logits_val)

        print(f"Seuil validation propre : {threshold:.3f}")

        for scenario in scenarios:
            y_test, logits_test = predict(
                model,
                test_loader,
                scenario,
                seed=seed * 10000 + scenarios.index(scenario) + 1,
            )

            metrics = compute_metrics(y_test, logits_test, threshold)

            row = {
                "seed": seed,
                "scenario": scenario["name"],
                **metrics,
            }
            rows.append(row)

            print(
                f"{scenario['name']:24} "
                f"AUROC={metrics['auroc']:.4f} "
                f"F1={metrics['f1']:.4f}"
            )

        del model

    results = pd.DataFrame(rows)
    results.to_csv(
        OUTPUT_DIR / "robustness_results_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc",
        "average_precision",
    ]

    summary_rows = []
    for scenario, group in results.groupby("scenario", sort=False):
        row = {"scenario": scenario}
        for metric in metric_names:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUTPUT_DIR / "robustness_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    clean = summary[summary["scenario"] == "clean"].iloc[0]
    for metric in ("auroc", "f1"):
        summary[f"{metric}_drop_vs_clean"] = (
            clean[f"{metric}_mean"] - summary[f"{metric}_mean"]
        )

    summary.to_csv(
        OUTPUT_DIR / "robustness_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    payload = {
        "model": VARIANT,
        "seeds": SEEDS,
        "device": DEVICE,
        "threshold_policy": (
            "Seuil F1 sélectionné sur validation propre pour chaque seed, "
            "puis conservé pour tous les scénarios du test."
        ),
        "noise_std_reference": {
            "image": IMAGE_STD,
            "text": TEXT_STD,
        },
        "noise_levels": NOISE_LEVELS,
        "mask_levels": MASK_LEVELS,
        "n_scenarios": len(scenarios),
        "results_per_seed": rows,
        "summary": summary.to_dict(orient="records"),
        "interpretation": (
            "Les perturbations portent sur les représentations CLIP mises "
            "en cache et non sur les pixels ou les textes bruts. "
            "Les écarts sont calculés par rapport au scénario propre. "
            "Les résultats sont des moyennes et écarts-types sur trois seeds."
        ),
    }

    with open(
        OUTPUT_DIR / "robustness_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    print("\n===== RÉSUMÉ ROBUSTESSE =====")
    print(summary.to_string(index=False))
    print("\nRésultats enregistrés dans :", OUTPUT_DIR)


if __name__ == "__main__":
    main()
