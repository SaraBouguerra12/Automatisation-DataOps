from pathlib import Path
import sys
import json

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from src.common.config import ROOT, load_config, get_paths
from src.models.multimodal import build_model
from src.train import make_loader_ex, predict
from src.metrics import best_threshold, classification_metrics, sigmoid


def main():
    print("\n===== EVALUATION COMPLETE - VALIDATION =====")

    cfg = load_config()
    model_cfg = load_config("configs/model.yaml")
    paths = get_paths(cfg)

    features_dir = paths.base / "features"
    checkpoint_path = ROOT / "models" / "fusion_retenue_seed2.pt"
    report_path = paths.reports / "validation_fusion_retenue_seed2.json"

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    if report_path.exists():
        raise FileExistsError(
            f"Le rapport existe déjà : {report_path}\n"
            "Ne pas l'écraser. Renomme-le ou choisis un autre nom."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    # Chargement du checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    if checkpoint["variant"] != "fusion_retenue":
        raise ValueError("Le checkpoint ne correspond pas à fusion_retenue.")

    model = build_model(model_cfg, "fusion_retenue").to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    print(f"Checkpoint : {checkpoint_path.name}")
    print(f"Graine : {checkpoint['seed']}")
    print(f"Epoch : {checkpoint['epoch']}")

    # Prédictions sur le jeu de validation uniquement
    batch_size = model_cfg["data"]["batch_size"]
    val_loader = make_loader_ex(
        "val", features_dir, batch_size, shuffle=False
    )

    logits, y, ids = predict(model, val_loader, device)

    y = np.asarray(y).astype(int)
    logits = np.asarray(logits)

    if len(y) != len(logits):
        raise RuntimeError("Nombre de prédictions différent du nombre de labels.")

    # Seuil choisi exclusivement sur validation
    threshold = best_threshold(y, logits)

    # Métriques avec seuil standard et seuil optimisé
    metrics_05 = classification_metrics(y, logits, 0.5)
    metrics_opt = classification_metrics(y, logits, threshold)

    probabilities = sigmoid(logits)
    predictions = (probabilities >= threshold).astype(int)

    cm = confusion_matrix(y, predictions, labels=[0, 1])

    report = {
        "dataset": "validation",
        "checkpoint": checkpoint_path.name,
        "variant": checkpoint["variant"],
        "seed": int(checkpoint["seed"]),
        "best_epoch": int(checkpoint["epoch"]),
        "checkpoint_val_auroc": float(checkpoint["val_auroc"]),
        "n_samples": int(len(y)),
        "class_distribution": {
            "non_haineux_0": int((y == 0).sum()),
            "haineux_1": int((y == 1).sum())
        },
        "metrics_threshold_0_5": metrics_05,
        "selected_threshold": threshold,
        "metrics_selected_threshold": metrics_opt,
        "confusion_matrix": {
            "labels": ["non_haineux", "haineux"],
            "matrix": cm.tolist(),
            "interpretation": [
                ["vrais_negatifs", "faux_positifs"],
                ["faux_negatifs", "vrais_positifs"]
            ]
        },
        "prediction_summary": {
            "predicted_non_haineux": int((predictions == 0).sum()),
            "predicted_haineux": int((predictions == 1).sum()),
            "mean_probability": float(probabilities.mean())
        },
        "sample_ids": ids
    }

    # Sauvegarde dans un nouveau fichier indépendant
    paths.reports.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n===== DISTRIBUTION DES CLASSES =====")
    print(f"Exemples : {len(y)}")
    print(f"Non haineux : {(y == 0).sum()}")
    print(f"Haineux : {(y == 1).sum()}")

    print("\n===== METRIQUES - SEUIL 0.50 =====")
    for key, value in metrics_05.items():
        print(f"{key}: {value:.4f}")

    print("\n===== SEUIL OPTIMISE SUR VALIDATION =====")
    print(f"Seuil sélectionné : {threshold:.2f}")

    print("\n===== METRIQUES - SEUIL OPTIMISE =====")
    for key, value in metrics_opt.items():
        print(f"{key}: {value:.4f}")

    print("\n===== MATRICE DE CONFUSION =====")
    print("Lignes = vraies classes ; colonnes = classes prédites")
    print(cm)

    print("\n===== RAPPORT ENREGISTRE =====")
    print(report_path)
    print("\nEvaluation terminée. Aucun entraînement ni test set utilisé.")


if __name__ == "__main__":
    main()
