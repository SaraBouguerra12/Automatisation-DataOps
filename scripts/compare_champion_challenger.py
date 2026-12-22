from pathlib import Path
import hashlib
import json
import sys
from datetime import datetime, timezone

import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.train import make_loader_ex, predict
from src.evaluate import load_checkpoint


# ============================================================
# CONFIGURATION
# ============================================================

THRESHOLD = 0.28
VARIANT = "fusion_retenue"

CHAMPION = {
    "name": "champion",
    "checkpoint": ROOT / "models" / "fusion_retenue_seed2.pt",
    "run_id": "66f501c6277d4fa99ec8b47d46ba19ee",
    "seed": 2
}

CHALLENGER = {
    "name": "challenger",
    "checkpoint": ROOT / "models" / "challengers" / "fusion_retenue_seed4.pt",
    "run_id": "a4f693bdbe2c4f45943088f8957819de",
    "seed": 4
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_model(info, model_cfg, loader, device):
    path = info["checkpoint"]

    if not path.is_file():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    if checkpoint.get("variant") != VARIANT:
        raise ValueError(f"Variante incorrecte dans {path}")

    if int(checkpoint.get("seed", -1)) != info["seed"]:
        raise ValueError(f"Graine incorrecte dans {path}")

    model = load_checkpoint(path, model_cfg, VARIANT, device)

    logits, labels, sample_ids = predict(model, loader, device)

    labels = np.asarray(labels).astype(int)
    logits = np.asarray(logits)

    probabilities = torch.sigmoid(
        torch.tensor(logits, dtype=torch.float32)
    ).numpy()

    predictions = (probabilities >= THRESHOLD).astype(int)

    metrics = {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(
            average_precision_score(labels, probabilities)
        ),
        "f1": float(f1_score(labels, predictions)),
        "accuracy": float(accuracy_score(labels, predictions))
    }

    ids_hash = hashlib.sha256(
        json.dumps(sample_ids, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    result = {
        "name": info["name"],
        "checkpoint": str(path.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(path),
        "run_id": info["run_id"],
        "seed": info["seed"],
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_val_auroc": float(
            checkpoint.get("val_auroc", 0.0)
        ),
        "n_samples": int(len(labels)),
        "sample_ids_sha256": ids_hash,
        "metrics": metrics
    }

    del model
    return result, labels, sample_ids


def main():
    print("=" * 68)
    print("COMPARAISON CHAMPION / CHALLENGER")
    print("Validation uniquement - aucun accès au test set")
    print("=" * 68)

    device = "cpu"
    model_cfg = load_config("configs/model.yaml")

    features_dir = Path(model_cfg["data"]["features_dir"])
    if not features_dir.is_absolute():
        features_dir = ROOT / features_dir

    if not features_dir.is_dir():
        raise FileNotFoundError(
            f"Dossier des features introuvable : {features_dir}"
        )

    batch_size = model_cfg["data"]["batch_size"]

    loader = make_loader_ex(
        "val",
        features_dir,
        batch_size,
        shuffle=False
    )

    champion, champion_labels, champion_ids = evaluate_model(
        CHAMPION, model_cfg, loader, device
    )

    challenger, challenger_labels, challenger_ids = evaluate_model(
        CHALLENGER, model_cfg, loader, device
    )

    same_ids = champion_ids == challenger_ids
    same_labels = np.array_equal(
        champion_labels, challenger_labels
    )

    if not same_ids or not same_labels:
        raise RuntimeError(
            "Comparaison invalide : les exemples ou labels diffèrent."
        )

    del loader

    deltas = {
        key: challenger["metrics"][key] - champion["metrics"][key]
        for key in champion["metrics"]
    }

    # Règle conservatrice : aucune régression en AUROC et en F1.
    eligible = (
        deltas["auroc"] >= 0
        and deltas["f1"] >= 0
    )

    decision = (
        "ELIGIBLE_FOR_REVIEW"
        if eligible
        else "REJECTED"
    )

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "validation",
        "n_samples": champion["n_samples"],
        "threshold": THRESHOLD,
        "device": device,
        "protocol": {
            "same_sample_ids": same_ids,
            "same_labels": same_labels,
            "test_set_used": False
        },
        "champion": champion,
        "challenger": challenger,
        "deltas_challenger_minus_champion": deltas,
        "acceptance_rule": {
            "auroc_delta_min": 0.0,
            "f1_delta_min": 0.0,
            "conditions": [
                "Challenger AUROC >= Champion AUROC",
                "Challenger F1 >= Champion F1"
            ]
        },
        "decision": decision,
        "promotion_performed": False,
        "decision_reason": (
            "Le Challenger satisfait les critères et peut être "
            "soumis à une revue humaine."
            if eligible else
            "Le Challenger présente une régression en AUROC ou en F1."
        )
    }

    output_dir = ROOT / "reports" / "challengers" / "comparisons"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"comparison_{timestamp}.json"

    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n--- METRIQUES ---")
    for key in champion["metrics"]:
        print(
            f"{key:20s} | "
            f"Champion: {champion['metrics'][key]:.6f} | "
            f"Challenger: {challenger['metrics'][key]:.6f} | "
            f"Delta: {deltas[key]:+.6f}"
        )

    print("\n--- VERIFICATION ---")
    print("Identifiants identiques :", same_ids)
    print("Labels identiques :", same_labels)
    print("Nombre d'exemples :", champion["n_samples"])

    print("\n--- DECISION ---")
    print("Decision :", decision)
    print("Promotion effectuee : False")
    print("Rapport :", output_path)

    print("\nComparaison terminee.")


if __name__ == "__main__":
    main()
