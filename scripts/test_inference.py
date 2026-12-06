from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import torch

from src.common.config import ROOT, load_config, get_paths
from src.data.dataset import MultimodalDataset, collate_fn, model_inputs
from src.models.multimodal import build_model


def main():
    print("\n===== TEST D'INFERENCE MULTIMODALE =====")

    # 1. Configuration
    cfg = load_config()
    model_cfg = load_config("configs/model.yaml")
    paths = get_paths(cfg)

    features_dir = paths.base / "features"
    checkpoint_path = ROOT / "models" / "fusion_retenue_seed2.pt"

    if not features_dir.exists():
        raise FileNotFoundError(f"Features introuvables : {features_dir}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")
    print(f"Features : {features_dir}")
    print(f"Checkpoint : {checkpoint_path.name}")

    # 2. Chargement du checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    print(f"Variante : {checkpoint['variant']}")
    print(f"Graine : {checkpoint['seed']}")
    print(f"Meilleur epoch : {checkpoint['epoch']}")
    print(f"AUROC validation enregistré : {checkpoint['val_auroc']:.6f}")

    # 3. Reconstruction exacte du modèle
    model = build_model(model_cfg, variant="fusion_retenue").to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    print("Checkpoint chargé avec succès.")

    # 4. Chargement d'un véritable exemple de validation
    dataset = MultimodalDataset("val", features_dir)

    if len(dataset) == 0:
        raise RuntimeError("Le jeu de validation est vide.")

    sample = dataset[0]
    batch = collate_fn([sample])

    print(f"Nombre d'exemples de validation : {len(dataset)}")
    print(f"Clés disponibles dans le batch : {list(batch.keys())}")

    # 5. Inférence
    inputs = model_inputs(batch)
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        output = model(**inputs)
        logit = output["logit"]
        probability = torch.sigmoid(logit).item()

    # 6. Informations de l'exemple
    print("\n===== RESULTAT DE L'INFERENCE =====")
    print(f"Logit : {logit.item():.6f}")
    print(f"Probabilité de la classe 1 (contenu haineux) : {probability:.6f}")
    print(f"Probabilité en pourcentage : {probability * 100:.2f} %")

    if "y" in batch:
        true_label = batch["y"].item()
        print(f"Vraie étiquette : {int(true_label)}")
        print(f"Interprétation : {'Haineux' if true_label == 1 else 'Non haineux'}")

    for key in ("sample_id", "id", "ids"):
        if key in batch:
            print(f"Identifiant : {batch[key]}")
            break

    print("\nAucun seuil de décision n'a été appliqué.")
    print("===== TEST TERMINE =====")


if __name__ == "__main__":
    main()

