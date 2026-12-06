from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import pandas as pd

from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from src.common.config import ROOT, load_config, get_paths
from src.data.dataset import MultimodalDataset, collate_fn, model_inputs
from src.features import pad_text
from src.models.multimodal import build_model
from src.preprocessing.text import clean_text
from src.fusion.encoders import encode_batch


def main():
    print("\n===== VERIFICATION CLIP EN DIRECT =====")

    cfg = load_config()
    model_cfg = load_config("configs/model.yaml")
    paths = get_paths(cfg)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    features_dir = paths.base / "features"

    checkpoint_path = ROOT / "models" / "fusion_retenue_seed2.pt"
    index_path = features_dir / "val_index.parquet"

    # Exemple réel de validation
    index = pd.read_parquet(index_path)
    row = index.iloc[0]
    sample_id = str(row["sample_id"])

    print(f"Exemple : {sample_id}")
    print(f"Device : {device}")

    image_path = paths.base / row["img_path"]
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    image = Image.open(image_path).convert("RGB")
    text = clean_text(row["text_clean"])

    print(f"Image : {image.size}")
    print(f"Texte nettoyé : {text}")

    # Chargement CLIP exclusivement depuis le cache local
    encoder_name = cfg["fusion"]["encoder"]

    clip_model = CLIPModel.from_pretrained(
        encoder_name,
        local_files_only=True
    ).eval().to(device)

    processor = CLIPProcessor.from_pretrained(
        encoder_name,
        local_files_only=True
    )

    print("Encodeur CLIP chargé depuis le cache local.")

    # Extraction des tokens en direct
    v, t, mask = encode_batch(
        clip_model,
        processor,
        [image],
        [text],
        device
    )

    print(f"Tokens image : {tuple(v.shape)}")
    print(f"Tokens texte : {tuple(t.shape)}")
    print(f"Masque texte : {tuple(mask.shape)}")

    # Même padding que pendant l'extraction du dataset
    v_np = v.cpu().numpy().astype(np.float16)
    t_np = t.cpu().numpy().astype(np.float16)
    mask_np = mask.cpu().numpy()

    t_np, mask_np = pad_text(
        t_np,
        mask_np,
        cfg["features"]["max_text_tokens"]
    )

    # Reconstruction du modèle entraîné
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model = build_model(
        model_cfg,
        variant="fusion_retenue"
    ).to(device)

    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    # Prédiction à partir des features du cache
    dataset = MultimodalDataset("val", features_dir)
    cached_batch = collate_fn([dataset[0]])

    cached_inputs = {
        k: value.to(device)
        for k, value in model_inputs(cached_batch).items()
    }

    # Prédiction à partir des tokens CLIP en direct
    live_inputs = {
        "img_tokens": torch.from_numpy(v_np.astype(np.float32)).to(device),
        "txt_tokens": torch.from_numpy(t_np.astype(np.float32)).to(device),
        "img_mask": torch.ones((1, 50), dtype=torch.bool, device=device),
        "txt_mask": torch.from_numpy(mask_np).to(device),
        "has_img": torch.ones(1, dtype=torch.bool, device=device),
        "has_txt": torch.ones(1, dtype=torch.bool, device=device),
    }

    with torch.no_grad():
        cached_logit = model(**cached_inputs)["logit"].item()
        live_logit = model(**live_inputs)["logit"].item()

    cached_probability = torch.sigmoid(torch.tensor(cached_logit)).item()
    live_probability = torch.sigmoid(torch.tensor(live_logit)).item()

    print("\n===== COMPARAISON DES PREDICTIONS =====")
    print(f"Logit depuis le cache : {cached_logit:.6f}")
    print(f"Logit CLIP en direct  : {live_logit:.6f}")
    print(f"Écart absolu          : {abs(cached_logit-live_logit):.8f}")

    print(f"\nProbabilité cache     : {cached_probability:.6f}")
    print(f"Probabilité directe   : {live_probability:.6f}")

    print("\n===== VERIFICATION TERMINEE =====")


if __name__ == "__main__":
    main()
