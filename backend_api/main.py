
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
import sys
import uuid

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend_api import storage
from backend_api.review_routes import router as review_router
from backend_api.mlflow_routes import router as mlflow_router
from backend_api.data_routes import router as data_router

from src.common.config import ROOT as PROJECT_ROOT, load_config
from src.features import pad_text
from src.fusion.encoders import encode_batch
from src.models.multimodal import build_model
from src.preprocessing.text import clean_text


DEVICE = "cpu"
THRESHOLD = 0.28
MAX_IMAGE_SIZE = 10 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage.init_db()
    print("Base moderation.db initialisee.")
    print("===== CHARGEMENT DU MODELE =====")

    cfg = load_config()
    model_cfg = load_config("configs/model.yaml")

    checkpoint_path = PROJECT_ROOT / "models" / "fusion_retenue_seed2.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")

    encoder_name = cfg["fusion"]["encoder"]

    app.state.clip_model = CLIPModel.from_pretrained(
        encoder_name,
        local_files_only=True
    ).eval().to(DEVICE)

    app.state.processor = CLIPProcessor.from_pretrained(
        encoder_name,
        local_files_only=True
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    app.state.model = build_model(
        model_cfg,
        variant="fusion_retenue"
    ).to(DEVICE)

    app.state.model.load_state_dict(
        checkpoint["state_dict"],
        strict=True
    )
    app.state.model.eval()

    print("CLIP charge.")
    print("Checkpoint fusion_retenue_seed2.pt charge.")
    print("API prete.")

    yield

    del app.state.model
    del app.state.clip_model
    del app.state.processor
    print("Modeles liberes.")


app = FastAPI(
    title="Moderation Studio API",
    description="API de moderation multimodale image et texte",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://172.19.32.1:8080",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "https://preview--post-and-picture-preview.lovable.app",
],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(review_router)
app.include_router(mlflow_router)
app.include_router(data_router)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "model"),
        "model_name": "fusion_retenue",
        "model_version": "fusion_retenue_seed2",
        "threshold": THRESHOLD,
        "device": DEVICE
    }


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    text: str = Form(...)
):
    if not hasattr(app.state, "model"):
        raise HTTPException(
            status_code=503,
            detail="Le modele n'est pas encore disponible."
        )

    text = clean_text(text)

    if not text:
        raise HTTPException(
            status_code=422,
            detail="Le texte ne peut pas etre vide."
        )

    if len(text) > 2000:
        raise HTTPException(
            status_code=422,
            detail="Le texte depasse 2000 caracteres."
        )

    if image.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp"
    }:
        raise HTTPException(
            status_code=415,
            detail="Format accepte : JPG, JPEG, PNG ou WEBP."
        )

    image_bytes = await image.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Le fichier image est vide."
        )

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="L'image depasse la limite de 10 Mo."
        )

    try:
        pil_image = Image.open(BytesIO(image_bytes))
        image_format = pil_image.format

        if image_format not in ALLOWED_FORMATS:
            raise HTTPException(
                status_code=415,
                detail="Format d'image non pris en charge."
            )
        pil_image = pil_image.convert("RGB")

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Le fichier transmis n'est pas une image valide."
        )

    try:
        with torch.inference_mode():
            img_tokens, txt_tokens, txt_mask = encode_batch(
                app.state.clip_model,
                app.state.processor,
                [pil_image],
                [text],
                DEVICE
            )

            img_np = img_tokens.cpu().numpy().astype(np.float16)
            txt_np = txt_tokens.cpu().numpy().astype(np.float16)
            mask_np = txt_mask.cpu().numpy()

            txt_np, mask_np = pad_text(
                txt_np,
                mask_np,
                77
            )

            model_inputs = {
                "img_tokens": torch.from_numpy(
                    img_np.astype(np.float32)
                ).to(DEVICE),
                "txt_tokens": torch.from_numpy(
                    txt_np.astype(np.float32)
                ).to(DEVICE),
                "img_mask": torch.ones(
                    (1, 50),
                    dtype=torch.bool,
                    device=DEVICE
                ),
                "txt_mask": torch.from_numpy(mask_np).to(DEVICE),
                "has_img": torch.ones(
                    1,
                    dtype=torch.bool,
                    device=DEVICE
                ),
                "has_txt": torch.ones(
                    1,
                    dtype=torch.bool,
                    device=DEVICE
                )
            }

            output = app.state.model(**model_inputs)
            logit = output["logit"].item()
            probability = float(torch.sigmoid(
                torch.tensor(logit)
            ).item())

        predicted_class = int(probability >= THRESHOLD)

        if predicted_class == 1:
            decision = "review_required"
            label = "hateful"
        else:
            decision = "no_flag"
            label = "not_hateful"

        # Sauvegarde de l'image et du resultat apres inference reussie.
        extension = {
            "JPEG": ".jpg",
            "PNG": ".png",
            "WEBP": ".webp"
        }[image_format]

        image_filename = f"{uuid.uuid4().hex}{extension}"
        upload_dir = Path(__file__).resolve().parent / "uploads"
        image_path = upload_dir / image_filename

        try:
            upload_dir.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(image_bytes)

            analysis_id = storage.create_analysis(
                image_filename=image_filename,
                text=text,
                label=predicted_class,
                probability=probability,
                threshold=THRESHOLD,
                decision=decision,
                model_name="fusion_retenue",
                model_version="fusion_retenue_seed2"
            )
        except Exception as exc:
            if image_path.exists():
                image_path.unlink()

            raise HTTPException(
                status_code=500,
                detail=f"Erreur pendant la sauvegarde de l'analyse : {str(exc)}"
            ) from exc

        return {
            "analysis_id": analysis_id,
            "image_url": f"/uploads/{image_filename}",
            "label": predicted_class,
            "probability": probability,
            "threshold": THRESHOLD,
            "decision": decision,
            "model_name": "fusion_retenue",
            "model_version": "fusion_retenue_seed2",
        "threshold": THRESHOLD,
        "device": DEVICE
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant l'inference : {str(exc)}"
        ) from exc




