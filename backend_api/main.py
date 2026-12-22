
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
import sys
import uuid

import os
import torch
import mlflow
from mlflow import MlflowClient
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend_api import storage  # noqa: E402
from backend_api.review_routes import router as review_router  # noqa: E402
from backend_api.mlflow_routes import router as mlflow_router  # noqa: E402
from backend_api.data_routes import router as data_router  # noqa: E402
from backend_api.drift import router as drift_router  # noqa: E402
from backend_api.performance import router as performance_router  # noqa: E402
from backend_api.monitoring import (  # noqa: E402
    MonitoringMiddleware,
    router as monitoring_router,
)

from src.common.config import ROOT as PROJECT_ROOT, load_config  # noqa: E402
from src.features import pad_text  # noqa: E402
from src.fusion.encoders import encode_batch  # noqa: E402
from src.models.multimodal import build_model  # noqa: E402
from src.preprocessing.text import clean_text  # noqa: E402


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

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{PROJECT_ROOT.as_posix()}/mlflow.db"
    )
    registry_uri = os.getenv("MLFLOW_REGISTRY_URI", tracking_uri)
    registry_model = os.getenv(
        "MLFLOW_MODEL_NAME",
        "moderation-fusion-retenue"
    )
    model_alias = os.getenv("MLFLOW_MODEL_ALIAS", "champion")
    inference_format = os.getenv(
        "MODEL_INFERENCE_FORMAT", "checkpoint"
    ).strip().lower()

    if inference_format not in {"checkpoint", "torchscript"}:
        raise ValueError(
            "MODEL_INFERENCE_FORMAT doit etre checkpoint ou torchscript"
        )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(registry_uri)

    client = MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=registry_uri
    )
    registered_version = client.get_model_version_by_alias(
        registry_model,
        model_alias
    )

    from urllib.parse import unquote, urlparse

    source_uri = registered_version.source
    parsed_source = urlparse(source_uri)

    if parsed_source.scheme == "file":
        checkpoint_path = Path(unquote(parsed_source.path))
    else:
        checkpoint_path = Path(source_uri)

    print(f"Source du checkpoint MLflow : {source_uri}")
    print(f"Chemin du checkpoint : {checkpoint_path}")

    if inference_format == "checkpoint" and not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint MLflow introuvable : {checkpoint_path}"
        )

    app.state.model_name = registry_model
    app.state.model_version = str(registered_version.version)
    app.state.model_alias = model_alias
    app.state.model_format = inference_format

    print(
        f"Version MLflow selectionnee : "
        f"{registry_model}@{model_alias}, version {registered_version.version}"
    )

    encoder_name = cfg["fusion"]["encoder"]

    app.state.clip_model = CLIPModel.from_pretrained(
        encoder_name,
        local_files_only=True
    ).eval().to(DEVICE)

    app.state.processor = CLIPProcessor.from_pretrained(
        encoder_name,
        local_files_only=True
    )

    if inference_format == "torchscript":
        torchscript_path = Path(
            os.getenv(
                "TORCHSCRIPT_MODEL_PATH",
                str(
                    PROJECT_ROOT / "models"
                    / "fusion_retenue_seed2_torchscript.pt"
                )
            )
        )

        if not torchscript_path.is_absolute():
            torchscript_path = PROJECT_ROOT / torchscript_path

        if not torchscript_path.is_file():
            raise FileNotFoundError(
                f"Export TorchScript introuvable : {torchscript_path}"
            )

        app.state.model = torch.jit.load(
            str(torchscript_path),
            map_location=DEVICE
        )
        app.state.model.eval()
        print(f"Mode TorchScript : {torchscript_path}")

    else:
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
        print("Checkpoint fusion_retenue_seed2.pt charge.")

    print("CLIP charge.")
    print("Format d'inference :", inference_format)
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


app.add_middleware(MonitoringMiddleware)

app.include_router(review_router)
app.include_router(mlflow_router)
app.include_router(data_router)
app.include_router(monitoring_router)
app.include_router(drift_router)
app.include_router(performance_router)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "model"),
        "model_name": "fusion_retenue",
        "model_version": getattr(app.state, "model_version", None),
        "registry_model": getattr(app.state, "model_name", None),
        "model_alias": getattr(app.state, "model_alias", None),
        "inference_format": getattr(app.state, "model_format", None),
        "threshold": THRESHOLD,
        "device": DEVICE
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": "fusion_retenue",
        "registry_model": getattr(app.state, "model_name", None),
        "model_version": getattr(app.state, "model_version", None),
        "model_alias": getattr(app.state, "model_alias", None),
        "inference_format": getattr(app.state, "model_format", None),
        "threshold": THRESHOLD,
        "device": DEVICE,
        "model_loaded": hasattr(app.state, "model")
    }


@app.post("/predict")
async def predict(
    image: UploadFile | None = File(default=None),
    text: str | None = Form(default=None)
):
    if not hasattr(app.state, "model"):
        raise HTTPException(
            status_code=503,
            detail="Le modele n'est pas encore disponible."
        )

    has_image = image is not None
    text_value = clean_text(text) if text is not None else ""
    has_text = bool(text_value)

    if not has_image and not has_text:
        raise HTTPException(
            status_code=422,
            detail="Fournissez au moins une image ou un texte non vide."
        )

    if len(text_value) > 2000:
        raise HTTPException(
            status_code=422,
            detail="Le texte depasse 2000 caracteres."
        )

    image_bytes = None
    image_format = None

    if has_image:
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
    else:
        # Image technique pour permettre l'encodage CLIP.
        # has_img=False indique au modele que l'image est absente.
        pil_image = Image.new("RGB", (224, 224))

    try:
        with torch.inference_mode():
            img_tokens, txt_tokens, txt_mask = encode_batch(
                app.state.clip_model,
                app.state.processor,
                [pil_image],
                [text_value],
                DEVICE
            )

            if not has_text:
                txt_mask = torch.zeros_like(txt_mask)

            img_np = img_tokens.cpu().numpy().astype("float16")
            txt_np = txt_tokens.cpu().numpy().astype("float16")
            mask_np = txt_mask.cpu().numpy()

            txt_np, mask_np = pad_text(txt_np, mask_np, 77)

            model_inputs = {
                "img_tokens": torch.from_numpy(
                    img_np.astype("float32")
                ).to(DEVICE),
                "txt_tokens": torch.from_numpy(
                    txt_np.astype("float32")
                ).to(DEVICE),
                "img_mask": torch.ones(
                    (1, 50),
                    dtype=torch.bool,
                    device=DEVICE
                ),
                "txt_mask": torch.from_numpy(mask_np).to(DEVICE),
                "has_img": torch.tensor(
                    [has_image],
                    dtype=torch.bool,
                    device=DEVICE
                ),
                "has_txt": torch.tensor(
                    [has_text],
                    dtype=torch.bool,
                    device=DEVICE
                )
            }

            if (
                getattr(app.state, "model_format", "checkpoint")
                == "torchscript"
            ):
                output = app.state.model(
                    model_inputs["img_tokens"],
                    model_inputs["txt_tokens"],
                    model_inputs["img_mask"],
                    model_inputs["txt_mask"],
                    model_inputs["has_img"],
                    model_inputs["has_txt"]
                )
                logit = output.item()
            else:
                output = app.state.model(**model_inputs)
                logit = output["logit"].item()
            probability = float(
                torch.sigmoid(torch.tensor(logit)).item()
            )

        predicted_class = int(probability >= THRESHOLD)

        if predicted_class == 1:
            decision = "review_required"
        else:
            decision = "no_flag"

        image_filename = ""
        image_path = None

        if has_image:
            extension = {
                "JPEG": ".jpg",
                "PNG": ".png",
                "WEBP": ".webp"
            }[image_format]

            image_filename = f"{uuid.uuid4().hex}{extension}"
            upload_dir = Path(__file__).resolve().parent / "uploads"
            image_path = upload_dir / image_filename

        try:
            if image_path is not None:
                upload_dir.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(image_bytes)

            analysis_id = storage.create_analysis(
                image_filename=image_filename,
                text=text_value,
                label=predicted_class,
                probability=probability,
                threshold=THRESHOLD,
                decision=decision,
                model_name="fusion_retenue",
                model_version=str(app.state.model_version)
            )

        except Exception as exc:
            if image_path is not None and image_path.exists():
                image_path.unlink()

            raise HTTPException(
                status_code=500,
                detail=(
                    "Erreur pendant la sauvegarde de l'analyse : "
                    f"{str(exc)}"
                ),
            ) from exc

        return {
            "analysis_id": analysis_id,
            "image_url": f"/uploads/{image_filename}" if has_image else None,
            "label": predicted_class,
            "probability": probability,
            "threshold": THRESHOLD,
            "decision": decision,
            "model_name": "fusion_retenue",
            "model_version": str(app.state.model_version),
            "device": DEVICE,
            "modalities": {
                "image": has_image,
                "text": has_text
            }
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant l'inference : {str(exc)}"
        ) from exc
