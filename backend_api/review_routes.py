from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, StrictInt

from backend_api import storage


router = APIRouter()

UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"


class ReviewUpdate(BaseModel):
    action: str
    note: str | None = None


class GroundTruthUpdate(BaseModel):
    ground_truth: StrictInt


def add_image_url(record):
    record["image_url"] = f"/uploads/{record['image_filename']}" if record.get("image_filename") else None
    return record


@router.get("/reviews")
def get_reviews(status: str = Query(default="pending")):
    try:
        records = storage.list_reviews(status)
        return {
            "items": [add_image_url(record) for record in records],
            "total": len(records),
            "status": status
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/reviews/{analysis_id}")
def get_review_detail(analysis_id: int):
    record = storage.get_review(analysis_id)

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Analyse introuvable."
        )

    return add_image_url(record)


@router.patch("/reviews/{analysis_id}")
def update_review(analysis_id: int, payload: ReviewUpdate):
    try:
        updated = storage.update_review(
            analysis_id,
            payload.action,
            payload.note
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not updated:
        raise HTTPException(
            status_code=404,
            detail="Analyse de revision introuvable."
        )

    return {
        "id": analysis_id,
        "status": payload.action,
        "message": "Action de revision enregistree."
    }


@router.get("/history")
def get_history(limit: int = Query(default=100, ge=1, le=500)):
    records = storage.list_history(limit)

    return {
        "items": [add_image_url(record) for record in records],
        "total": len(records)
    }


@router.get("/uploads/{filename}")
def get_uploaded_image(filename: str):
    safe_name = Path(filename).name

    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Nom de fichier invalide.")

    image_path = UPLOAD_DIR / safe_name

    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Image introuvable.")

    return FileResponse(image_path)


@router.get("/dashboard/stats")
def get_dashboard_stats():
    data = storage.get_dashboard_stats(recent_limit=5)
    data["recent"] = [
        add_image_url(record) for record in data["recent"]
    ]
    return data


@router.put("/reviews/{analysis_id}/ground-truth")
def update_ground_truth(
    analysis_id: int,
    payload: GroundTruthUpdate
):
    try:
        updated = storage.set_ground_truth(
            analysis_id,
            payload.ground_truth
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    if not updated:
        raise HTTPException(
            status_code=404,
            detail="Analyse introuvable."
        )

    return {
        "id": analysis_id,
        "ground_truth": payload.ground_truth,
        "message": "Annotation humaine enregistree."
    }
