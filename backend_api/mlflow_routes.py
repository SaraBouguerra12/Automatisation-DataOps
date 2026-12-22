import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from mlflow.tracking import MlflowClient


router = APIRouter(prefix="/mlflow", tags=["MLflow"])

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT.as_posix()}/mlflow.db")
EXPERIMENT_NAME = "moderation-multimodale"

VARIANTS = [
    {
        "id": "unimodal_image",
        "description": "Encodeur d'image CLIP seul.",
    },
    {
        "id": "unimodal_text",
        "description": "Encodeur de texte CLIP seul.",
    },
    {
        "id": "fusion_simple",
        "description": "Fusion simple des representations image et texte.",
    },
    {
        "id": "fusion_retenue",
        "description": "Architecture de fusion retenue pour le projet.",
    },
]


def get_client():
    return MlflowClient(tracking_uri=TRACKING_URI)


def serialize_run(run):
    return {
        "run_id": run.info.run_id,
        "run_name": run.info.run_name or run.info.run_id,
        "status": run.info.status,
        "start_time": run.info.start_time,
        "end_time": run.info.end_time,
        "params": run.data.params,
        "metrics": run.data.metrics,
        "tags": run.data.tags,
        "artifact_uri": run.info.artifact_uri,
    }


@router.get("/experiments")
def get_mlflow_experiments():
    try:
        client = get_client()
        experiments = client.search_experiments(
            filter_string=f"name = '{EXPERIMENT_NAME}'"
        )

        if not experiments:
            raise HTTPException(
                status_code=404,
                detail="Experience MLflow introuvable.",
            )

        experiment = experiments[0]

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            max_results=100,
            order_by=["attributes.start_time DESC"],
        )

        evaluation = next(
            (
                run for run in runs
                if run.info.run_name == "evaluation"
            ),
            None,
        )

        if evaluation is None:
            raise HTTPException(
                status_code=404,
                detail="Run evaluation introuvable.",
            )

        variants = []

        for variant in VARIANTS:
            prefix = variant["id"] + "."
            metrics = {
                key[len(prefix):]: value
                for key, value in evaluation.data.metrics.items()
                if key.startswith(prefix)
            }

            variants.append({
                **variant,
                "metrics": metrics,
            })

        return {
            "experiment": {
                "id": experiment.experiment_id,
                "name": experiment.name,
                "artifact_location": experiment.artifact_location,
            },
            "total_runs": len(runs),
            "evaluation": serialize_run(evaluation),
            "variants": variants,
            "runs": [
                serialize_run(run)
                for run in runs
                if run.info.run_id != evaluation.info.run_id
            ],
            "masking": {
                key: value
                for key, value in evaluation.data.metrics.items()
                if key.startswith("masking.")
            },
            "significance": {
                key: value
                for key, value in evaluation.data.metrics.items()
                if key.startswith("significance.")
            },
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Impossible de lire MLflow : {exc}",
        ) from exc
