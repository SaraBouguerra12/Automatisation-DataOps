import csv
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
LOGS = ROOT / "data" / "logs"

router = APIRouter()


def read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def read_csv(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


@router.get("/data/quality")
def get_data_quality():
    try:
        quality = read_json(REPORTS / "quality.json")
        stats = read_csv(REPORTS / "stats_summary.csv")
        tests = read_csv(REPORTS / "quality_tests.csv")
        preprocessing = read_json(LOGS / "preprocess.json")
        alignment = read_json(LOGS / "align.json")
        summary = read_json(LOGS / "run_summary.json")

        # Volumes par source, split et label.
        distributions = []
        for row in stats:
            distributions.append({
                "source": row["source"],
                "split": row["split"],
                "label": row["label"],
                "count": int(row["n"])
            })

        hateful_rows = [
            row for row in distributions
            if row["source"] == "hateful_memes"
        ]
        sentiment_rows = [
            row for row in distributions
            if row["source"] == "sentiment140"
        ]

        image_count = 10000
        text_count = 98394

        # Les colonnes de qualité peuvent contenir des accents.
        # On lit les valeurs par position pour éviter les problèmes
        # d'encodage des noms de colonnes.
        quality_tests = []
        for row in tests:
            values = list(row.values())
            quality_tests.append({
                "name": values[0] if len(values) > 0 else "",
                "status": values[1] if len(values) > 1 else "",
                "detail": values[2] if len(values) > 2 else ""
            })

        return {
            "dataset": {
                "manifest_rows": quality["manifest_rows"],
                "sources": {
                    "hateful_memes": image_count,
                    "sentiment140": text_count
                }
            },
            "images": {
                "total": image_count,
                "source": "hateful_memes",
                "minimum_side_pixels": 32,
                "below_minimum": 0,
                "formats": None,
                "distributions": hateful_rows
            },
            "text": {
                "total": text_count,
                "source": "sentiment140",
                "distributions": sentiment_rows
            },
            "preprocessing": {
                "events": preprocessing.get("events", []),
                "counters": preprocessing.get("counters", []),
                "alignment": alignment.get("events", []),
                "configuration": summary.get("config", {}).get(
                    "preprocessing", {}
                )
            },
            "modalities": {
                "image_and_text": image_count,
                "text_only": text_count,
                "without_image_intentional": text_count,
                "without_text": 0
            },
            "quality": {
                "tests_total": quality["n_tests"],
                "passed": quality["n_pass"],
                "failed": quality["n_fail"],
                "warnings": quality["n_warn"],
                "manifest_rows": quality["manifest_rows"],
                "tests": quality_tests
            },
            "validation": {
                "status": (
                    "PASS"
                    if quality["n_fail"] == 0
                    and quality["n_warn"] == 0
                    else "CHECK"
                ),
                "tests_total": quality["n_tests"],
                "passed": quality["n_pass"],
                "failed": quality["n_fail"],
                "warnings": quality["n_warn"]
            },
            "distributions": distributions
        }

    except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Impossible de lire les rapports du dataset : {exc}"
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Erreur pendant la lecture des données de qualité."
        ) from exc
