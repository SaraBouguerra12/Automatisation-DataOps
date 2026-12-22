import json
import math
import sqlite3
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from backend_api import storage


router = APIRouter()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = PROJECT_ROOT / "reports" / "monitoring_baseline.json"

MIN_SAMPLES = 30
DEFAULT_WINDOW = 200
MAX_WINDOW = 1000

PSI_WARNING = 0.10
PSI_CRITICAL = 0.20
RATE_WARNING = 0.05
RATE_CRITICAL = 0.10
EPSILON = 1e-6


def load_baseline(path=BASELINE_PATH):
    """Charge la r?f?rence statistique sans modifier le fichier."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Baseline de monitoring introuvable : {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        baseline = json.load(file)

    distribution = baseline.get("probability_distribution", {})
    edges = distribution.get("bin_edges", [])
    counts = distribution.get("bin_counts", [])

    if len(edges) != len(counts) + 1 or not counts:
        raise ValueError("Distribution de probabilites invalide.")

    if any(not math.isfinite(float(value)) for value in edges):
        raise ValueError("Bornes PSI invalides.")

    if any(int(value) < 0 for value in counts):
        raise ValueError("Effectifs PSI invalides.")

    if sum(counts) <= 0:
        raise ValueError("Baseline PSI vide.")

    return baseline


def probability_histogram(probabilities, edges):
    """Construit un histogramme selon les intervalles de la baseline."""
    counts = [0] * (len(edges) - 1)

    for probability in probabilities:
        value = float(probability)

        if not math.isfinite(value) or not 0 <= value <= 1:
            continue

        for index in range(len(edges) - 1):
            is_last = index == len(edges) - 2

            if edges[index] <= value < edges[index + 1]:
                counts[index] += 1
                break

            if is_last and value == edges[index + 1]:
                counts[index] += 1
                break

    return counts


def calculate_psi(reference_counts, current_counts, epsilon=EPSILON):
    """Calcule le Population Stability Index avec lissage."""
    if len(reference_counts) != len(current_counts):
        raise ValueError("Les histogrammes doivent avoir la meme taille.")

    if not reference_counts or sum(reference_counts) <= 0:
        raise ValueError("Histogramme de reference vide.")

    if sum(current_counts) <= 0:
        raise ValueError("Histogramme courant vide.")

    reference_total = sum(reference_counts)
    current_total = sum(current_counts)
    result = 0.0

    for reference, current in zip(reference_counts, current_counts):
        expected = max(reference / reference_total, epsilon)
        observed = max(current / current_total, epsilon)
        result += (observed - expected) * math.log(observed / expected)

    return float(result)


def alert_level(value, warning, critical):
    """Retourne le niveau d'alerte selon des seuils absolus."""
    if value >= critical:
        return "critical"
    if value >= warning:
        return "warning"
    return "normal"


def severity(level):
    return {
        "normal": 0,
        "warning": 1,
        "critical": 2,
        "insufficient_data": -1,
    }[level]


def analyze_drift(records, baseline):
    """Compare une fen?tre de pr?dictions ? la baseline."""
    sample_count = len(records)

    if sample_count < MIN_SAMPLES:
        return {
            "status": "insufficient_data",
            "sample_count": sample_count,
            "minimum_required": MIN_SAMPLES,
            "message": "Pas assez de predictions pour evaluer la derive.",
        }

    probabilities = [float(row["probability"]) for row in records]
    labels = [int(row["label"]) for row in records]

    edges = baseline["probability_distribution"]["bin_edges"]
    reference_counts = baseline["probability_distribution"]["bin_counts"]
    current_counts = probability_histogram(probabilities, edges)

    psi = calculate_psi(reference_counts, current_counts)

    image_missing_rate = sum(
        not bool(row["image_filename"]) for row in records
    ) / sample_count

    text_missing_rate = sum(
        not bool(
            row["has_text"]
            if "has_text" in row
            else str(row.get("text", "") or "").strip()
        )
        for row in records
    ) / sample_count

    hate_rate = sum(labels) / sample_count

    baseline_modalities = baseline["modalities"]
    baseline_image_missing = float(
        baseline_modalities["image_missing_rate"]
    )
    baseline_text_missing = float(
        baseline_modalities["text_missing_rate"]
    )
    baseline_hate_rate = float(
        baseline["prediction_distribution"]["hate_rate"]
    )

    image_delta = abs(image_missing_rate - baseline_image_missing)
    text_delta = abs(text_missing_rate - baseline_text_missing)
    hate_delta = abs(hate_rate - baseline_hate_rate)

    indicators = {
        "probability_psi": {
            "value": psi,
            "status": alert_level(
                psi, PSI_WARNING, PSI_CRITICAL
            ),
        },
        "image_missing_rate": {
            "value": image_missing_rate,
            "baseline": baseline_image_missing,
            "absolute_delta": image_delta,
            "status": alert_level(
                image_delta, RATE_WARNING, RATE_CRITICAL
            ),
        },
        "text_missing_rate": {
            "value": text_missing_rate,
            "baseline": baseline_text_missing,
            "absolute_delta": text_delta,
            "status": alert_level(
                text_delta, RATE_WARNING, RATE_CRITICAL
            ),
        },
        "predicted_hate_rate": {
            "value": hate_rate,
            "baseline": baseline_hate_rate,
            "absolute_delta": hate_delta,
            "status": alert_level(
                hate_delta, RATE_WARNING, RATE_CRITICAL
            ),
        },
    }

    overall = max(
        (item["status"] for item in indicators.values()),
        key=severity,
    )

    return {
        "status": overall,
        "sample_count": sample_count,
        "window": "latest_predictions",
        "baseline": {
            "dataset": baseline["dataset"],
            "model": baseline["model"],
            "seed": baseline["seed"],
            "sample_count": baseline["n_samples"],
        },
        "indicators": indicators,
        "probability_histogram": {
            "bin_edges": edges,
            "reference_counts": reference_counts,
            "current_counts": current_counts,
        },
        "limitations": [
            "La derive de distribution ne mesure pas directement "
            "la performance reelle du modele.",
            "Les labels observes sont des predictions, pas des "
            "verites terrain.",
            "La baseline de modalites provient du jeu de test complet.",
        ],
    }


def read_recent_predictions(
    limit=DEFAULT_WINDOW,
    model_name="fusion_retenue",
):
    """Lit les predictions recentes du modele en SQLite read-only."""
    database_path = storage.DB_PATH.resolve()
    uri = database_path.as_uri() + "?mode=ro"

    with sqlite3.connect(uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT
                probability,
                label,
                image_filename,
                (length(trim(text)) > 0) AS has_text
            FROM analyses
            WHERE model_name = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (model_name, limit),
        ).fetchall()

    return [dict(row) for row in rows]


@router.get("/monitoring/drift")
def get_drift(window: int = Query(DEFAULT_WINDOW, ge=MIN_SAMPLES,
                                  le=MAX_WINDOW)):
    """Expose l'analyse de derive sur les predictions recentes."""
    try:
        baseline = load_baseline()
        records = read_recent_predictions(
            limit=window,
            model_name=baseline["model"],
        )
        return analyze_drift(records, baseline)
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur de configuration du monitoring : {error}",
        ) from error
    except sqlite3.Error as error:
        raise HTTPException(
            status_code=500,
            detail="Impossible de lire les donnees de monitoring.",
        ) from error
