from backend_api.drift import (
    analyze_drift,
    calculate_psi,
    load_baseline,
    probability_histogram,
)


def test_psi_identical_distributions_is_zero():
    counts = [30, 20, 50, 100]
    assert calculate_psi(counts, counts) == 0.0


def test_psi_detects_distribution_shift():
    reference = [90, 10]
    current = [10, 90]

    assert calculate_psi(reference, current) > 0.20


def test_probability_histogram_respects_bins():
    edges = [0.0, 0.5, 1.0]
    probabilities = [0.1, 0.3, 0.5, 0.8, 1.0]

    assert probability_histogram(probabilities, edges) == [2, 3]


def test_drift_requires_minimum_samples():
    baseline = load_baseline()
    records = [
        {
            "probability": 0.5,
            "label": 1,
            "image_filename": "image.png",
            "text": "sample",
        }
        for _ in range(10)
    ]

    result = analyze_drift(records, baseline)

    assert result["status"] == "insufficient_data"
    assert result["sample_count"] == 10


def test_drift_detects_progressive_probability_shift():
    baseline = load_baseline()

    records = [
        {
            "probability": 0.95,
            "label": 1,
            "image_filename": "image.png",
            "text": "sample",
        }
        for _ in range(100)
    ]

    result = analyze_drift(records, baseline)

    assert result["sample_count"] == 100
    assert result["indicators"]["probability_psi"]["value"] >= 0.20
    assert result["status"] in ("warning", "critical")


def test_drift_reports_missing_modalities():
    baseline = load_baseline()

    records = [
        {
            "probability": 0.5,
            "label": 1,
            "image_filename": "",
            "text": "",
        }
        for _ in range(100)
    ]

    result = analyze_drift(records, baseline)

    assert result["indicators"]["image_missing_rate"]["value"] == 1.0
    assert result["indicators"]["text_missing_rate"]["value"] == 1.0
    assert result["status"] == "critical"


def test_drift_detects_warning_level_probability_shift():
    baseline = load_baseline()

    reference_counts = [301, 52, 46, 40, 41, 34, 61, 90, 80, 155]
    current_counts = [201, 52, 46, 40, 41, 34, 61, 90, 80, 255]

    records = []
    for bin_index, count in enumerate(current_counts):
        probability = (bin_index + 0.5) / 10
        for _ in range(count):
            records.append({
                "probability": probability,
                "label": 1 if len(records) < 507 else 0,
                "image_filename": "image.png",
                "text": "sample",
            })

    result = analyze_drift(records, baseline)

    assert len(records) == sum(reference_counts) == 900
    assert 0.10 <= result["indicators"]["probability_psi"]["value"] < 0.20
    assert result["status"] == "warning"
