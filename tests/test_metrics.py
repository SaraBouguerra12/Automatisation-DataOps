"""Métriques, agrégation sur plusieurs graines, masquage d'une modalité et significativité (sans PyTorch)."""
import numpy as np
import pytest

from src.metrics import (best_threshold, bootstrap_auc_diff, classification_metrics, sigmoid, summarize_runs, to_markdown)


def make_preds(seeds=(1, 2, 3), n=400):
    """Prédictions simulées : le texte est plus informatif que l'image ; la fusion retenue est la meilleure."""
    rng = np.random.default_rng(0)
    y_val, y_test = rng.integers(0, 2, n), rng.integers(0, 2, n)
    strength = {"unimodal_image": 0.2, "unimodal_text": 0.8, "fusion_simple": 0.8, "fusion_retenue": 1.3}
    preds, meta = {}, {}
    for v, a in strength.items():
        for s in seeds:
            r = np.random.default_rng(100 * s + len(v))
            sc = lambda y: a * (2 * y - 1) + r.normal(size=len(y))  # noqa: E731
            e = dict(val=sc(y_val), test=sc(y_test), y_val=y_val, y_test=y_test)
            if v.startswith("fusion_") and v != "fusion_tardive":
                e["masked"] = {"image": sc(y_test) * 0.5, "text": sc(y_test) * 0.2}
            preds[(v, s)] = e
            meta[(v, s)] = dict(n_params=1000 * len(v), epoch_time_s=1.5)
    return preds, meta


def test_threshold_and_metrics_on_perfect_scores():
    y = np.array([0, 0, 1, 1, 1, 0])
    logits = np.where(y == 1, 5.0, -5.0)
    th = best_threshold(y, logits)
    m = classification_metrics(y, logits, th)
    assert 0.05 <= th <= 0.95 and m["auroc"] == 1.0 and m["f1"] == 1.0 and m["accuracy"] == 1.0
    assert sigmoid(0.0) == 0.5


def test_bootstrap_detects_a_clearly_better_model():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    good, bad = (2 * y - 1) * 1.5 + rng.normal(size=500), rng.normal(size=500)
    r = bootstrap_auc_diff(y, good, bad, n_boot=200)
    assert r["diff"] > 0.3 and r["ci_low"] > 0 and r["p_value"] < 0.05
    same = bootstrap_auc_diff(y, good, good, n_boot=100)
    assert same["diff"] == 0 and same["p_value"] == 1.0


def test_summarize_runs_builds_table_masking_and_significance():
    preds, meta = make_preds()
    table, metrics, details = summarize_runs(preds, meta, n_boot=100)
    assert list(table["Modalités"]) == ["image", "texte", "image + texte", "image + texte", "image + texte"]
    assert len(table) == 5 and (table["Graines"] == 3).all()
    assert "±" in table.loc[0, "AUROC (test)"]
    assert metrics["fusion_retenue"]["test_auroc_mean"] > metrics["unimodal_text"]["test_auroc_mean"] > metrics["unimodal_image"]["test_auroc_mean"]
    assert metrics["fusion_tardive"]["n_params"] == metrics["unimodal_image"]["n_params"] + metrics["unimodal_text"]["n_params"]
    assert set(details["masking"]["fusion_retenue"]) == {"complet", "image masquée", "texte masqué"}
    assert metrics["masking"]["fusion_retenue"]["texte_masqué"] < metrics["masking"]["fusion_retenue"]["complet"]
    sig = details["significance"]
    assert details["best_unimodal"] == "unimodal_text" and sig["fusion_retenue_vs_unimodal_text"]["diff"] > 0
    assert set(details["late_fusion_weights"]) == {"1", "2", "3"}
    assert to_markdown(table).startswith("| Modèle |")


def test_summarize_runs_rejects_empty_input_and_handles_missing_variants():
    with pytest.raises(ValueError):
        summarize_runs({}, {})
    preds, meta = make_preds(seeds=(1,))
    only_text = {k: v for k, v in preds.items() if k[0] == "unimodal_text"}
    table, metrics, details = summarize_runs(only_text, meta, n_boot=50)
    assert list(table["Modèle"]) == ["Unimodal texte"] and details["significance"] == {}
