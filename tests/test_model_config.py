"""Configuration des variantes de modèles et fusion tardive (sans PyTorch)."""
import numpy as np
import pytest
import yaml

from src.common.config import ROOT
from src.models.config import deep_merge, resolve_config, validate_config
from src.models.fusion.late import choose_weight, late_fusion_logits

CFG = yaml.safe_load(open(ROOT / "configs" / "model.yaml", encoding="utf-8"))


def test_four_variants_resolve_with_expected_structure():
    uni_i, uni_t = resolve_config(CFG, "unimodal_image"), resolve_config(CFG, "unimodal_text")
    simple, retenue = resolve_config(CFG, "fusion_simple"), resolve_config(CFG, "fusion_retenue")
    assert uni_i["modalities"] == ["image"] and uni_i["fusion"]["name"] == "single" and uni_i["fusion"]["dim"] == 256
    assert uni_t["modalities"] == ["text"]
    assert simple["fusion"]["name"] == "concat" and simple["modality_dropout"] == 0.0
    assert retenue["fusion"]["name"] == "cross_attention" and retenue["modality_dropout"] > 0
    assert resolve_config(CFG) == retenue                       # sans variante : le modèle retenu


def test_unknown_variant_and_invalid_configs_raise():
    with pytest.raises(KeyError):
        resolve_config(CFG, "inconnu")
    bad = deep_merge(resolve_config(CFG), {"fusion": {"name": "single"}})
    with pytest.raises(ValueError, match="single"):
        validate_config(bad)
    with pytest.raises(ValueError):
        validate_config(deep_merge(resolve_config(CFG), {"modalities": ["audio"]}))


def test_deep_merge_keeps_unmentioned_keys_and_does_not_mutate():
    base = {"fusion": {"name": "a", "dim": 8}, "x": 1}
    out = deep_merge(base, {"fusion": {"name": "b"}})
    assert out == {"fusion": {"name": "b", "dim": 8}, "x": 1} and base["fusion"]["name"] == "a"


def test_late_fusion_prefers_the_informative_modality():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    informative, noise = (2 * y - 1) + rng.normal(scale=0.7, size=600), rng.normal(size=600)
    w, auc = choose_weight(noise, informative, y)               # w = poids de l'image (ici le bruit)
    assert w <= 0.25 and auc > 0.9
    assert late_fusion_logits(np.zeros(3), np.ones(3), 0.25).tolist() == [0.75, 0.75, 0.75]
