"""Tests du modèle (partie C.3 de l'énoncé) : dimensions, modalité manquante, sur-apprentissage d'un lot, reproductibilité.

Ignorés si PyTorch n'est pas installé (pip install -r requirements-fusion.txt).
"""
import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from src.common.config import ROOT  # noqa: E402
from src.data.dataset import make_loader, model_inputs  # noqa: E402
from src.models.config import deep_merge  # noqa: E402
from src.models.multimodal import build_model, compute_loss, count_parameters, modality_dropout  # noqa: E402

VARIANTS = ["unimodal_image", "unimodal_text", "fusion_simple", "fusion_retenue"]


@pytest.fixture(scope="module")
def cfg():
    base = yaml.safe_load(open(ROOT / "configs" / "model.yaml", encoding="utf-8"))
    return deep_merge(base, {"fusion": {"dim": 32, "heads": 4, "dropout": 0.0}, "modality_dropout": 0.0})


def one_batch(feats, size=6, **kw):
    return next(iter(make_loader("train", feats[0], batch_size=size, **kw)))


@pytest.mark.parametrize("variant", VARIANTS)
def test_forward_shapes_on_a_dataloader_batch(feats, cfg, variant):
    b = one_batch(feats)
    out = build_model(cfg, variant).eval()(**model_inputs(b))
    assert out["logit"].shape == (6,) and torch.isfinite(out["logit"]).all()
    if variant == "fusion_retenue":
        assert out["gate"].shape == (6, 32) and out["logit_i"].shape == (6,) and out["logit_t"].shape == (6,)


@pytest.mark.parametrize("variant", ["fusion_simple", "fusion_retenue"])
@pytest.mark.parametrize("missing", ["image", "text"])
def test_forward_works_when_a_modality_is_absent(feats, cfg, variant, missing):
    b = one_batch(feats, force_missing=(missing,))
    model = build_model(cfg, variant).eval()
    out = model(**model_inputs(b))
    assert torch.isfinite(out["logit"]).all()
    assert not b["has_img" if missing == "image" else "has_txt"].any()
    key = "img_tokens" if missing == "image" else "txt_tokens"
    b2 = dict(b)
    b2[key] = torch.randn_like(b[key])                      # le contenu d'une modalité absente ne doit avoir aucun effet
    assert torch.allclose(out["logit"], model(**model_inputs(b2))["logit"], atol=1e-5)


@pytest.mark.parametrize("variant", ["fusion_simple", "fusion_retenue"])
def test_model_can_overfit_one_batch(feats, cfg, variant):
    torch.manual_seed(0)
    b = one_batch(feats, size=12)
    model = build_model(cfg, variant).train()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    first = None
    for _ in range(150):
        loss, parts = compute_loss(model(**model_inputs(b)), b["y"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = parts["main"].item() if first is None else first
    assert parts["main"].item() < 0.1 and parts["main"].item() < 0.3 * first


def _short_training(feats, cfg, seed):
    cfg = deep_merge(cfg, {"fusion": {"dropout": 0.1}, "modality_dropout": 0.2})   # aléa actif : la graine doit tout contrôler
    torch.manual_seed(seed)
    np.random.seed(seed)
    b = one_batch(feats, size=8, shuffle=True, seed=seed)
    model = build_model(cfg, "fusion_retenue").train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(5):
        loss, _ = compute_loss(model(**model_inputs(b)), b["y"], lambda_aux=0.3)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(**model_inputs(b))["logit"].clone()


def test_same_seed_gives_same_results_on_cpu(feats, cfg):
    a, b, c = _short_training(feats, cfg, 3), _short_training(feats, cfg, 3), _short_training(feats, cfg, 4)
    assert torch.allclose(a, b, atol=1e-6)
    assert not torch.allclose(a, c, atol=1e-6)


def test_parameter_counts_increase_with_model_complexity(cfg):
    n = {v: count_parameters(build_model(cfg, v)) for v in VARIANTS}
    assert n["unimodal_text"] < n["unimodal_image"] < n["fusion_simple"] < n["fusion_retenue"]


def test_auxiliary_loss_ignores_absent_modalities():
    import torch.nn.functional as F
    y = torch.tensor([1.0, 0.0, 1.0, 0.0])
    out = dict(logit=torch.zeros(4), logit_i=torch.tensor([2.0, -1.0, 0.5, 1.0]), logit_t=torch.zeros(4),
               has_img=torch.tensor([True, False, True, False]), has_txt=torch.ones(4, dtype=torch.bool))
    loss, parts = compute_loss(out, y, lambda_aux=1.0)
    keep = out["has_img"]
    expected = F.binary_cross_entropy_with_logits(out["logit_i"][keep], y[keep]) + F.binary_cross_entropy_with_logits(out["logit_t"], y)
    assert torch.allclose(parts["aux"], expected)


def test_modality_dropout_preserves_single_available_modality():
    torch.manual_seed(42)

    n = 1000
    p = 0.15

    # Cas image seule
    has_i = torch.ones(n, dtype=torch.bool)
    has_t = torch.zeros(n, dtype=torch.bool)

    out_i, out_t = modality_dropout(has_i, has_t, p)

    assert out_i.all()
    assert not out_t.any()

    # Cas texte seul
    has_i = torch.zeros(n, dtype=torch.bool)
    has_t = torch.ones(n, dtype=torch.bool)

    out_i, out_t = modality_dropout(has_i, has_t, p)

    assert not out_i.any()
    assert out_t.all()

    # Cas image + texte : jamais les deux supprimés
    has_i = torch.ones(n, dtype=torch.bool)
    has_t = torch.ones(n, dtype=torch.bool)

    out_i, out_t = modality_dropout(has_i, has_t, p)

    assert (out_i | out_t).all()
