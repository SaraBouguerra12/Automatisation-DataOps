"""Chargement des données : échantillons, masques de présence, collate, augmentations, intégrité des ensembles."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.augment import FeatureAugment, PatchDropout, TokenDropout, augment_image, augment_text
from src.data.dataset import (MultimodalDataset, collate_numpy, pos_weight_from_index, verify_split_integrity)

N = {"train": 12, "val": 4, "test": 4}


@pytest.fixture()
def feats(tmp_path):
    """Cache de représentations synthétique au format de l'étape `features`."""
    rows, rng = [], np.random.default_rng(0)
    for split, n in N.items():
        np.save(tmp_path / f"{split}_img.npy", rng.normal(size=(n, 50, 768)).astype(np.float16))
        np.save(tmp_path / f"{split}_txt.npy", rng.normal(size=(n, 77, 512)).astype(np.float16))
        mask = np.zeros((n, 77), dtype=bool)
        for i in range(n):
            mask[i, :5 + 3 * i] = True
        np.save(tmp_path / f"{split}_txt_mask.npy", mask)
        idx = pd.DataFrame(dict(sample_id=[f"hm_{split}_{i}" for i in range(n)], hate_binary=[i % 3 == 0 for i in range(n)],
                                group_id=[f"g_{split}_{i}" for i in range(n)], img_path="x", text_clean="t"))
        idx["hate_binary"] = idx.hate_binary.astype(int)
        idx.to_parquet(tmp_path / f"{split}_index.parquet", index=False)
        rows += [dict(sample_id=s, source="hateful_memes", split=split) for s in idx.sample_id]
    return tmp_path, pd.DataFrame(rows)


def test_getitem_has_both_modalities_and_masks(feats):
    ds = MultimodalDataset("train", feats[0])
    s = ds[2]
    assert s["mask"] == {"image": True, "text": True} and s["y"] in (0.0, 1.0)
    assert s["inputs"]["image"]["tokens"].dtype == np.float32 and s["inputs"]["image"]["tokens"].shape == (50, 768)
    assert s["inputs"]["text"]["mask"].sum() == 5 + 3 * 2


def test_force_missing_modality(feats):
    s = MultimodalDataset("val", feats[0], force_missing=("image",))[0]
    assert s["inputs"]["image"] is None and s["mask"] == {"image": False, "text": True}


def test_collate_stacks_and_trims_text(feats):
    ds = MultimodalDataset("train", feats[0])
    b = collate_numpy([ds[0], ds[1], ds[2]])
    assert b["img_tokens"].shape == (3, 50, 768) and b["txt_tokens"].shape == (3, 5 + 3 * 2, 512)  # tronqué au plus long
    assert b["has_img"].all() and b["has_txt"].all() and b["txt_mask"].sum(1).tolist() == [5, 8, 11]
    assert b["y"].shape == (3,) and b["sample_id"][0] == "hm_train_0"


def test_collate_handles_absent_modality(feats):
    ds = MultimodalDataset("train", feats[0], force_missing=("image",))
    b = collate_numpy([ds[0], ds[1]])
    assert not b["has_img"].any() and b["has_txt"].all()
    assert b["img_tokens"].shape == (2, 50, 768) and not b["img_tokens"].any() and not b["img_mask"].any()
    ds2 = MultimodalDataset("train", feats[0], force_missing=("text",))
    b2 = collate_numpy([ds2[0], ds2[1]])
    assert not b2["has_txt"].any() and b2["txt_tokens"].shape[1] == 1 and not b2["txt_mask"].any()


def test_augmentations_keep_anchor_tokens():
    rng = np.random.default_rng(0)
    img_mask = PatchDropout(0.9)(np.ones(50, dtype=bool), rng)
    assert img_mask[0] and img_mask.sum() < 50                               # jeton de classe conservé
    txt = np.zeros(77, dtype=bool)
    txt[:12] = True
    out = TokenDropout(0.9)(txt, rng)
    assert out[0] and out[11] and out.sum() < 12 and not out[12:].any()      # premier et dernier conservés


def test_augmentation_only_when_requested_and_reproducible(feats):
    plain = MultimodalDataset("train", feats[0])
    assert plain[3]["inputs"]["image"]["mask"].all()                          # sans augmentation : rien n'est masqué
    aug = FeatureAugment(patch_dropout=0.5, token_dropout=0.5)
    a1 = MultimodalDataset("train", feats[0], augment=aug, seed=7)[3]["inputs"]["image"]["mask"]
    a2 = MultimodalDataset("train", feats[0], augment=aug, seed=7)[3]["inputs"]["image"]["mask"]
    assert (a1 == a2).all() and not a1.all()                                  # même graine : même masque


def test_pil_augmentation_preserves_size_and_has_no_flip():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8))
    rng = np.random.default_rng(1)
    assert augment_image(img, rng).size == img.size
    same = augment_image(img, rng, scale=(1.0, 1.0), brightness=0, contrast=0)
    assert np.array_equal(np.asarray(same), np.asarray(img))                  # sans paramètres : identité (donc pas de flip)
    assert augment_text("not hateful", rng) == "not hateful"


def test_split_integrity_ok_and_detects_leak(feats):
    d, manifest = feats
    assert verify_split_integrity(d, manifest)
    idx = pd.read_parquet(d / "val_index.parquet")
    idx.loc[0, "group_id"] = "g_train_0"                                      # un groupe d'entraînement dans val
    idx.to_parquet(d / "val_index.parquet", index=False)
    with pytest.raises(ValueError, match="fuite"):
        verify_split_integrity(d, manifest)


def test_split_integrity_detects_wrong_ids(feats):
    d, manifest = feats
    manifest.loc[manifest.sample_id == "hm_test_0", "split"] = "val"
    with pytest.raises(ValueError, match="ne correspond pas"):
        verify_split_integrity(d, manifest)


def test_pos_weight(feats):
    assert pos_weight_from_index(feats[0]) == pytest.approx(8 / 4)           # 12 exemples, 4 positifs (i % 3 == 0)


def test_torch_collate_and_loader_feed_the_fusion_model(feats):
    torch = pytest.importorskip("torch")
    from src.data.dataset import collate_fn, make_loader, model_inputs
    from src.fusion.model import MultimodalFusion
    b = collate_fn([MultimodalDataset("train", feats[0])[i] for i in range(3)])
    assert b["img_tokens"].dtype == torch.float32 and b["has_img"].dtype == torch.bool and b["y"].shape == (3,)
    loader = make_loader("train", feats[0], batch_size=5, shuffle=True, augment=FeatureAugment(0.1, 0.1), seed=0)
    batch = next(iter(loader))
    model = MultimodalFusion(d=64, n_heads=4).eval()
    out = model(**model_inputs(batch))
    assert out["logit"].shape == (5,) and torch.isfinite(out["logit"]).all()
    ids = [b["sample_id"] for b in loader]
    assert sorted(sum(ids, [])) == sorted(f"hm_train_{i}" for i in range(12))  # chaque échantillon vu une fois
