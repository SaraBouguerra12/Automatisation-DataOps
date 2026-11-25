"""Cache des représentations : formes, ordre, bourrage, ensembles (sans PyTorch : encodeur simulé)."""
import json

import numpy as np
import pandas as pd
from PIL import Image

from src.features import extract_all, pad_text, split_frame


def fake_encoder(images, texts):
    B = len(images)
    seeds = [int(np.asarray(im).sum()) % 1000 for im in images]
    v = np.stack([np.random.default_rng(s).normal(size=(50, 768)) for s in seeds]).astype(np.float16)
    m_len = max(len(t.split()) for t in texts) + 2
    t = np.random.default_rng(0).normal(size=(B, m_len, 512)).astype(np.float16)
    mask = np.zeros((B, m_len), dtype=bool)
    for i, txt in enumerate(texts):
        mask[i, :len(txt.split()) + 2] = True
    return v, t, mask


def make_manifest(tmp_path, n=9):
    rows = []
    for i in range(n):
        p = f"img_{i}.png"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (40, 40, 3), dtype=np.uint8)).save(tmp_path / p)
        rows.append(dict(sample_id=f"hm_{i:05d}", source="hateful_memes", split=["train", "train", "val"][i % 3],
                         hate_binary=i % 2, group_id=f"g{i}", img_path=p, text_clean="un texte " * (1 + i % 3)))
    rows.append(dict(sample_id="s140_1", source="sentiment140", split="train", hate_binary=pd.NA, group_id="s1",
                     img_path=None, text_clean="tweet"))
    return pd.DataFrame(rows).astype({"hate_binary": "Int64"})


def test_pad_text_shapes_and_mask():
    t, m = pad_text(np.ones((2, 5, 4), dtype=np.float16), np.ones((2, 5), dtype=bool), 8)
    assert t.shape == (2, 8, 4) and m.sum() == 10 and t[:, 5:].sum() == 0


def test_extract_all_writes_aligned_cache(tmp_path):
    manifest = make_manifest(tmp_path)
    out = tmp_path / "features"
    meta = extract_all(manifest, tmp_path, out, fake_encoder, splits=("train", "val"), batch_size=4,
                       max_text_tokens=77, log=lambda *_: None)
    tr = split_frame(manifest, "train")
    img = np.load(out / "train_img.npy", mmap_mode="r")
    txt = np.load(out / "train_txt.npy", mmap_mode="r")
    mask = np.load(out / "train_txt_mask.npy")
    idx = pd.read_parquet(out / "train_index.parquet")
    assert img.shape == (len(tr), 50, 768) and img.dtype == np.float16
    assert txt.shape == (len(tr), 77, 512) and mask.shape == (len(tr), 77)
    assert list(idx.sample_id) == list(tr.sample_id)          # même ordre que les tableaux
    assert "s140_1" not in set(idx.sample_id)                  # uniquement Hateful Memes
    assert meta["splits"]["val"]["n"] == len(split_frame(manifest, "val"))
    assert json.loads((out / "meta.json").read_text())["splits"]["train"]["n"] == len(tr)
    assert np.isfinite(np.asarray(img)).all() and (mask.sum(1) > 0).all()


def test_limit_restricts_samples(tmp_path):
    manifest = make_manifest(tmp_path)
    meta = extract_all(manifest, tmp_path, tmp_path / "f", fake_encoder, splits=("train",), batch_size=2,
                       limit=3, log=lambda *_: None)
    assert meta["splits"]["train"]["n"] == 3
