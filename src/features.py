"""Cache des représentations CLIP (étape DVC `features`).

Pour chaque mème étiqueté (Hateful Memes), calcule UNE fois les tokens des encodeurs gelés et les écrit en demi-précision :
    data/features/<split>_img.npy       [N, 50, 768]   tokens image (jeton de classe + 49 patchs)
    data/features/<split>_txt.npy       [N, 77, 512]   tokens texte (bourrage à 77)
    data/features/<split>_txt_mask.npy  [N, 77]        True = token valide
    data/features/<split>_index.parquet sample_id, label, groupe : MÊME ORDRE que les tableaux
    data/features/meta.json             encodeur, formes, effectifs

Aucun nouveau découpage : les ensembles viennent de la colonne `split` du manifeste (pipeline de la Tâche 3).
Usage : python -m src.features [--limit 64]      (--limit : essai rapide sur quelques exemples par ensemble)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from PIL import Image

from src.common.config import get_paths, load_config

INDEX_COLS = ["sample_id", "hate_binary", "group_id", "img_path", "text_clean"]


def split_frame(manifest, split):
    """Mèmes étiquetés d'un ensemble, triés par sample_id (ordre déterministe)."""
    d = manifest[(manifest.source == "hateful_memes") & (manifest.split == split)]
    return d.sort_values("sample_id").reset_index(drop=True)


def pad_text(t, mask, length):
    """Complète avec des zéros jusqu'à `length` tokens : [B, m, d] -> [B, length, d]."""
    B, m, d = t.shape
    if m > length:
        raise ValueError(f"{m} tokens texte > {length}")
    t_out = np.zeros((B, length, d), dtype=t.dtype)
    m_out = np.zeros((B, length), dtype=bool)
    t_out[:, :m], m_out[:, :m] = t, mask
    return t_out, m_out


def extract_all(manifest, base, out_dir, encode_fn, splits=("train", "val", "test"), batch_size=32,
                max_text_tokens=77, limit=None, log=print):
    """encode_fn(images, textes) -> (tokens image, tokens texte, masque texte) en numpy."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"splits": {}}
    for split in splits:
        df = split_frame(manifest, split)
        if limit:
            df = df.head(limit)
        n, mm, t0 = len(df), {}, time.time()
        for i in range(0, n, batch_size):
            chunk = df.iloc[i:i + batch_size]
            images = [Image.open(base / p).convert("RGB") for p in chunk.img_path]
            v, t, m = encode_fn(images, chunk.text_clean.tolist())
            t, m = pad_text(t, m, max_text_tokens)
            if not (np.isfinite(v).all() and np.isfinite(t).all()):
                raise ValueError(f"valeurs non finies dans le lot {i} de {split}")
            if not mm:  # création des tableaux disque au premier lot (les dimensions viennent de l'encodeur)
                for name, arr in (("img", v), ("txt", t), ("txt_mask", m)):
                    mm[name] = np.lib.format.open_memmap(out_dir / f"{split}_{name}.npy", mode="w+",
                                                         dtype=arr.dtype, shape=(n,) + arr.shape[1:])
            sl = slice(i, i + len(chunk))
            mm["img"][sl], mm["txt"][sl], mm["txt_mask"][sl] = v, t, m
            done = i + len(chunk)
            if (i // batch_size) % 20 == 0 or done == n:
                eta = (time.time() - t0) / done * (n - done) / 60
                log(f"[{split}] {done}/{n} exemples | reste environ {eta:.1f} min")
        for arr in mm.values():
            arr.flush()
        df[INDEX_COLS].to_parquet(out_dir / f"{split}_index.parquet", index=False)
        meta["splits"][split] = dict(n=n, n_hate=int(df.hate_binary.sum()),
                                     img_shape=list(mm["img"].shape), txt_shape=list(mm["txt"].shape))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def make_clip_encoder(name):
    """Encodeur réel : CLIP gelé, tokens en float16 (import paresseux de torch)."""
    from src.fusion.encoders import encode_batch, load_clip
    clip, proc = load_clip(name)

    def fn(images, texts):
        v, t, m = encode_batch(clip, proc, images, texts)
        return v.cpu().numpy().astype(np.float16), t.cpu().numpy().astype(np.float16), m.cpu().numpy()

    return fn


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="nombre max d'exemples par ensemble (essai rapide)")
    args = ap.parse_args(argv)
    cfg = load_config()
    P = get_paths(cfg)
    fc = cfg["features"]
    manifest = pd.read_parquet(P.processed / "manifest.parquet")
    meta = extract_all(manifest, P.base, P.base / "features", make_clip_encoder(cfg["fusion"]["encoder"]),
                       splits=fc["splits"], batch_size=fc["batch_size"], max_text_tokens=fc["max_text_tokens"], limit=args.limit)
    meta["encoder"] = cfg["fusion"]["encoder"]
    (P.base / "features" / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta["splits"], indent=2))


if __name__ == "__main__":
    main()
