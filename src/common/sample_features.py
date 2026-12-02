"""Cache de représentations SYNTHÉTIQUE (même format que l'étape `features`) pour l'essai de fumée en CI.

Usage : DATA_BASE=data_smoke python -m src.common.sample_features
"""
import numpy as np
import pandas as pd

from src.common.config import get_paths, load_config


def make_sample_features(out_dir, sizes=(64, 32, 32), seed=0):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for split, n in zip(("train", "val", "test"), sizes):
        y = np.arange(n) % 2
        img = rng.normal(size=(n, 50, 768)).astype(np.float16) + y[:, None, None].astype(np.float16) * 0.2
        np.save(out_dir / f"{split}_img.npy", img)
        np.save(out_dir / f"{split}_txt.npy", rng.normal(size=(n, 77, 512)).astype(np.float16))
        mask = np.zeros((n, 77), dtype=bool)
        for i in range(n):
            mask[i, :6 + i % 20] = True
        np.save(out_dir / f"{split}_txt_mask.npy", mask)
        pd.DataFrame(dict(sample_id=[f"hm_{split}_{i}" for i in range(n)], hate_binary=y, group_id=[f"g_{split}_{i}" for i in range(n)],
                          img_path="x", text_clean="t")).to_parquet(out_dir / f"{split}_index.parquet", index=False)


def main():
    P = get_paths(load_config())
    make_sample_features(P.base / "features")
    print("Cache synthétique écrit dans", P.base / "features")


if __name__ == "__main__":
    main()
