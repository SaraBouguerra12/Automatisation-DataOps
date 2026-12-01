import numpy as np
import pandas as pd
import pytest

from src.common.config import get_paths, load_config
from src.common.sample_data import make_sample_raw


@pytest.fixture()
def sample_env(tmp_path, monkeypatch):
    """Environnement isolé : données synthétiques dans un dossier temporaire."""
    monkeypatch.setenv("DATA_BASE", str(tmp_path / "data"))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    P = get_paths(load_config())
    make_sample_raw(P)
    return P


@pytest.fixture()
def feats(tmp_path):
    """Cache de représentations synthétique au format de l'étape `features` (12 / 4 / 4 exemples)."""
    n_per = {"train": 12, "val": 4, "test": 4}
    rows, rng = [], np.random.default_rng(0)
    for split, n in n_per.items():
        np.save(tmp_path / f"{split}_img.npy", rng.normal(size=(n, 50, 768)).astype(np.float16))
        np.save(tmp_path / f"{split}_txt.npy", rng.normal(size=(n, 77, 512)).astype(np.float16))
        mask = np.zeros((n, 77), dtype=bool)
        for i in range(n):
            mask[i, :5 + 3 * i] = True
        np.save(tmp_path / f"{split}_txt_mask.npy", mask)
        idx = pd.DataFrame(dict(sample_id=[f"hm_{split}_{i}" for i in range(n)], hate_binary=[int(i % 3 == 0) for i in range(n)],
                                group_id=[f"g_{split}_{i}" for i in range(n)], img_path="x", text_clean="t"))
        idx.to_parquet(tmp_path / f"{split}_index.parquet", index=False)
        rows += [dict(sample_id=s, source="hateful_memes", split=split) for s in idx.sample_id]
    return tmp_path, pd.DataFrame(rows)
