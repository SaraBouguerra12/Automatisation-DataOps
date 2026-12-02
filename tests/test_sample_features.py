"""Le cache synthétique de l'essai de fumée a le format de l'étape `features` et se charge comme le vrai cache."""
import numpy as np

from src.common.sample_features import make_sample_features
from src.data.dataset import MultimodalDataset, collate_numpy, pos_weight_from_index


def test_synthetic_cache_loads_like_the_real_one(tmp_path):
    make_sample_features(tmp_path, sizes=(16, 8, 8))
    ds = MultimodalDataset("train", tmp_path)
    b = collate_numpy([ds[i] for i in range(4)])
    assert len(ds) == 16 and b["img_tokens"].shape == (4, 50, 768) and b["txt_tokens"].shape[2] == 512
    assert b["has_img"].all() and np.isfinite(b["img_tokens"]).all()
    assert pos_weight_from_index(tmp_path) == 1.0                      # classes équilibrées dans le cache synthétique
