"""Chargement des données multimodales pour l'apprentissage (Tâche 4, partie A).

Lit le cache produit par l'étape DVC `features` (donc par le pipeline) : aucun prétraitement dupliqué, aucun nouveau
découpage. Chaque échantillon contient les deux modalités, la cible et un MASQUE DE PRÉSENCE par modalité.
"""
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from torch.utils.data import Dataset
except ImportError:  # permet de tester la logique sans PyTorch
    Dataset = object

SPLITS = ("train", "val", "test")
DIMS = {"image": (50, 768), "text": (77, 512)}


class MultimodalDataset(Dataset):
    """Un échantillon = {'inputs': {'image': {tokens, mask} | None, 'text': {tokens, mask} | None},
    'mask': {'image': bool, 'text': bool}, 'y': float, 'sample_id': str}."""

    def __init__(self, split, features_dir, modalities=("image", "text"), augment=None, force_missing=(), seed=0):
        if split not in SPLITS:
            raise ValueError(f"split inconnu : {split}")
        d = Path(features_dir)
        self.split, self.modalities = split, tuple(modalities)
        self.index = pd.read_parquet(d / f"{split}_index.parquet")
        self.img = np.load(d / f"{split}_img.npy", mmap_mode="r")
        self.txt = np.load(d / f"{split}_txt.npy", mmap_mode="r")
        self.txt_mask = np.load(d / f"{split}_txt_mask.npy")
        if not (len(self.index) == len(self.img) == len(self.txt) == len(self.txt_mask)):
            raise ValueError("index et tableaux de représentations de tailles différentes")
        self.augment, self.force_missing = augment, set(force_missing)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.index)

    def _present(self, name):
        return name in self.modalities and name not in self.force_missing

    def __getitem__(self, i):
        row = self.index.iloc[i]
        inputs = {"image": None, "text": None}
        if self._present("image"):
            inputs["image"] = dict(tokens=np.asarray(self.img[i], dtype=np.float32), mask=np.ones(self.img.shape[1], dtype=bool))
        if self._present("text"):
            inputs["text"] = dict(tokens=np.asarray(self.txt[i], dtype=np.float32), mask=self.txt_mask[i].copy())
        if self.augment is not None:  # entraînement uniquement : le DataLoader de val/test n'en reçoit pas
            inputs = self.augment(inputs, self.rng)
        return {"inputs": inputs, "mask": {k: v is not None for k, v in inputs.items()},
                "y": float(row.hate_binary), "sample_id": row.sample_id}


def collate_numpy(batch):
    """Empile par modalité. Texte : tronqué à la longueur maximale du lot (moins de calcul). Modalité absente :
    zéros et masque de présence à False (le modèle la remplace par son jeton « absent »)."""
    B = len(batch)
    n_img, d_img = DIMS["image"]
    d_txt = DIMS["text"][1]
    lens = [int(np.flatnonzero(b["inputs"]["text"]["mask"]).max()) + 1 for b in batch
            if b["inputs"]["text"] is not None and b["inputs"]["text"]["mask"].any()]
    L = max(lens) if lens else 1
    img = np.zeros((B, n_img, d_img), dtype=np.float32)
    img_mask = np.zeros((B, n_img), dtype=bool)
    txt = np.zeros((B, L, d_txt), dtype=np.float32)
    txt_mask = np.zeros((B, L), dtype=bool)
    for k, b in enumerate(batch):
        if b["inputs"]["image"] is not None:
            img[k], img_mask[k] = b["inputs"]["image"]["tokens"], b["inputs"]["image"]["mask"]
        if b["inputs"]["text"] is not None:
            txt[k], txt_mask[k] = b["inputs"]["text"]["tokens"][:L], b["inputs"]["text"]["mask"][:L]
    return dict(img_tokens=img, txt_tokens=txt, img_mask=img_mask, txt_mask=txt_mask,
                has_img=np.array([b["mask"]["image"] for b in batch]), has_txt=np.array([b["mask"]["text"] for b in batch]),
                y=np.array([b["y"] for b in batch], dtype=np.float32), sample_id=[b["sample_id"] for b in batch])


def collate_fn(batch):
    """Version PyTorch : mêmes tableaux convertis en tenseurs."""
    import torch
    out = collate_numpy(batch)
    return {k: (v if k == "sample_id" else torch.from_numpy(v)) for k, v in out.items()}


MODEL_INPUT_KEYS = ("img_tokens", "txt_tokens", "img_mask", "txt_mask", "has_img", "has_txt")


def model_inputs(batch):
    """Sous-ensemble du lot à passer au modèle : model(**model_inputs(batch))."""
    return {k: batch[k] for k in MODEL_INPUT_KEYS}


def make_loader(split, features_dir, batch_size=32, shuffle=False, augment=None, force_missing=(), seed=0, num_workers=0):
    import torch
    from torch.utils.data import DataLoader
    ds = MultimodalDataset(split, features_dir, augment=augment, force_missing=force_missing, seed=seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, num_workers=num_workers, generator=g)


def pos_weight_from_index(features_dir, split="train"):
    """Poids de la classe minoritaire pour la perte : n_négatifs / n_positifs (calculé sur l'ensemble d'entraînement)."""
    y = pd.read_parquet(Path(features_dir) / f"{split}_index.parquet").hate_binary.astype(int)
    return float((y == 0).sum() / (y == 1).sum())


def verify_split_integrity(features_dir, manifest):
    """Garantit que les ensembles du cache sont EXACTEMENT ceux du pipeline et sans fuite : mêmes identifiants que le
    manifeste, ensembles disjoints, aucun groupe (images quasi identiques ou textes identiques) sur deux ensembles."""
    d = Path(features_dir)
    idx = {s: pd.read_parquet(d / f"{s}_index.parquet") for s in SPLITS}
    hm = manifest[manifest.source == "hateful_memes"]
    for s in SPLITS:
        expected = set(hm[hm.split == s].sample_id)
        if set(idx[s].sample_id) != expected:
            raise ValueError(f"ensemble {s} : le cache ne correspond pas au manifeste")
    groups = {s: set(idx[s].group_id) for s in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if groups[a] & groups[b]:
            raise ValueError(f"fuite : des groupes sont partagés entre {a} et {b}")
    return True
