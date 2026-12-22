"""Assemble encodeurs + fusion + tête à partir de la configuration (configs/model.yaml)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.config import resolve_config
from src.models.encoders import build_encoder
from src.models.fusion import build_fusion
from src.models.heads import ClassificationHead


def modality_dropout(has_i, has_t, p):
    """Retire aléatoirement une modalité uniquement si les deux sont présentes."""
    both = has_i & has_t

    drop_i = (torch.rand(has_i.shape, device=has_i.device) < p) & both
    drop_t = (torch.rand(has_t.shape, device=has_t.device) < p) & both & ~drop_i

    return has_i & ~drop_i, has_t & ~drop_t


class MultimodalModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if not cfg.get("freeze_encoders", True):
            raise NotImplementedError("Le dégel des encodeurs CLIP n'est pas géré avec le cache de représentations (Tâche 5).")
        self.modalities = tuple(cfg["modalities"])
        d = cfg["fusion"]["dim"]
        self.enc = nn.ModuleDict({m: build_encoder(cfg["encoders"][m], d) for m in self.modalities})
        self.fusion = build_fusion(cfg["fusion"], self.modalities)
        self.head = ClassificationHead(d, cfg["fusion"].get("dropout", 0.1))
        self.aux = nn.ModuleDict({m: nn.Linear(d, 1) for m in self.modalities})  # têtes unimodales auxiliaires
        self.p_md = float(cfg.get("modality_dropout", 0.0))

    def forward(self, img_tokens, txt_tokens, img_mask, txt_mask, has_img=None, has_txt=None):
        B, dev = img_tokens.size(0), img_tokens.device
        ones = torch.ones(B, dtype=torch.bool, device=dev)
        has_img = ones if has_img is None else has_img
        has_txt = ones if has_txt is None else has_txt
        if self.training and self.p_md > 0 and len(self.modalities) == 2:
            has_img, has_txt = modality_dropout(has_img, has_txt, self.p_md)
        h_i = m_i = h_t = m_t = None
        if "image" in self.modalities:
            h_i, m_i = self.enc["image"](img_tokens, img_mask, has_img)
        if "text" in self.modalities:
            h_t, m_t = self.enc["text"](txt_tokens, txt_mask, has_txt)
        out = self.fusion(h_i, m_i, h_t, m_t)
        res = dict(logit=self.head(out["z"]), gate=out.get("gate"), has_img=has_img, has_txt=has_txt)
        if out.get("p_i") is not None:
            res["logit_i"] = self.aux["image"](out["p_i"]).squeeze(-1)
        if out.get("p_t") is not None:
            res["logit_t"] = self.aux["text"](out["p_t"]).squeeze(-1)
        return res


def build_model(cfg, variant=None):
    """cfg : contenu de configs/model.yaml ; variant : clé de `variants` (unimodal_image, fusion_simple, ...)."""
    return MultimodalModel(resolve_config(cfg, variant))


def compute_loss(out, y, pos_weight=None, lambda_aux=0.0):
    """L = BCE_w(logit, y) + lambda * somme des BCE_w unimodales, pour les modalités PRÉSENTES uniquement."""
    pw = None if pos_weight is None else torch.as_tensor(pos_weight, dtype=y.dtype, device=y.device)
    main = F.binary_cross_entropy_with_logits(out["logit"], y, pos_weight=pw)
    aux = torch.zeros((), dtype=main.dtype, device=main.device)
    for key, flag in (("logit_i", "has_img"), ("logit_t", "has_txt")):
        if out.get(key) is not None and out[flag].any():
            keep = out[flag]
            aux = aux + F.binary_cross_entropy_with_logits(out[key][keep], y[keep], pos_weight=pw)
    return main + lambda_aux * aux, dict(main=main.detach(), aux=aux.detach())


def count_parameters(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
