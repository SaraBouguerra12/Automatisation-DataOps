"""Modèle unimodal : moyenne masquée des tokens d'UNE modalité (baseline)."""
import torch.nn as nn

from src.fusion.model import masked_mean


class SingleModality(nn.Module):
    def __init__(self, modality):
        super().__init__()
        self.modality = modality

    def forward(self, h_i, m_i, h_t, m_t):
        if self.modality == "image":
            p = masked_mean(h_i, m_i)
            return dict(z=p, p_i=p, p_t=None)
        p = masked_mean(h_t, m_t)
        return dict(z=p, p_i=None, p_t=p)
