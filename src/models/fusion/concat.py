"""Fusion simple (baseline) : concaténation des vecteurs moyens des deux modalités, puis MLP."""
import torch
import torch.nn as nn

from src.fusion.model import masked_mean


class ConcatFusion(nn.Module):
    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout))

    def forward(self, h_i, m_i, h_t, m_t):
        p_i, p_t = masked_mean(h_i, m_i), masked_mean(h_t, m_t)
        return dict(z=self.mlp(torch.cat([p_i, p_t], dim=-1)), p_i=p_i, p_t=p_t)
