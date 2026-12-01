"""Fusion retenue en Tâche 3 : attention croisée bidirectionnelle (L blocs) + unité à porte GMU.

Équations (4), (5) : blocs texte <- image et image <- texte ; équation (6) : pooling masqué et porte
g = sigma(W_g [p_I ; p_T]), z = g * tanh(W_1 p_I) + (1 - g) * tanh(W_2 p_T).
"""
import torch
import torch.nn as nn

from src.fusion.model import CrossBlock, masked_mean


class CrossAttentionFusion(nn.Module):
    def __init__(self, d, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList(CrossBlock(d, n_heads, dropout) for _ in range(n_layers))
        self.gate, self.w_i, self.w_t = nn.Linear(2 * d, d), nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, h_i, m_i, h_t, m_t):
        for blk in self.blocks:
            h_t, h_i = blk(h_t, h_i, m_t, m_i)
        p_i, p_t = masked_mean(h_i, m_i), masked_mean(h_t, m_t)
        g = torch.sigmoid(self.gate(torch.cat([p_i, p_t], dim=-1)))
        z = g * torch.tanh(self.w_i(p_i)) + (1 - g) * torch.tanh(self.w_t(p_t))
        return dict(z=z, p_i=p_i, p_t=p_t, gate=g)
