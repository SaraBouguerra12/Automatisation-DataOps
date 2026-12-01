"""Têtes de prédiction."""
import torch.nn as nn


class ClassificationHead(nn.Module):
    """Classification binaire : retourne un logit par échantillon."""

    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, z):
        return self.net(z).squeeze(-1)
