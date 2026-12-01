"""Encodeurs : un par modalité, représentation de dimension commune d.

Les tokens CLIP (encodeurs gelés) sont calculés en amont par l'étape DVC `features` ; l'encodeur entraînable de chaque
modalité est la projection vers l'espace commun, avec un plongement de type et un jeton « absent » appris.
"""
import torch
import torch.nn as nn

from src.models.config import ENCODER_DIMS


class ModalityEncoder(nn.Module):
    def __init__(self, d_in, d):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d), nn.LayerNorm(d))
        self.type_emb = nn.Parameter(torch.zeros(1, 1, d))
        self.absent = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.type_emb, std=0.02)
        nn.init.normal_(self.absent, std=0.02)

    def forward(self, x, mask, present):
        """x : [B, L, d_in], mask : [B, L] (True = token valide), present : [B] (True = modalité présente).
        Modalité absente : jeton appris en première position, tout le reste masqué (son contenu n'a aucun effet)."""
        h = self.proj(x) + self.type_emb
        h = torch.where(present[:, None, None], h, self.absent.expand_as(h))
        m = (mask & present[:, None]).clone()
        m[:, 0] |= ~present
        return h, m


def build_encoder(name, d):
    return ModalityEncoder(ENCODER_DIMS[name], d)
