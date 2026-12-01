"""Fusion tardive (niveau décision) : moyenne pondérée des prédictions de deux modèles unimodaux déjà entraînés.

Sans entraînement supplémentaire : utilisée à l'évaluation à partir des logits sauvegardés de l'unimodal image et de
l'unimodal texte. Le poids est choisi sur la VALIDATION uniquement.
"""
import numpy as np


def late_fusion_logits(logit_i, logit_t, w=0.5):
    return w * np.asarray(logit_i) + (1.0 - w) * np.asarray(logit_t)


def choose_weight(logit_i, logit_t, y, grid=None):
    """Poids w de l'image maximisant l'AUROC sur la validation (grille de 0 à 1)."""
    from sklearn.metrics import roc_auc_score
    grid = np.linspace(0.0, 1.0, 21) if grid is None else grid
    scores = [roc_auc_score(y, late_fusion_logits(logit_i, logit_t, w)) for w in grid]
    return float(grid[int(np.argmax(scores))]), float(max(scores))
