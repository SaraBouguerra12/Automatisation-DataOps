"""Augmentations propres à chaque modalité, appliquées UNIQUEMENT à l'entraînement.

Contrainte de cohérence image-légende : un mème est une image ET un texte qui se complètent. Toute augmentation doit
préserver le sens de l'association. D'où les choix suivants :
- pas de retournement horizontal (le texte incrusté dans l'image serait inversé) ;
- recadrage léger seulement (>= 90 % de la surface) pour ne pas couper le texte incrusté ;
- aucune modification du texte brut (retirer un mot comme « not » inverserait le sens de la légende) ;
- sur les représentations en cache : masquage aléatoire d'une petite part des tokens (jamais le jeton de classe image,
  jamais le premier ni le dernier token texte), équivalent à un recadrage / une suppression légère d'information.
"""
import numpy as np


class PatchDropout:
    """Masque une part p des patchs image ; le jeton de classe (position 0) est toujours conservé."""

    def __init__(self, p=0.1):
        self.p = p

    def __call__(self, mask, rng):
        drop = rng.random(mask.shape[0]) < self.p
        drop[0] = False
        return mask & ~drop


class TokenDropout:
    """Masque une part p des tokens texte valides ; le premier et le dernier token valides sont toujours conservés."""

    def __init__(self, p=0.1):
        self.p = p

    def __call__(self, mask, rng):
        valid = np.flatnonzero(mask)
        if len(valid) <= 2:
            return mask
        out = mask.copy()
        inner = valid[1:-1]
        out[inner[rng.random(len(inner)) < self.p]] = False
        return out


class FeatureAugment:
    """Augmentation sur les représentations en cache : agit sur les MASQUES de tokens (les valeurs ne sont pas modifiées)."""

    def __init__(self, patch_dropout=0.0, token_dropout=0.0):
        self.patch = PatchDropout(patch_dropout) if patch_dropout > 0 else None
        self.token = TokenDropout(token_dropout) if token_dropout > 0 else None

    def __call__(self, inputs, rng):
        if self.patch is not None and inputs.get("image") is not None:
            inputs["image"]["mask"] = self.patch(inputs["image"]["mask"], rng)
        if self.token is not None and inputs.get("text") is not None:
            inputs["text"]["mask"] = self.token(inputs["text"]["mask"], rng)
        return inputs


def augment_image(img, rng, scale=(0.9, 1.0), brightness=0.1, contrast=0.1):
    """Augmentation d'une image PIL (utile si l'on dégèle les encodeurs) : recadrage léger + variation de luminosité
    et de contraste. Taille conservée ; pas de retournement."""
    from PIL import ImageEnhance
    w, h = img.size
    s = rng.uniform(*scale)
    cw, ch = max(1, int(round(w * s ** 0.5))), max(1, int(round(h * s ** 0.5)))
    x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    out = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h))
    if brightness > 0:
        out = ImageEnhance.Brightness(out).enhance(1 + rng.uniform(-brightness, brightness))
    if contrast > 0:
        out = ImageEnhance.Contrast(out).enhance(1 + rng.uniform(-contrast, contrast))
    return out


def augment_text(text, rng):
    """Aucune augmentation du texte : toute suppression ou substitution de mot risque d'inverser le sens de la légende."""
    return text
