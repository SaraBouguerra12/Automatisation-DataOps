"""Configuration des modèles : fusion des surcharges par variante et validation (sans dépendance à PyTorch)."""
import copy

ENCODER_DIMS = {"clip_image": 768, "clip_text": 512}   # dimensions des tokens du cache (CLIP ViT-B/32)
FUSIONS = ("single", "concat", "cross_attention")
MODALITIES = ("image", "text")


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate_config(c):
    mods = list(c["modalities"])
    if not mods or any(m not in MODALITIES for m in mods):
        raise ValueError(f"modalités invalides : {mods}")
    for m in mods:
        if c["encoders"].get(m) not in ENCODER_DIMS:
            raise ValueError(f"encodeur inconnu pour {m} : {c['encoders'].get(m)}")
    name = c["fusion"]["name"]
    if name not in FUSIONS:
        raise ValueError(f"fusion inconnue : {name}")
    if (name == "single") != (len(mods) == 1):
        raise ValueError("la fusion 'single' est réservée aux modèles unimodaux (une seule modalité)")
    return c


def resolve_config(cfg, variant=None):
    """Configuration d'un modèle : valeurs par défaut + surcharges de la variante (clé `variants` du YAML)."""
    base = {k: v for k, v in cfg.items() if k not in ("variants", "data")}
    if variant is not None:
        variants = cfg.get("variants", {})
        if variant not in variants:
            raise KeyError(f"variante inconnue : {variant} (disponibles : {sorted(variants)})")
        base = deep_merge(base, variants[variant])
    return validate_config(base)
