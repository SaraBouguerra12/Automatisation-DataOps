"""Modules de fusion (même interface) : forward(h_i, m_i, h_t, m_t) -> dict(z, p_i, p_t[, gate]).

Les imports de PyTorch sont différés pour que `late.py` (numpy) reste utilisable sans PyTorch.
"""


def build_fusion(fcfg, modalities):
    d, dropout = fcfg["dim"], fcfg.get("dropout", 0.1)
    name = fcfg["name"]
    if name == "concat":
        from src.models.fusion.concat import ConcatFusion
        return ConcatFusion(d, dropout)
    if name == "cross_attention":
        from src.models.fusion.cross_attention import CrossAttentionFusion
        return CrossAttentionFusion(d, fcfg.get("heads", 4), fcfg.get("layers", 2), dropout)
    if name == "single":
        from src.models.fusion.single import SingleModality
        return SingleModality(modalities[0])
    raise ValueError(f"fusion inconnue : {name}")
