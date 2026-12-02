"""Métriques d'évaluation, agrégation sur plusieurs graines et tests de significativité (sans PyTorch)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

from src.models.fusion.late import choose_weight, late_fusion_logits

ORDER = ["unimodal_image", "unimodal_text", "fusion_tardive", "fusion_simple", "fusion_retenue"]
NAMES = {"unimodal_image": ("Unimodal image", "image"), "unimodal_text": ("Unimodal texte", "texte"),
         "fusion_tardive": ("Fusion tardive (moyenne des logits)", "image + texte"),
         "fusion_simple": ("Fusion simple (concaténation)", "image + texte"),
         "fusion_retenue": ("Fusion retenue (attention croisée + GMU)", "image + texte")}
MASKED = ("fusion_simple", "fusion_retenue")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def best_threshold(y, logits, grid=None):
    """Seuil de décision maximisant le F1 (classe « haineux ») : à choisir sur la VALIDATION uniquement."""
    p = sigmoid(logits)
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    return float(grid[int(np.argmax([f1_score(y, p >= t, zero_division=0) for t in grid]))])


def classification_metrics(y, logits, threshold):
    p = sigmoid(logits)
    pred = (p >= threshold).astype(int)
    return dict(auroc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)),
                f1=float(f1_score(y, pred, zero_division=0)), f1_macro=float(f1_score(y, pred, average="macro", zero_division=0)),
                accuracy=float(accuracy_score(y, pred)), precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)), threshold=float(threshold))


def bootstrap_auc_diff(y, score_a, score_b, n_boot=1000, seed=0):
    """Différence d'AUROC (A - B) sur le test, avec intervalle de confiance à 95 % par bootstrap apparié.
    p_value : proportion de rééchantillonnages où A ne fait pas mieux que B (test unilatéral)."""
    y, a, b = np.asarray(y), np.asarray(score_a), np.asarray(score_b)
    rng, diffs = np.random.default_rng(seed), []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    d = np.array(diffs)
    return dict(diff=float(roc_auc_score(y, a) - roc_auc_score(y, b)), ci_low=float(np.percentile(d, 2.5)),
                ci_high=float(np.percentile(d, 97.5)), p_value=float((d <= 0).mean()))


def _mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def _fmt(values, nd=3):
    m, s = _mean_std(values)
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def summarize_runs(preds, meta, n_boot=1000):
    """preds[(variante, graine)] = dict(val, test, y_val, y_test[, masked={'image': logits, 'text': logits}])  (logits)
    meta[(variante, graine)]  = dict(n_params, epoch_time_s, ...)
    Retourne (tableau comparatif, métriques numériques imbriquées pour DVC / MLflow, détails : masquage et significativité)."""
    if not preds:
        raise ValueError("aucune prédiction à résumer")
    preds, meta = dict(preds), dict(meta)
    for s in sorted({s for (v, s) in preds if v == "unimodal_image"}):   # fusion tardive : poids choisi sur la validation
        if ("unimodal_text", s) not in preds:
            continue
        a, b = preds[("unimodal_image", s)], preds[("unimodal_text", s)]
        w, _ = choose_weight(a["val"], b["val"], a["y_val"])
        preds[("fusion_tardive", s)] = dict(val=late_fusion_logits(a["val"], b["val"], w), test=late_fusion_logits(a["test"], b["test"], w),
                                            y_val=a["y_val"], y_test=a["y_test"])
        ma, mb = meta.get(("unimodal_image", s), {}), meta.get(("unimodal_text", s), {})
        meta[("fusion_tardive", s)] = dict(n_params=ma.get("n_params", 0) + mb.get("n_params", 0),
                                           epoch_time_s=ma.get("epoch_time_s", 0.0) + mb.get("epoch_time_s", 0.0))
    variants = [v for v in ORDER if any(k[0] == v for k in preds)]
    seeds_of = {v: sorted(s for (vv, s) in preds if vv == v) for v in variants}
    per_run = {k: classification_metrics(e["y_test"], e["test"], best_threshold(e["y_val"], e["val"])) for k, e in preds.items()}

    rows, metrics, details = [], {}, {"masking": {}, "significance": {}}
    for v in variants:
        ms = [per_run[(v, s)] for s in seeds_of[v]]
        mt = [meta.get((v, s), {}) for s in seeds_of[v]]
        n_params = float(np.mean([m.get("n_params", 0) for m in mt]))
        t_epoch = float(np.mean([m.get("epoch_time_s", 0.0) for m in mt]))
        rows.append({"Modèle": NAMES[v][0], "Modalités": NAMES[v][1], "AUROC (test)": _fmt([m["auroc"] for m in ms]),
                     "F1 macro (test)": _fmt([m["f1_macro"] for m in ms]), "AP (test)": _fmt([m["ap"] for m in ms]),
                     "Paramètres": f"{n_params:,.0f}".replace(",", " "), "Temps / époque (s)": f"{t_epoch:.1f}", "Graines": len(ms)})
        metrics[v] = {"n_params": n_params, "epoch_time_s": t_epoch, "n_seeds": len(ms)}
        for k in ("auroc", "f1_macro", "ap", "f1", "accuracy", "precision", "recall"):
            mean, std = _mean_std([m[k] for m in ms])
            metrics[v][f"test_{k}_mean"], metrics[v][f"test_{k}_std"] = mean, std

    for v in MASKED:                                                      # que se passe-t-il si on masque une modalité ?
        if v not in variants or not all("masked" in preds[(v, s)] for s in seeds_of[v]):
            continue
        res = {"complet": [per_run[(v, s)]["auroc"] for s in seeds_of[v]]}
        for mod, label in (("image", "image masquée"), ("text", "texte masqué")):
            res[label] = [float(roc_auc_score(preds[(v, s)]["y_test"], sigmoid(preds[(v, s)]["masked"][mod]))) for s in seeds_of[v]]
        details["masking"][v] = {k: _fmt(vals) for k, vals in res.items()}
        metrics.setdefault("masking", {})[v] = {}
        for k, vals in res.items():
            key = f"auroc_{k.replace(' ', '_')}"
            metrics[v][f"{key}_mean"], metrics[v][f"{key}_std"] = _mean_std(vals)
            metrics["masking"][v][k.replace(" ", "_")] = metrics[v][f"{key}_mean"]

    y = next(iter(preds.values()))["y_test"]
    mean_logits = {v: np.mean([preds[(v, s)]["test"] for s in seeds_of[v]], axis=0) for v in variants}   # moyenne des graines
    uni = [v for v in ("unimodal_image", "unimodal_text") if v in variants]
    if uni:
        best_uni = max(uni, key=lambda v: metrics[v]["test_auroc_mean"])
        for a, b in (("fusion_retenue", best_uni), ("fusion_retenue", "fusion_simple"), ("fusion_simple", best_uni),
                     ("fusion_retenue", "fusion_tardive")):
            if a in variants and b in variants:
                details["significance"][f"{a}_vs_{b}"] = bootstrap_auc_diff(y, mean_logits[a], mean_logits[b], n_boot)
        details["best_unimodal"] = best_uni
    details["late_fusion_weights"] = {}
    for (v, s), e in preds.items():
        if v == "fusion_tardive":
            a, b = preds[("unimodal_image", s)], preds[("unimodal_text", s)]
            details["late_fusion_weights"][str(s)] = choose_weight(a["val"], b["val"], a["y_val"])[0]
    metrics["significance"] = dict(details["significance"])
    return pd.DataFrame(rows), metrics, details


def to_markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)
