"""Évaluation finale (partie E) : l'ensemble de test n'est évalué qu'ici, une fois par modèle final.

Produit : reports/metrics.json (suivi par DVC), results_table.csv / .md, details.json (masquage d'une modalité, significativité),
plots/ (courbes d'apprentissage, matrice de confusion) et un run MLflow « evaluation ».
"""
import argparse
import contextlib
import json

import torch

from src.common.config import get_paths, load_config
from src.metrics import MASKED, summarize_runs, to_markdown, best_threshold, sigmoid
from src.fusion.tracking import tracked_run
from src.models.multimodal import build_model
from src.train import flat, make_loader_ex, models_dir, predict


def load_checkpoint(path, model_cfg, variant, device="cpu"):
    ck = torch.load(path, map_location=device)
    model = build_model(model_cfg, variant).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def plot_results(preds, meta, plots_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
    except ImportError:
        print("matplotlib absent : graphiques ignorés (pip install matplotlib)")
        return
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for (v, s), m in meta.items():
        h = m.get("history")
        if not h:
            continue
        ep = [r["epoch"] for r in h]
        if v == "fusion_retenue":
            ax[0].plot(ep, [r["train_loss"] for r in h], color="tab:blue", alpha=0.7, label="train" if s == min(k[1] for k in meta) else None)
            ax[0].plot(ep, [r["val_loss"] for r in h], color="tab:red", alpha=0.7, label="validation" if s == min(k[1] for k in meta) else None)
        ax[1].plot(ep, [r["val_auroc"] for r in h], alpha=0.6, label=v if s == min(k[1] for k in meta) else None)
    ax[0].set(title="Fusion retenue : perte", xlabel="époque", ylabel="perte (BCE pondérée)")
    ax[1].set(title="AUROC de validation", xlabel="époque", ylabel="AUROC")
    for a in ax:
        a.legend(fontsize=7)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "learning_curves.png", dpi=150)
    plt.close(fig)
    keys = sorted(k for k in preds if k[0] == "fusion_retenue")
    if keys:
        e = preds[keys[0]]
        th = best_threshold(e["y_val"], e["val"])
        cm = confusion_matrix(e["y_test"].astype(int), (sigmoid(e["test"]) >= th).astype(int))
        ConfusionMatrixDisplay(cm, display_labels=["non haineux", "haineux"]).plot(cmap="Blues", colorbar=False)
        plt.title(f"Fusion retenue (graine {keys[0][1]}), test, seuil {th:.2f}")
        plt.savefig(plots_dir / "confusion_fusion_retenue.png", dpi=150, bbox_inches="tight")
        plt.close()


def evaluate_all(model_cfg, train_cfg, features_dir, models_path, reports_dir, exp_cfg, tracking=True, device="cpu", log=print):
    bs = model_cfg["data"]["batch_size"]
    preds, meta = {}, {}
    val_loader = make_loader_ex("val", features_dir, bs, False)
    test_loader = make_loader_ex("test", features_dir, bs, False)
    for v in train_cfg["variants"]:
        for s in train_cfg["seeds"]:
            ck, lg = models_path / f"{v}_seed{s}.pt", reports_dir / "train_logs" / f"{v}_seed{s}.json"
            if not ck.exists():
                log(f"modèle absent, ignoré : {ck.name}")
                continue
            model = load_checkpoint(ck, model_cfg, v, device)
            pv, yv, _ = predict(model, val_loader, device)
            pt, yt, _ = predict(model, test_loader, device)
            entry = dict(val=pv, test=pt, y_val=yv, y_test=yt)
            if v in MASKED:   # masquage d'une modalité au test
                entry["masked"] = {m: predict(model, make_loader_ex("test", features_dir, bs, False, force_missing=(m,)), device)[0]
                                   for m in ("image", "text")}
            preds[(v, s)] = entry
            meta[(v, s)] = json.loads(lg.read_text(encoding="utf-8")) if lg.exists() else {}
    table, metrics, details = summarize_runs(preds, meta)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (reports_dir / "details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    table.to_csv(reports_dir / "results_table.csv", index=False)
    (reports_dir / "results_table.md").write_text(to_markdown(table), encoding="utf-8")
    (reports_dir / "plots").mkdir(parents=True, exist_ok=True)
    plot_results(preds, meta, reports_dir / "plots")
    ctx = tracked_run(exp_cfg, "evaluation", {"variants": train_cfg["variants"], "seeds": train_cfg["seeds"]},
                      {"model_type": "evaluation"}) if tracking else contextlib.nullcontext(None)
    with ctx as mlf:
        if mlf:
            nums = {k: v for k, v in flat(metrics).items() if isinstance(v, (int, float))}
            mlf.log_metrics({k.replace(" ", "_"): float(v) for k, v in nums.items()})
            for f in ("metrics.json", "details.json", "results_table.csv", "results_table.md"):
                mlf.log_artifact(str(reports_dir / f))
            if (reports_dir / "plots").exists():
                mlf.log_artifacts(str(reports_dir / "plots"))
    return table, metrics, details


def main(argv=None):
    argparse.ArgumentParser().parse_args(argv)
    cfg, model_cfg = load_config(), load_config("configs/model.yaml")
    P = get_paths(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    table, metrics, details = evaluate_all(model_cfg, cfg["train"], P.base / "features", models_dir(), P.reports, cfg["experiment"],
                                           device=device)
    print(table.to_string(index=False))
    print("\nMasquage d'une modalité (AUROC test) :", json.dumps(details["masking"], ensure_ascii=False, indent=2))
    print("\nSignificativité (différence d'AUROC, IC 95 % bootstrap) :", json.dumps(details["significance"], indent=2))
    print("\nRésultats écrits dans", P.reports)


if __name__ == "__main__":
    main()
