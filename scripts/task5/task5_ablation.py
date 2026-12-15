
"""Task 5C — Étude d'ablation multimodale.

Compare la baseline complète à trois variantes :
- concat à la place de cross-attention ;
- sans modality dropout ;
- sans perte auxiliaire.

Les checkpoints et résultats sont isolés dans reports/task5/ablation.
"""

import copy
import csv
import json
import time
from pathlib import Path

import yaml

from src.common.config import ROOT, load_config
from src.train import train_one


SEEDS = [1, 2, 3]
EPOCHS = 15
DEVICE = "cpu"

ABLATIONS = {
    "baseline": {
        "fusion": {
            "name": "cross_attention",
            "dim": 256,
            "heads": 4,
            "layers": 2,
            "dropout": 0.1,
        },
        "modality_dropout": 0.15,
        "lambda_aux": 0.30,
    },
    "sans_cross_attention": {
        "fusion": {
            "name": "concat",
            "dim": 256,
            "dropout": 0.1,
        },
        "modality_dropout": 0.15,
        "lambda_aux": 0.30,
    },
    "sans_modality_dropout": {
        "fusion": {
            "name": "cross_attention",
            "dim": 256,
            "heads": 4,
            "layers": 2,
            "dropout": 0.1,
        },
        "modality_dropout": 0.0,
        "lambda_aux": 0.30,
    },
    "sans_perte_auxiliaire": {
        "fusion": {
            "name": "cross_attention",
            "dim": 256,
            "heads": 4,
            "layers": 2,
            "dropout": 0.1,
        },
        "modality_dropout": 0.15,
        "lambda_aux": 0.0,
    },
}


def main():
    params = load_config()
    model_cfg = load_config("configs/model.yaml")

    train_cfg = copy.deepcopy(params["train"])
    train_cfg["epochs"] = EPOCHS

    exp_cfg = copy.deepcopy(params)
    exp_cfg["experiment"] = copy.deepcopy(params["experiment"])
    exp_cfg["experiment"]["name"] = "task5-ablation"

    features_dir = ROOT / "data" / "features"
    base_dir = ROOT / "reports" / "task5" / "ablation"
    base_dir.mkdir(parents=True, exist_ok=True)

    results = []
    total = len(ABLATIONS) * len(SEEDS)
    current = 0

    print("\n===== TASK 5C : ETUDE D'ABLATION =====")
    print(f"Configurations : {len(ABLATIONS)}")
    print(f"Graines : {SEEDS}")
    print(f"Entraînements prévus : {total}")
    print(f"Époques maximum : {EPOCHS}")
    print(f"Device : {DEVICE}")
    print(f"Features : {features_dir}")
    print(f"Sorties : {base_dir}")

    for ablation_name, settings in ABLATIONS.items():
        print(f"\n===== CONFIGURATION : {ablation_name} =====")

        current_model_cfg = copy.deepcopy(model_cfg)
        current_model_cfg["fusion"] = copy.deepcopy(settings["fusion"])
        current_model_cfg["modality_dropout"] = settings["modality_dropout"]
        current_model_cfg["lambda_aux"] = settings["lambda_aux"]

        # Utiliser une variante connue par resolve_config.
        current_model_cfg.setdefault("variants", {})["fusion_retenue"] = {}

        for seed in SEEDS:
            current += 1
            print(f"\n--- Entraînement {current}/{total} : {ablation_name}, seed {seed} ---")

            checkpoint_dir = (
                base_dir / "checkpoints" / ablation_name
            )
            reports_dir = base_dir / "logs" / ablation_name

            start = time.time()

            summary = train_one(
                variant="fusion_retenue",
                seed=seed,
                model_cfg=current_model_cfg,
                train_cfg=train_cfg,
                features_dir=features_dir,
                out_dir=checkpoint_dir,
                reports_dir=reports_dir,
                exp_cfg=exp_cfg,
                epochs=EPOCHS,
                limit=None,
                tracking=True,
                device=DEVICE,
                save_log=False,
            )

            elapsed = time.time() - start

            row = {
                "ablation": ablation_name,
                "seed": seed,
                "best_val_auroc": summary["best_val_auroc"],
                "best_epoch": summary["best_epoch"],
                "epochs_run": summary["epochs_run"],
                "n_params": summary["n_params"],
                "duration_seconds": round(elapsed, 2),
                "fusion": settings["fusion"]["name"],
                "modality_dropout": settings["modality_dropout"],
                "lambda_aux": settings["lambda_aux"],
            }

            results.append(row)

            print(
                f"Résultat : AUROC validation = "
                f"{row['best_val_auroc']:.4f} | "
                f"meilleure époque = {row['best_epoch']} | "
                f"durée = {elapsed / 60:.1f} min"
            )

            # Sauvegarde progressive pour préserver les résultats
            # même si une exécution ultérieure échoue.
            with open(
                base_dir / "ablation_results.json",
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            with open(
                base_dir / "ablation_results.csv",
                "w",
                newline="",
                encoding="utf-8-sig",
            ) as f:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)

    # Résumé par configuration
    grouped = {}
    for row in results:
        grouped.setdefault(row["ablation"], []).append(
            row["best_val_auroc"]
        )

    summary = {}
    for name, values in grouped.items():
        summary[name] = {
            "mean_val_auroc": sum(values) / len(values),
            "std_val_auroc": (
                __import__("statistics").stdev(values)
                if len(values) > 1
                else 0.0
            ),
            "seeds": len(values),
        }

    with open(
        base_dir / "ablation_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n===== RÉSUMÉ FINAL =====")
    for name, values in summary.items():
        print(
            f"{name:25s} "
            f"AUROC = {values['mean_val_auroc']:.4f} "
            f"+/- {values['std_val_auroc']:.4f}"
        )

    print(f"\nRésultats enregistrés dans : {base_dir}")


if __name__ == "__main__":
    main()
