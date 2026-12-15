
"""Tâche 5B : optimisation des hyperparamètres avec Optuna et MLflow."""

import copy
import json
import random
from pathlib import Path

import numpy as np
import optuna
import torch
import yaml

from src.common.config import ROOT, load_config
from src.train import train_one


# ============================================================
# PARAMÈTRES GÉNÉRAUX
# ============================================================

VARIANT = "fusion_retenue"
SEED = 42

N_TRIALS = 2
EPOCHS_PER_TRIAL = 5

OUTPUT_DIR = ROOT / "reports" / "task5"
CHECKPOINT_DIR = OUTPUT_DIR / "optuna_checkpoints"
LOG_DIR = OUTPUT_DIR / "optuna_trial_logs"

STUDY_DB = OUTPUT_DIR / "optuna_study.db"

DEVICE = "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# OBJECTIF OPTUNA
# ============================================================

def objective(trial):

    # Même graine pour tous les essais : comparaison plus équitable.
    set_seed(SEED)

    # Charger séparément les deux fichiers YAML.
    model_cfg = copy.deepcopy(load_config("configs/model.yaml"))
    params_cfg = copy.deepcopy(load_config("configs/params.yaml"))

    train_cfg = copy.deepcopy(params_cfg["train"])

    # --------------------------------------------------------
    # Recherche des hyperparamètres
    # --------------------------------------------------------

    dim = trial.suggest_categorical(
        "fusion_dim", [128, 256, 384]
    )

    valid_heads = [h for h in [2, 4, 8] if dim % h == 0]

    heads = trial.suggest_categorical(
        "heads", valid_heads
    )

    layers = trial.suggest_int(
        "layers", 1, 3
    )

    dropout = trial.suggest_float(
        "dropout", 0.05, 0.30
    )

    modality_dropout = trial.suggest_float(
        "modality_dropout", 0.05, 0.25
    )

    lambda_aux = trial.suggest_float(
        "lambda_aux", 0.10, 0.50
    )

    lr = trial.suggest_float(
        "learning_rate", 1e-5, 5e-4, log=True
    )

    weight_decay = trial.suggest_float(
        "weight_decay", 1e-5, 1e-2, log=True
    )

    # --------------------------------------------------------
    # Injection dans la configuration réelle du modèle
    # --------------------------------------------------------

    model_cfg["fusion"]["dim"] = dim
    model_cfg["fusion"]["heads"] = heads
    model_cfg["fusion"]["layers"] = layers
    model_cfg["fusion"]["dropout"] = dropout

    model_cfg["modality_dropout"] = modality_dropout
    model_cfg["lambda_aux"] = lambda_aux

    train_cfg["lr"] = lr
    train_cfg["weight_decay"] = weight_decay
    train_cfg["epochs"] = EPOCHS_PER_TRIAL

    # Permet d'identifier l'essai dans les paramètres MLflow.
    train_cfg["optuna_trial"] = trial.number

    # --------------------------------------------------------
    # Dossiers indépendants pour chaque essai
    # --------------------------------------------------------

    trial_dir = CHECKPOINT_DIR / f"trial_{trial.number:03d}"

    trial_dir.mkdir(parents=True, exist_ok=True)

    # Configuration MLflow dédiée à la Tâche 5.
    exp_cfg = copy.deepcopy(params_cfg["experiment"])
    exp_cfg["name"] = "task5-optuna"

    # --------------------------------------------------------
    # Lancement de l'entraînement existant
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print(f"OPTUNA - ESSAI {trial.number + 1}/{N_TRIALS}")
    print("=" * 65)

    print(f"Dimension : {dim}")
    print(f"Têtes : {heads}")
    print(f"Couches : {layers}")
    print(f"Dropout : {dropout:.4f}")
    print(f"Modality dropout : {modality_dropout:.4f}")
    print(f"Lambda auxiliaire : {lambda_aux:.4f}")
    print(f"Learning rate : {lr:.7f}")
    print(f"Weight decay : {weight_decay:.7f}")

    result = train_one(
        variant=VARIANT,
        seed=SEED,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        features_dir=ROOT / model_cfg["data"]["features_dir"],
        out_dir=trial_dir,
        reports_dir=LOG_DIR,
        exp_cfg=exp_cfg,
        epochs=EPOCHS_PER_TRIAL,
        limit=None,
        tracking=True,
        device=DEVICE,
        log=print,
        save_log=True,
    )

    score = float(result["best_val_auroc"])

    checkpoint = (
        trial_dir / f"{VARIANT}_seed{SEED}.pt"
    )

    trial.set_user_attr(
        "best_epoch", int(result["best_epoch"])
    )

    trial.set_user_attr(
        "epochs_run", int(result["epochs_run"])
    )

    trial.set_user_attr(
        "checkpoint", str(checkpoint)
    )

    print(
        f"\nAUROC validation essai {trial.number} : "
        f"{score:.5f}"
    )

    return score


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    print("\n===== TÂCHE 5B : OPTIMISATION OPTUNA =====")
    print(f"Nombre de nouveaux essais : {N_TRIALS}")
    print(f"Époques maximum par essai : {EPOCHS_PER_TRIAL}")
    print(f"Modèle : {VARIANT}")
    print(f"Device : {DEVICE}")

    study = optuna.create_study(
        study_name="task5_fusion_retenue",
        storage=f"sqlite:///{STUDY_DB.as_posix()}",
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )

    study.optimize(
        objective,
        n_trials=N_TRIALS,
        show_progress_bar=True,
    )

    # --------------------------------------------------------
    # Résultats
    # --------------------------------------------------------

    print("\n===== RÉSULTATS OPTUNA =====")

    print(f"Nombre total d'essais : {len(study.trials)}")

    print(
        f"Meilleur AUROC validation : "
        f"{study.best_value:.5f}"
    )

    print("\nMeilleurs hyperparamètres :")

    for name, value in study.best_params.items():
        print(f"  {name} : {value}")

    best_result = {
        "study_name": study.study_name,
        "best_trial": study.best_trial.number,
        "best_val_auroc": study.best_value,
        "best_params": study.best_params,
        "best_epoch": study.best_trial.user_attrs.get(
            "best_epoch"
        ),
        "checkpoint": study.best_trial.user_attrs.get(
            "checkpoint"
        ),
    }

    (OUTPUT_DIR / "optuna_results.json").write_text(
        json.dumps(
            best_result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Exporter uniquement les surcharges optimisées.
    best_config = {
        "variant": VARIANT,
        "seed": SEED,
        "best_val_auroc": study.best_value,
        "fusion": {
            "dim": study.best_params["fusion_dim"],
            "heads": study.best_params["heads"],
            "layers": study.best_params["layers"],
            "dropout": study.best_params["dropout"],
        },
        "modality_dropout": study.best_params[
            "modality_dropout"
        ],
        "lambda_aux": study.best_params["lambda_aux"],
        "train": {
            "lr": study.best_params["learning_rate"],
            "weight_decay": study.best_params["weight_decay"],
        },
    }

    (OUTPUT_DIR / "best_optuna_config.yaml").write_text(
        yaml.safe_dump(
            best_config,
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # Exporter les résultats de tous les essais.
    study.trials_dataframe().to_csv(
        OUTPUT_DIR / "optuna_trials.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nFichiers générés :")
    print(f"- {OUTPUT_DIR / 'optuna_results.json'}")
    print(f"- {OUTPUT_DIR / 'best_optuna_config.yaml'}")
    print(f"- {OUTPUT_DIR / 'optuna_trials.csv'}")
    print(f"- {CHECKPOINT_DIR}")
    print(f"- {LOG_DIR}")

    print("\n===== OPTIMISATION TERMINÉE =====")


if __name__ == "__main__":
    main()
