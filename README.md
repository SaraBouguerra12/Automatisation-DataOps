# Modération de contenu multimodale (image + texte) — Pipeline DataOps

Pipeline reproductible de collecte et de préparation des données (Hateful Memes, Sentiment140, Reddit optionnel).

## Installation
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows ; Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

## Récupérer les données (DVC)
Les données ne sont pas dans Git : elles sont versionnées avec DVC (remote `storage`).
1. Cloner le dépôt et installer les dépendances.
2. Indiquer le dossier de stockage (propre à chaque machine, non versionné) :
   `dvc remote modify --local storage url CHEMIN_DU_DOSSIER_PARTAGE`
3. Récupérer les données : `dvc pull`
4. Vérifier : `dvc status` doit répondre « Data and pipelines are up to date ».

## Exécuter le pipeline
```bash
dvc repro      # pipeline réel (la première fois : token Kaggle requis)
make sample    # démo complète sur données synthétiques, sans Kaggle
make test      # tests unitaires, bout en bout et échec contrôlé du contrôle qualité
```
Token Kaggle (Settings → API → Generate New Token) : `$env:KAGGLE_API_TOKEN="..."` sous Windows, `export KAGGLE_API_TOKEN=...` sous Linux/macOS.

## Configuration
Tous les chemins et seuils sont dans `configs/params.yaml`. Les variables `DATA_BASE` et `REPORTS_DIR` permettent de rediriger les sorties.

## Étapes du pipeline (dvc.yaml)
`ingest_*` → `preprocess` → `align` → `split` → `build_manifest` → `quality_gate` → `report`.
Le `quality_gate` termine avec le code 1 si un contrôle critique échoue : le pipeline s'arrête.

## Partie B : module de fusion (prototype)
```bash
pip install -r requirements-fusion.txt
pytest -q tests/test_fusion.py
python -m src.fusion.demo_forward    # passe avant sur un batch réel (télécharge CLIP, environ 600 Mo)
```
Fiche de données : `docs/DATA_CARD.md`. Suivi d'expériences : MLflow (`src/fusion/tracking.py`).
## Tâche : entraînement et suivi d'expériences

```bash
pip install -r requirements-fusion.txt
dvc pull                                # données et cache de représentations
dvc repro                               # entraîne les 4 modèles (3 graines) puis évalue
python -m src.train --variant fusion_retenue --seed 1 --epochs 2    # entraînement d'un seul modèle
python -m src.evaluate                  # tableau comparatif sur le test
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db        # interface MLflow : http://127.0.0.1:5000
pytest -q                               # tests du modèle, de l'entraînement et du suivi
```
Résultats : `reports/results_table.md`, `reports/metrics.json`. Configuration : `configs/params.yaml` (section `train`) et `configs/model.yaml`. Rapport : `docs/Rapport_Tache4.pdf`.
