# 🛡️ Modération de contenu multimodale (Image + Texte)
### Pipeline DataOps · Deep Learning · MLOps · Moderation Studio

<p align="center">
  <strong>Une plateforme intelligente de détection et de modération des contenus potentiellement haineux sur les réseaux sociaux.</strong>
</p>

<p align="center">
  <img src="moderation-studio/src/assets/hero.png" alt="Moderation Studio" width="700">
</p>

---

## 📌 Présentation du projet

Ce projet consiste à concevoir et développer une solution complète de **modération multimodale** capable d'analyser conjointement une image et le texte qui l'accompagne afin d'identifier les contenus potentiellement haineux ou inappropriés.

Contrairement à une approche reposant uniquement sur le texte ou l'image, notre solution exploite les deux modalités pour mieux comprendre le contexte d'une publication.

Le projet couvre l'ensemble du cycle de vie d'une solution de Machine Learning :

- Collecte et préparation des données.
- Gestion et versionnement des données avec DVC.
- Contrôle automatisé de la qualité des données.
- Entraînement et évaluation de modèles de Deep Learning.
- Fusion multimodale image–texte.
- Suivi des expériences avec MLflow.
- Déploiement d'une API d'inférence avec FastAPI.
- Développement d'une interface web de modération avec React.
- Gestion des décisions et révisions humaines.

## 🎯 Objectifs

1. Développer un pipeline de données reproductible et automatisé.
2. Exploiter les informations visuelles et textuelles d'une publication.
3. Étudier et comparer différentes architectures de fusion multimodale.
4. Identifier les contenus nécessitant une modération.
5. Mettre à disposition une interface professionnelle pour les modérateurs.
6. Assurer la traçabilité des prédictions et des décisions humaines.
7. Suivre les performances des modèles et la qualité des données.

---

## 🏗️ Architecture globale

La solution est organisée en quatre grandes couches :

| Couche | Responsabilité | Technologies |
|---|---|---|
| Data Engineering | Collecte, préparation, alignement et contrôle qualité | Python, DVC |
| Deep Learning | Encodage image/texte, fusion et classification | PyTorch, CLIP |
| Backend | API, inférence, historique et révision | FastAPI, SQLite |
| Frontend | Interface de modération et visualisation | React, TypeScript, TanStack Router |

### Architecture fonctionnelle

```mermaid
flowchart TD
    A["Sources de données"] --> B["Pipeline DataOps"]
    B --> C["Prétraitement et alignement"]
    C --> D["Contrôle qualité"]
    D --> E["Dataset multimodal"]
    E --> F["Entraînement Deep Learning"]
    F --> G["Modèle multimodal retenu"]
    G --> H["API FastAPI"]
    H --> I["Interface Moderation Studio"]
    I --> J["Analyse et prédiction"]
    J --> K["Révision humaine"]
    H --> L["Historique et stockage"]
    F --> M["MLflow"]
    H --> N["Suivi de la qualité des données"]
```

---

## 🧰 Technologies utilisées

### Data Engineering & DataOps

- Python
- Pandas
- NumPy
- DVC
- PyYAML
- Make
- Pytest

### Deep Learning & IA

- PyTorch
- Hugging Face Transformers
- OpenAI CLIP
- Vision Transformer (ViT)
- NLP
- Fusion multimodale
- Cross-Attention
- Gated Multimodal Unit (GMU)

### MLOps

- MLflow
- DVC
- Suivi des expériences
- Versionnement des données et des configurations
- Tests automatisés

### Backend

- Python
- FastAPI
- Uvicorn
- SQLite
- Pydantic

### Frontend

- React
- TypeScript
- Vite
- TanStack Router
- TanStack Query
- Tailwind CSS
- shadcn/ui
- Lucide Icons

### Outils

- Git / GitHub
- Visual Studio Code
- PowerShell
- Docker (environnement du projet)

---

## 📂 Structure du dépôt

```text
Automatisation-DataOps/
│
├── .github/
│   └── workflows/
│
├── backend_api/
│   ├── main.py
│   ├── storage.py
│   ├── review_routes.py
│   ├── mlflow_routes.py
│   ├── data_routes.py
│   ├── drift.py                  # Task 6 : détection du drift
│   ├── performance.py            # Task 6 : évaluation des performances
│   └── monitoring.py             # Task 6 : métriques Prometheus
│
├── moderation-studio/
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   │   ├── app/
│   │   │   └── ui/
│   │   ├── hooks/
│   │   ├── lib/
│   │   ├── routes/
│   │   │   └── revision.tsx      # Task 6 : annotation de la classe réelle
│   │   ├── services/
│   │   │   └── reviewService.ts  # Task 6 : gestion du ground_truth
│   │   └── test/
│   ├── package.json
│   └── vite.config.ts
│
├── configs/
│   ├── params.yaml
│   └── model.yaml
│
├── data/
│
├── docs/
│   ├── DATA_CARD.md
│   └── Rapport_Tache4.pdf
│
├── models/
│
├── reports/
│   ├── results_table.md
│   ├── metrics.json
│   ├── validation_fusion_retenue_seed2.json
│   └── monitoring/
│       └── dev_balanced_sample.json
│
├── scripts/
│   ├── evaluate_validation.py
│   ├── test_inference.py
│   └── test_live_encoding.py
│
├── src/
│   ├── fusion/
│   ├── train.py
│   └── evaluate.py
│
├── tests/
│
├── Dockerfile                    # Task 6 : image Docker de l'API
├── .dockerignore                 # Task 6 : fichiers exclus du build
├── docker-compose.yml            # Task 6 : orchestration du conteneur
├── dvc.yaml
├── requirements.txt
├── requirements-api.txt          # Dépendances de l'API
├── requirements-fusion.txt
├── Makefile
├── pytest.ini
├── .gitignore
├── .dvcignore
└── README.md
```

*Remarque : les dossiers `data/` et `models/` peuvent contenir des ressources locales ou versionnées séparément avec DVC. Leur contenu n'est pas nécessairement présent dans Git.*

---

# 1. 📊 Pipeline DataOps

## Sources de données

Le pipeline prend en charge plusieurs sources destinées à l'étude de la modération multimodale :

- **Hateful Memes** : données multimodales associant images et textes, utilisées pour la détection de contenus haineux.
- **Sentiment140** : données textuelles permettant des expérimentations complémentaires en NLP.
- **Reddit** : source optionnelle pour des expérimentations complémentaires.

La fiche descriptive des données est disponible dans `docs/DATA_CARD.md`.

## Gestion des données avec DVC

Les données volumineuses ne sont pas stockées directement dans Git. Elles sont versionnées avec DVC et associées à un remote nommé `storage`.

Configuration locale du stockage :

```powershell
dvc remote modify --local storage url CHEMIN_DU_DOSSIER_PARTAGE
```

Récupération des données :

```powershell
dvc pull
```

Vérification :

```powershell
dvc status
```

Le résultat attendu lorsque les données et pipelines sont synchronisés est :

```text
Data and pipelines are up to date.
```

## Étapes du pipeline

Le pipeline défini dans `dvc.yaml` comprend les étapes suivantes :

| Étape | Description |
|---|---|
| `ingest_*` | Collecte et ingestion des différentes sources |
| `preprocess` | Nettoyage et préparation des données |
| `align` | Alignement des informations image et texte |
| `split` | Création des ensembles d'entraînement, validation et test |
| `build_manifest` | Construction du manifeste des données |
| `quality_gate` | Vérification des critères de qualité |
| `report` | Génération des rapports |

Le `quality_gate` constitue une étape bloquante : lorsqu'un contrôle critique échoue, le pipeline retourne un code d'erreur et interrompt l'exécution.

## Exécution du pipeline

```powershell
# Exécution du pipeline complet
dvc repro

# Démonstration sur données synthétiques
make sample

# Tests automatisés
make test
```

### Configuration

Les paramètres du pipeline sont centralisés dans :

- `configs/params.yaml`
- `configs/model.yaml`

Les variables `DATA_BASE` et `REPORTS_DIR` permettent notamment de rediriger les répertoires de données et de rapports.

---

# 2. 🧠 Deep Learning : classification multimodale

## Principe

Le modèle exploite deux modalités :

- **Image** : représentation visuelle de la publication.
- **Texte** : contenu textuel associé à l'image.

Chaque modalité est encodée séparément avant d'être combinée par une architecture de fusion multimodale.

## Encodage avec CLIP

Le projet utilise :

`openai/clip-vit-base-patch32`

CLIP permet d'obtenir des représentations compatibles entre les informations visuelles et textuelles.

Les représentations sont ensuite exploitées par les différentes architectures de fusion.

## Architectures étudiées

Plusieurs stratégies de fusion ont été étudiées :

| Architecture | Principe |
|---|---|
| Single modality | Classification à partir d'une seule modalité |
| Concatenation | Concaténation des représentations image et texte |
| Late Fusion | Combinaison des prédictions des modalités |
| Cross-Attention | Interaction entre les représentations visuelles et textuelles |

### Architecture retenue

L'architecture sélectionnée repose sur une **fusion Cross-Attention bidirectionnelle avec GMU**.

Ses principales caractéristiques :

- Cross-Attention bidirectionnelle.
- Deux couches d'attention.
- Quatre têtes d'attention.
- GMU (Gated Multimodal Unit) pour le mécanisme de fusion.
- Encoders CLIP gelés pendant l'utilisation des représentations mises en cache.

La GMU permet de contrôler la contribution des modalités dans la représentation multimodale finale.

## Entraînement et évaluation

Installation des dépendances :

```powershell
pip install -r requirements-fusion.txt
```

Exécution des tests spécifiques à la fusion :

```powershell
pytest -q tests/test_fusion.py
```

Démonstration du forward pass :

```powershell
python -m src.fusion.demo_forward
```

Cette démonstration peut nécessiter le téléchargement du modèle CLIP, d'environ 600 Mo.

### Entraînement

Récupération des données et représentations :

```powershell
dvc pull
```

Exécution du pipeline d'entraînement :

```powershell
dvc repro
```

Entraînement individuel :

```powershell
python -m src.train --variant fusion_retenue --seed 1 --epochs 2
```

Évaluation :

```powershell
python -m src.evaluate
```

Les expériences sont réalisées avec plusieurs graines aléatoires afin d'étudier la stabilité des résultats.

### Suivi avec MLflow

Lancement de l'interface MLflow :

```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Interface :

[http://127.0.0.1:5000](http://127.0.0.1:5000)

Les résultats sont également disponibles dans :

- `reports/results_table.md`
- `reports/metrics.json`
- `reports/validation_fusion_retenue_seed2.json`

Le rapport de la tâche d'entraînement est disponible dans `docs/Rapport_Tache4.pdf`.

Tests :

```powershell
pytest -q
```

---

# 3. ⚙️ Backend : API FastAPI

Le backend expose le modèle multimodal sous forme d'une API REST.

Il assure :

- Le chargement du modèle entraîné.
- La réception des images et du texte.
- Le prétraitement des entrées.
- L'exécution de l'inférence.
- Le retour des résultats de classification.
- La persistance des analyses.
- La gestion des demandes de révision humaine.
- L'accès aux informations MLflow.
- L'accès aux indicateurs de qualité des données.

## Endpoints principaux

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | État de l'API et du modèle |
| GET | `/model-info` | Informations sur le modèle chargé |
| POST | `/predict` | Analyse multimodale d'une publication |
| GET | `/dashboard/stats` | Statistiques du tableau de bord |
| GET | `/reviews` | Liste des éléments à réviser |
| GET | `/reviews/{analysis_id}` | Détail d'une analyse |
| PATCH | `/reviews/{analysis_id}` | Mise à jour d'une décision humaine |
| PUT | `/reviews/{analysis_id}/ground-truth` | Enregistrement de la classe réelle annotée |
| GET | `/history` | Historique des analyses |
| GET | `/uploads/{filename}` | Accès aux images stockées |
| GET | `/mlflow/experiments` | Informations sur les expériences MLflow |
| GET | `/data/quality` | Indicateurs de qualité des données |
| GET | `/monitoring/drift` | Surveillance des changements de distribution |
| GET | `/monitoring/performance` | Évaluation sur les analyses annotées |
| GET | `/metrics` | Métriques techniques au format Prometheus |

**Remarque :** `/metrics` est accessible via l'API, mais n'apparaît pas dans la documentation OpenAPI.

## Vérification de l'API

Une fois le backend démarré :

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/health"
```

La réponse expose notamment :

- `status`
- `model_loaded`
- `model_name`
- `model_version`
- `threshold`
- `device`

Documentation interactive :

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Configuration du modèle utilisé par l'API

Le modèle configuré pour l'inférence est :

- Architecture : `fusion_retenue`
- Version : `fusion_retenue_seed2`
- Seuil de décision : `0.28`
- Périphérique utilisé dans la configuration validée : CPU

Le seuil de décision est un paramètre configurable du backend.

---

# 4. 🖥️ Frontend : Moderation Studio

**Moderation Studio** est l'interface web destinée aux modérateurs.

Elle permet d'interagir avec le modèle, de consulter les analyses, de suivre les performances et de gérer les décisions humaines.

## Fonctionnalités

### 1. Tableau de bord

- État de connexion au backend.
- État de chargement du modèle.
- Statistiques des analyses.
- Nombre de contenus signalés.
- Nombre de contenus non signalés.
- Nombre de contenus en attente de révision.
- Dernières analyses enregistrées.

### 2. Modération

- Importation d'une image.
- Saisie du texte associé.
- Validation des entrées.
- Envoi des données à l'API.
- Affichage de la prédiction du modèle.
- Analyse du contenu multimodal.

### 3. Révision humaine

- Consultation des analyses à examiner.
- Accès aux détails d'une publication.
- Validation ou rejet d'une décision.
- Demande de vérification complémentaire.
- Conservation de l'historique des décisions.
- Annotation indépendante de la classe réelle :
  - `0` : non haineux.
  - `1` : haineux.
- Enregistrement et consultation de la classe réelle annotée.
- Utilisation des annotations pour évaluer les performances du modèle.

**Important :** la classe réelle (`ground_truth`) est indépendante de la décision de modération. Elle permet de comparer les prédictions du modèle aux annotations humaines sans modifier le statut de révision de l'analyse.

### 4. Expériences ML

- Consultation des expériences MLflow.
- Affichage des variantes de modèles disponibles.
- Consultation des métriques enregistrées.
- Suivi des expériences d'entraînement.

Les informations affichées proviennent du backend et de MLflow ; aucune métrique n'est inventée lorsque les données correspondantes ne sont pas disponibles.

### 5. Données et qualité

- Consultation des informations de qualité.
- Accès aux indicateurs disponibles.
- Visualisation des résultats des contrôles de données.
- Consultation des rapports associés.

### 6. Paramètres

- État de connexion à l'API.
- Informations sur le modèle actif.
- Version du modèle.
- Seuil de décision.
- Périphérique d'exécution.
- État opérationnel du modèle.

## Aperçu de l'interface

Les six espaces fonctionnels sont accessibles depuis la navigation principale :

| Page | Route |
|---|---|
| Tableau de bord | `/` |
| Modération | `/moderation` |
| Révision humaine | `/revision` |
| Expériences ML | `/experiences` |
| Données et qualité | `/donnees` |
| Paramètres | `/parametres` |

---

# 5. 🚀 Installation et lancement

## Prérequis

- Python 3.11 recommandé pour l'environnement utilisé dans le projet.
- Node.js et npm.
- Git.
- DVC.
- Accès au stockage des données versionnées.
- Les checkpoints du modèle nécessaires à l'inférence.

## Cloner le dépôt

```powershell
git clone https://github.com/SaraBouguerra12/Automatisation-DataOps.git

cd Automatisation-DataOps
```

## Créer l'environnement Python

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

Installation des dépendances :

```powershell
pip install -r requirements.txt

pip install -r requirements-fusion.txt
```

Récupérer les ressources nécessaires avec DVC :

```powershell
dvc pull
```

Vérifier la disponibilité des fichiers du modèle avant de lancer l'API.

## Lancer le backend

Depuis la racine du projet, avec l'environnement Python activé :

```powershell
python -m uvicorn backend_api.main:app --reload --host 127.0.0.1 --port 8000
```

Le backend sera disponible à :

[http://127.0.0.1:8000](http://127.0.0.1:8000)

## Lancer le frontend

Ouvrir un deuxième terminal PowerShell :

```powershell
cd moderation-studio

npm ci
```
### Déploiement avec Docker Compose

Le backend peut également être exécuté dans un conteneur Docker à l'aide de Docker Compose.

**Prérequis :**
- Docker Desktop installé et démarré.
- Docker Compose disponible.
- Ressources du modèle et cache Hugging Face disponibles.

**Construire et démarrer le conteneur :**

```powershell
docker compose up --build -d
```

**Vérifier l'état du conteneur :**

```powershell
docker compose ps
```

**Consulter les logs :**

```powershell
docker compose logs -f moderation-api
```

L'API est accessible sur :

`http://127.0.0.1:8004`

Documentation interactive :

`http://127.0.0.1:8004/docs`

**Arrêter le service :**

```powershell
docker compose down
```

La configuration utilise le modèle enregistré dans MLflow sous le nom `moderation-fusion-retenue`, avec l'alias `champion`.

Des volumes assurent la persistance de la base SQLite, des artefacts MLflow et du cache Hugging Face.

**Note :** le chemin local du cache Hugging Face défini dans `docker-compose.yml` doit être adapté à la machine utilisée.

Configurer l'URL du backend dans la variable d'environnement `VITE_API_BASE_URL` si nécessaire.

Pour le développement local :

```powershell
$env:VITE_API_BASE_URL="http://127.0.0.1:8000"
```

Lancer le frontend :

```powershell
npm run dev -- --host 127.0.0.1 --port 8080
```

Interface :

[http://localhost:8080](http://localhost:8080)

Les deux services doivent être démarrés pour utiliser toutes les fonctionnalités connectées.

---

# 6. 🧪 Tests et validation

Le projet comprend plusieurs niveaux de validation.

### Tests du pipeline

```powershell
make test
```

### Tests du modèle

```powershell
pytest -q tests/test_fusion.py
```

### Tests Python

```powershell
pytest -q
```

### Vérification de l'API

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/health"
```

### Vérification TypeScript du frontend

Depuis `moderation-studio` :

```powershell
npx tsc --noEmit
```

### Tests frontend

```powershell
npm test
```
### Vérification du monitoring

Les endpoints de monitoring permettent de contrôler les changements de distribution et les performances calculées à partir des annotations humaines.

```powershell
# Détection du drift
Invoke-RestMethod "http://127.0.0.1:8004/monitoring/drift"

# Évaluation sur les annotations humaines
Invoke-RestMethod "http://127.0.0.1:8004/monitoring/performance"

# Métriques Prometheus
Invoke-RestMethod "http://127.0.0.1:8004/metrics"
```

Le monitoring du drift repose notamment sur :

- Le Population Stability Index (PSI) des probabilités prédites.
- Le taux d'images manquantes.
- Le taux de textes manquants.
- Le taux de prédictions de contenus haineux.

Une fenêtre d'au moins 30 observations est nécessaire pour effectuer l'analyse.

Les métriques de performance (accuracy, precision, recall et F1-score) sont calculées uniquement à partir des analyses annotées avec une classe réelle (`ground_truth`).

Leur interprétation dépend du nombre et de la représentativité des annotations disponibles.

### Vérification du déploiement Docker

```powershell
# État du service
docker compose ps

# Vérification de l'API
Invoke-RestMethod "http://127.0.0.1:8004/health"

# Informations sur le modèle
Invoke-RestMethod "http://127.0.0.1:8004/model-info"

# Consultation des logs
docker compose logs --tail 100 moderation-api
```

Ces vérifications permettent de contrôler le démarrage du conteneur, la disponibilité de l'API et le chargement du modèle.

Les rapports et résultats de validation sont conservés dans le répertoire `reports/`.

---

# 7. 🔐 Gestion des données et sécurité

Quelques principes importants sont appliqués :

- Les données volumineuses ne sont pas stockées directement dans Git.
- DVC est utilisé pour le versionnement des données.
- La base SQLite locale `moderation.db` n'est pas destinée à être publiée.
- Les images importées sont conservées dans un répertoire local exclu de Git.
- Les fichiers de configuration contenant des secrets ne doivent pas être versionnés.
- L'API doit être protégée et configurée correctement avant toute exposition publique.
- Les décisions du modèle constituent une aide à la modération et ne remplacent pas nécessairement une décision humaine.

---

# 8. 📈 Résultats et livrables

Les principaux livrables du projet comprennent :

| Livrable | Emplacement |
|---|---|
| Pipeline DataOps | `dvc.yaml` |
| Configuration des paramètres | `configs/params.yaml` |
| Configuration des modèles | `configs/model.yaml` |
| Fiche descriptive des données | `docs/DATA_CARD.md` |
| Rapport d'entraînement | `docs/Rapport_Tache4.pdf` |
| Résultats comparatifs | `reports/results_table.md` |
| Métriques | `reports/metrics.json` |
| Validation du modèle retenu | `reports/validation_fusion_retenue_seed2.json` |
| API de modération | `backend_api/` |
| Interface web | `moderation-studio/` |
| Détection du drift | `backend_api/drift.py` |
| Évaluation sur annotations humaines | `backend_api/storage.py`, `backend_api/performance.py` |
| Monitoring et métriques techniques | `backend_api/monitoring.py` |
| Configuration Docker | `Dockerfile`, `docker-compose.yml` |
| Rapports de monitoring | `reports/monitoring/` |

---
# 9. 📡 Monitoring, évaluation et déploiement (Task 6)

Cette étape étend la plateforme de modération avec des mécanismes de surveillance, d'évaluation humaine et de déploiement conteneurisé.

## 9.1 Surveillance du drift

Un système de détection du drift permet de surveiller les changements dans les données traitées par le modèle.

Les indicateurs suivis sont :

- Le Population Stability Index (PSI) des probabilités prédites.
- Le taux d'images manquantes.
- Le taux de textes manquants.
- Le taux de prédictions de contenus haineux.

L'analyse utilise une baseline de référence et une fenêtre récente d'observations. Les seuils permettent de signaler les situations normales, préoccupantes ou critiques.

Une fenêtre d'au moins 30 observations est nécessaire pour effectuer l'analyse.

Une alerte de drift indique un changement de distribution et ne constitue pas, à elle seule, une preuve de dégradation des performances du modèle.

## 9.2 Évaluation à partir des annotations humaines

La plateforme permet d'associer une classe réelle à chaque analyse :

- `0` : non haineux.
- `1` : haineux.

Ces annotations sont indépendantes des décisions de modération et servent à comparer les prédictions aux classes réelles.

Les indicateurs calculés sont :

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Matrice de confusion (TN, FP, FN, TP).
- Taux de couverture des annotations.

Les résultats dépendent du nombre et de la représentativité des données annotées. Une couverture faible ne permet pas de tirer des conclusions fiables sur les performances globales du modèle.

## 9.3 Déploiement avec Docker

Le backend FastAPI peut être exécuté dans un conteneur Docker construit à partir du `Dockerfile` et orchestré avec Docker Compose.

La configuration comprend :

- Une image Docker dédiée à l'API.
- Un environnement Python 3.11.
- Une API exécutée sur le port interne `8000`, exposé sur le port `8004` de l'hôte.
- Le chargement du modèle enregistré dans MLflow sous l'alias `champion`.
- La persistance de la base SQLite et des artefacts MLflow par volumes.
- Un healthcheck pour vérifier la disponibilité de l'API.
- Une exécution du service avec un utilisateur non privilégié.

## 9.4 Observabilité

L'API expose des métriques techniques au format Prometheus via `/metrics`, en complément des endpoints de monitoring du drift et des performances.

Cette architecture constitue une base pour suivre l'activité de la plateforme et faciliter son évolution vers un environnement de production.
---

# 10. 🔮 Perspectives d'amélioration

Plusieurs évolutions peuvent être envisagées :

- Déploiement sur une infrastructure cloud.
- Authentification et gestion des rôles des utilisateurs.
- Amélioration de la traçabilité des décisions de modération.
- Ajout de nouvelles sources de données.
- Évaluation de la robustesse du modèle sur des données réelles supplémentaires.
- Optimisation des performances d'inférence.
- Ajout de mécanismes d'explicabilité multimodale.
- Automatisation du déploiement et du monitoring.

---

# 11. 👩‍💻 Équipe projet

Projet réalisé dans le cadre du cycle ingénieur AI & Data Science à l'Université SESAME.

**Dépôt GitHub :**  
[ SaraBouguerra12 / Automatisation-DataOps ](https://github.com/SaraBouguerra12/Automatisation-DataOps)

---

<p align="center">
  <strong>DataOps · Deep Learning · Multimodal AI · MLOps</strong>
  <br>
  <em>From data pipelines to an intelligent moderation platform.</em>
</p>
