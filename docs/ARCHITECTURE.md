# Architecture technique — Moderation Studio

## 1. Présentation générale

Moderation Studio est une application de modération multimodale conçue pour analyser des contenus textuels et visuels, produire une prédiction de contenu haineux et faciliter la vérification humaine des résultats.

L'architecture est organisée autour de quatre composants principaux :

- **Frontend** : interface web de consultation, d'analyse et de révision.
- **Backend API** : réception des contenus, orchestration de l'inférence et gestion des analyses.
- **Couche Machine Learning** : extraction multimodale, fusion des représentations et classification.
- **Persistance et monitoring** : stockage des analyses, annotations, suivi des performances et détection de dérive.

## 2. Vue d'ensemble de l'architecture

```text
+--------------------------------------------------+
|                  FRONTEND                        |
|          React 19 / TypeScript / Vite             |
|                                                  |
|  Analyse | Historique | Révision | Dashboard     |
+-------------------------+------------------------+
                          |
                          | HTTP / API
                          v
+--------------------------------------------------+
|                  BACKEND                         |
|                 FastAPI                          |
|                                                  |
|  /predict                                        |
|  /reviews                                        |
|  /history                                        |
|  /dashboard/stats                                |
|  /monitoring/performance                         |
|  /metrics                                        |
|  /health                                         |
+-------------------------+------------------------+
                          |
             +------------+------------+
             |                         |
             v                         v
+------------------------+  +----------------------+
|  COUCHE MACHINE        |  |  PERSISTANCE         |
|  LEARNING              |  |                      |
|                        |  |  SQLite              |
|  CLIP                  |  |  Analyses            |
|  Extraction image      |  |  Décisions           |
|  Extraction texte      |  |  Révisions           |
|                        |  |  Ground truth        |
|  Fusion multimodale    |  |                      |
|  Cross-attention       |  |  Fichiers images     |
|  Classification        |  |                      |
+------------+-----------+  +----------------------+
             |
             v
+--------------------------------------------------+
|              SUIVI ET MONITORING                 |
|                                                  |
|  Détection de dérive | Performances | Prometheus |
+--------------------------------------------------+

       Déploiement : Docker / Docker Compose
       Gestion du modèle : MLflow Model Registry
3. Frontend
Le frontend se trouve dans moderation-studio/.

Technologies principales :
- React 19 ;
- TypeScript ;
- Vite ;
- TanStack Start et TanStack Router ;
- TanStack Query ;
- Tailwind CSS ;
- Radix UI ;
- Recharts.
Il fournit les interfaces nécessaires à l'utilisation de la plateforme :
- soumission d'un contenu textuel et/ou visuel ;
- consultation des résultats de prédiction ;
- consultation de l'historique ;
- révision humaine des analyses ;
- annotation de la classe réelle ;
- consultation des indicateurs et statistiques.
Le frontend communique avec le backend à travers des requêtes HTTP.
4. Backend et API
Le backend est développé avec FastAPI dans backend_api/.

Le point d'entrée principal est backend_api/main.py.

Les principaux modules sont :
ModuleResponsabilité
main.pyInitialisation de l'API et endpoint de prédiction
storage.pyPersistance SQLite et gestion des analyses
review_routes.pyHistorique, révision et annotations
data_routes.pyRoutes liées aux données
mlflow_routes.pyIntégration avec MLflow
drift.pyCalcul des indicateurs de dérive
performance.pyÉvaluation des performances
monitoring.pyExposition des métriques Prometheus
4.1 Endpoint de prédiction
L'endpoint /predict accepte :
- un texte ;
- une image ;
- ou les deux modalités.
Les entrées sont validées avant le traitement.

Les contraintes principales comprennent :
- une longueur maximale de 2 000 caractères pour le texte ;
- les formats JPEG, PNG et WEBP pour les images ;
- une taille maximale de 10 Mo pour une image.
Les images reçues sont enregistrées dans backend_api/uploads/ avec un nom généré à partir d'un UUID.

Le backend orchestre ensuite le traitement multimodal et enregistre le résultat de l'analyse.
5. Couche Machine Learning
La couche Machine Learning repose sur une architecture multimodale combinant les informations visuelles et textuelles.
5.1 Extraction des caractéristiques
Le modèle CLIP utilisé est :

openai/clip-vit-base-patch32

Il permet d'obtenir des représentations des deux modalités :
- caractéristiques visuelles ;
- caractéristiques textuelles.
Les représentations extraites sont utilisées comme entrées du modèle de fusion.
5.2 Fusion multimodale
Le projet comprend plusieurs architectures expérimentales, notamment :
- modèles unimodaux image et texte ;
- modèle de fusion simple ;
- modèle de fusion avec cross-attention.
Le modèle retenu, fusion_retenue, utilise un mécanisme de cross-attention pour exploiter les relations entre les représentations visuelles et textuelles.

La sortie du modèle permet d'obtenir une probabilité associée à la classe haineuse.
5.3 Décision
Le seuil opérationnel configuré est de 0.28.

La probabilité prédite est comparée à ce seuil pour produire une décision de classification.

Ce seuil constitue un paramètre de fonctionnement du système et ne représente pas une frontière universelle entre les contenus haineux et non haineux.
5.4 Gestion du modèle
MLflow est utilisé pour le suivi et la gestion des modèles.

Le modèle enregistré dans le Model Registry est :

moderation-fusion-retenue

L'alias de modèle utilisé pour l'inférence est :

champion

Le déploiement Docker Compose configure le chargement du modèle au format checkpoint.
6. Persistance des données
La persistance applicative repose sur SQLite.

La base principale est :

backend_api/moderation.db

La table analyses conserve notamment :
- identifiant de l'analyse ;
- date de création ;
- nom du fichier image ;
- texte soumis ;
- classe prédite ;
- probabilité ;
- seuil utilisé ;
- décision ;
- nom et version du modèle ;
- statut de révision ;
- action et commentaire de révision ;
- date de révision ;
- classe réelle (ground_truth).
La classe réelle utilise les valeurs suivantes :
ValeurSignification
0Non haineux
1Haineux
Les fichiers images sont stockés séparément de la base SQLite.
7. Révision humaine
La révision humaine permet de compléter les prédictions automatiques par une validation humaine.

Les routes de révision sont définies dans review_routes.py.

Les principales opérations disponibles comprennent :
- consultation des analyses ;
- consultation d'une analyse ;
- mise à jour de la décision de révision ;
- consultation de l'historique ;
- consultation des statistiques ;
- enregistrement de la classe réelle.
La classe réelle est enregistrée indépendamment de l'action de révision.

Cette séparation permet d'évaluer les prédictions du modèle à partir des annotations disponibles, sans confondre la décision opérationnelle du réviseur et la vérité terrain.
8. Monitoring et détection de dérive
Le monitoring est principalement implémenté dans backend_api/.
8.1 Détection de dérive
Le module drift.py suit plusieurs indicateurs :
- distribution des probabilités prédites ;
- taux d'absence des images ;
- taux d'absence des textes ;
- taux de prédictions haineuses.
La comparaison avec une distribution de référence utilise notamment le Population Stability Index (PSI).

Les seuils configurés sont :
Indicateur PSIInterprétation
Inférieur à 0.10Pas d'alerte selon le seuil configuré
À partir de 0.10Avertissement
À partir de 0.20Alerte critique
Une dérive statistique signale un changement de distribution des données. Elle ne démontre pas, à elle seule, une dégradation de la qualité du modèle.
8.2 Suivi des performances
La route /monitoring/performance permet de calculer les métriques de classification à partir des analyses annotées.

Les métriques comprennent notamment :
- accuracy ;
- précision ;
- rappel ;
- F1-score ;
- matrice de confusion.
Les résultats dépendent de la disponibilité et de la qualité des annotations.
8.3 Métriques Prometheus
Le module monitoring.py expose des métriques au format Prometheus via la route /metrics.

Cette exposition permet une intégration avec un système de collecte de métriques compatible.
9. Déploiement Docker
Le projet dispose d'un Dockerfile et d'un fichier docker-compose.yml.

Le service défini dans Docker Compose est :

moderation-api

La configuration actuelle comprend :
ParamètreConfiguration
Port hôte8004
Port conteneur8000
Nom du modèlemoderation-fusion-retenue
Alias MLflowchampion
Format d'inférencecheckpoint
Redémarrageunless-stopped
Des volumes assurent la persistance de plusieurs éléments :
- base de données MLflow ;
- artefacts MLflow ;
- base SQLite des analyses ;
- cache Hugging Face en lecture seule.
Un healthcheck interroge /health pour vérifier la disponibilité de l'API.
10. Organisation des principaux répertoires
projet/
|
+-- backend_api/
|   +-- main.py
|   +-- storage.py
|   +-- review_routes.py
|   +-- data_routes.py
|   +-- mlflow_routes.py
|   +-- drift.py
|   +-- performance.py
|   +-- monitoring.py
|   +-- uploads/
|   +-- persistent/
|
+-- moderation-studio/
|   +-- src/
|   +-- package.json
|
+-- models/
|   +-- fusion_retenue_seed1.pt
|   +-- fusion_retenue_seed2.pt
|   +-- fusion_retenue_seed2_torchscript.pt
|   +-- ...
|
+-- configs/
|   +-- model.yaml
|
+-- tests/
|   +-- test_api.py
|   +-- test_drift.py
|   +-- test_monitoring.py
|   +-- test_models.py
|   +-- ...
|
+-- docs/
|   +-- ARCHITECTURE.md
|   +-- DATA_CARD.md
|   +-- DATA_PRIVACY.md
|   +-- RESPONSIBLE_AI.md
|
+-- Dockerfile
+-- docker-compose.yml


11. Tests et qualité
Le projet contient des tests automatisés dans le répertoire tests/.

Ils couvrent notamment :
- les endpoints API ;
- les modèles ;
- la fusion multimodale ;
- les fonctionnalités de monitoring ;
- la détection de dérive ;
- les métriques ;
- le pipeline de traitement ;
- le suivi des modèles.
Le frontend dispose également de scripts de lint, de build et de test via npm.
12. Limites et évolutions possibles
L'architecture actuelle constitue une plateforme de modération expérimentale et extensible.

Plusieurs évolutions peuvent être envisagées :
- authentification et gestion des rôles ;
- sécurisation renforcée des accès aux fichiers ;
- définition d'une politique de conservation des données ;
- supervision centralisée des métriques ;
- amélioration de la traçabilité des décisions ;
- validation du modèle sur des données plus diversifiées ;
- suivi continu de la qualité des annotations humaines.
Ces évolutions doivent être distinguées des fonctionnalités déjà présentes dans l'implémentation actuelle.

