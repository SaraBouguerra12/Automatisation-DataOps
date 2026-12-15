# MODEL CARD — Modèle de modération multimodale

**Projet :** Modération de contenu sur les réseaux sociaux  
**Tâche :** Task 5 — Évaluation finale et documentation  
**Architecture retenue :** `fusion_retenue`  
**Checkpoint de référence :** `models/fusion_retenue_seed2.pt`  
**Version expérimentale :** décembre 2026  
**Environnement :** PyTorch — CPU  

---

## 1. Présentation du modèle

Ce modèle a pour objectif de détecter automatiquement les contenus haineux dans des publications multimodales associant une image et un texte.

Il utilise deux modalités :
- une représentation visuelle extraite de l'image ;
- une représentation textuelle extraite du texte associé.

Les représentations sont fusionnées afin de produire un score de probabilité de la classe haineuse.

Le modèle est destiné à assister un système de modération. Il ne doit pas être considéré comme un système autonome capable de prendre toutes les décisions de modération.

## 2. Architecture

### Encodeurs

- Modèle pré-entraîné : `openai/clip-vit-base-patch32`.
- Encodeur image gelé.
- Encodeur texte gelé.
- Représentations CLIP pré-calculées et stockées dans le cache de caractéristiques.
- Dimension des tokens image : 768.
- Dimension des tokens texte : 512.
- Longueur maximale du texte : 77 tokens.
- Représentation visuelle : 50 tokens, comprenant le token CLS et 49 patches.

Les encodeurs CLIP restent gelés pendant l'entraînement. Les projections et les couches de fusion sont entraînées.

### Fusion multimodale

- Projection vers une dimension commune : 256.
- Fusion par cross-attention bidirectionnelle.
- Nombre de têtes d'attention : 4.
- Nombre de couches : 2.
- Dropout : 0,10.
- Modality dropout : 0,15.
- Perte auxiliaire unimodale : lambda = 0,30.
- Fusion finale par une porte GMU (Gated Multimodal Unit).

La porte GMU apprend à combiner les représentations visuelles et textuelles.

### Entraînement

- Optimiseur et paramètres d'entraînement définis dans la configuration du projet.
- Learning rate initial : 0,0003.
- Weight decay : 0,01.
- Batch size : 32.
- Maximum : 15 époques.
- Early stopping : patience de 5 époques sur l'AUROC de validation.
- Trois graines expérimentales : 1, 2 et 3.
- Exécution sur CPU.

## 3. Données

Le manifeste du projet contient les sources suivantes :

| Source | Nombre d'exemples dans le manifeste |
|---|---:|
| Hateful Memes | 10 000 |
| Sentiment140 | 98 394 |
| Total | 108 394 |

Les sources ont des caractéristiques différentes :
- Hateful Memes fournit des exemples multimodaux associant image et texte.
- Sentiment140 fournit des données textuelles de sentiment.

Les données sont soumises à un prétraitement, à des contrôles qualité et à une séparation train/validation/test.

Le découpage utilise `group_id` afin de limiter les fuites entre groupes d'exemples apparentés.

**Précision :** les nombres ci-dessus décrivent le manifeste global, et non le nombre exact d'exemples utilisés dans chaque split ou chaque modalité pendant l'entraînement.

## 4. Performances

### Évaluation sur le jeu de test

L'évaluation de Task 5 porte sur 900 exemples, répartis comme suit :
- Non-hate : 570.
- Hate : 330.

Les résultats ci-dessous sont les moyennes et écarts-types observés sur trois graines.

| Métrique | Moyenne | Écart-type |
|---|---:|---:|
| Accuracy | 0,6807 | 0,0036 |
| Precision | 0,5438 | 0,0020 |
| Recall | 0,8020 | 0,0315 |
| F1-score | 0,6480 | 0,0115 |
| AUROC | 0,7736 | 0,0176 |
| Average Precision | 0,6748 | 0,0376 |
| Brier score | 0,2141 | 0,0089 |

### Checkpoint de référence

Le checkpoint `fusion_retenue_seed2.pt` présente les meilleurs résultats individuels parmi les trois graines :

| Métrique | Résultat |
|---|---:|
| Accuracy | 0,6822 |
| Precision | 0,5438 |
| Recall | 0,8273 |
| F1-score | 0,6563 |
| AUROC | 0,7912 |
| Average Precision | 0,6967 |
| Brier score | 0,2044 |

Le seuil de décision retenu pour cette seed est **0,295**, sélectionné sur le jeu de validation par optimisation du F1-score.

Ce seuil est spécifique à cette expérience et à ce checkpoint. Il ne doit pas être considéré comme un seuil universel.

### Incertitude

Des intervalles de confiance bootstrap à 95 % ont été calculés avec 1 000 réplications pour les métriques par seed.

Pour la seed 2 :
- AUROC : [0,7615 ; 0,8211].
- Average Precision : [0,6457 ; 0,7440].
- F1-score : [0,6192 ; 0,6920].

L'incertitude liée aux exemples du test est distincte de la variabilité entre graines d'entraînement.

## 5. Calibration

Les scores de probabilité ne doivent pas être interprétés comme des probabilités parfaitement calibrées.

Résultats moyens sur les trois graines :
- Brier score : 0,2141 ± 0,0089.
- Expected Calibration Error (ECE) : 0,1569 ± 0,0138.

Ces résultats indiquent une calibration perfectible.

Une étape de calibration complémentaire sur un jeu de validation indépendant est recommandée avant toute utilisation opérationnelle nécessitant une interprétation probabiliste.

## 6. Études d'ablation

Les ablations ont été réalisées sur trois graines et évaluées avec l'AUROC de validation.

| Configuration | AUROC moyen | Écart-type |
|---|---:|---:|
| Baseline | 0,8021 | 0,0034 |
| Sans cross-attention (concaténation) | 0,7742 | 0,0007 |
| Sans modality dropout | 0,8062 | 0,0033 |
| Sans perte auxiliaire | 0,8037 | 0,0024 |

La substitution de la cross-attention par une concaténation entraîne une baisse de 0,0279 de l'AUROC moyen de validation.

Le retrait du modality dropout et de la perte auxiliaire entraîne de faibles variations positives dans cette expérience.

Ces différences ne démontrent pas une significativité statistique. Elles sont limitées au protocole et aux graines testés.

## 7. Robustesse

Les tests de robustesse ont été réalisés sur les représentations CLIP mises en cache, sans réentraînement.

### Bruit gaussien

Le modèle conserve un AUROC proche du scénario propre pour les perturbations testées jusqu'à 20 %.

### Masquage de tokens

Les performances diminuent progressivement avec le masquage.

- Masquage de 50 % des patches image : baisse d'AUROC de 0,0121.
- Masquage de 50 % des tokens texte : baisse d'AUROC de 0,0154.

### Modalité absente

| Scénario | AUROC | Baisse par rapport au scénario propre |
|---|---:|---:|
| Scénario propre | 0,7736 | 0 |
| Image absente | 0,7366 | 0,0371 |
| Texte absent | 0,6444 | 0,1293 |

Le modèle est davantage affecté par l'absence du texte que par l'absence de l'image dans ces expériences.

Cette observation concerne le modèle, les données et les perturbations testées. Elle ne constitue pas une conclusion universelle sur l'importance du texte dans tous les systèmes multimodaux.

## 8. Optimisation des hyperparamètres

Une étude préliminaire Optuna a été réalisée avec deux essais.

Meilleure configuration explorée :
- Dimension de fusion : 128.
- Têtes : 8.
- Couches : 2.
- Dropout : environ 0,123.
- Modality dropout : environ 0,172.
- Lambda auxiliaire : environ 0,156.
- Learning rate : environ 3,14 × 10⁻⁵.
- Weight decay : environ 0,000126.
- AUROC de validation : 0,7397.

Le nombre de deux essais est insuffisant pour considérer la recherche comme exhaustive.

Cette configuration n'a pas remplacé le checkpoint de référence. Le modèle `fusion_retenue_seed2.pt` reste le candidat sélectionné sur la base de l'évaluation comparative réalisée.

## 9. Explicabilité

Une analyse locale d'ablation a été effectuée sur l'exemple `hm_01236`.

Résultats :
- Label réel : non-hate (0).
- Probabilité prédite : 0,7982.
- Seuil de décision : 0,295.
- Résultat : faux positif.

L'analyse textuelle mesure la variation du score lorsque chaque token est masqué.

L'analyse visuelle mesure la variation du score lorsque chacun des 49 patches est masqué.

Les livrables sont :
- `text_token_importance.csv`
- `image_patch_importance.csv`
- `image_patch_heatmap.png`
- `image_patch_overlay.png`

Ces méthodes fournissent des explications locales par perturbation. Elles ne démontrent pas une relation causale et ne constituent pas des cartes d'attention directement extraites du modèle.

## 10. Limites et risques

### Faux positifs et faux négatifs

La précision moyenne de la classe haineuse est de 0,5438. Le modèle génère donc encore de nombreux faux positifs.

Le rappel moyen est de 0,8020, mais des contenus haineux restent manqués.

Une décision automatique pourrait entraîner :
- la suppression injustifiée de contenus légitimes ;
- le maintien de contenus haineux non détectés ;
- une expérience utilisateur inéquitable ;
- des erreurs liées au contexte culturel, linguistique ou visuel.

### Limites des données

Les données d'entraînement et de test ne couvrent pas nécessairement toutes les langues, cultures, formes de haine et situations rencontrées sur les réseaux sociaux.

La présence de Sentiment140 ne garantit pas une couverture suffisante des phénomènes de haine dans les contenus multimodaux.

### Limites techniques

- Les encodeurs CLIP sont gelés.
- Les caractéristiques sont pré-calculées.
- Les tests de robustesse portent sur ces caractéristiques, pas sur toutes les perturbations possibles des images et textes originaux.
- L'analyse XAI détaillée présentée ici concerne un seul exemple.
- L'étude Optuna est limitée à deux essais.
- Les résultats sont obtenus sur CPU dans un environnement expérimental.

## 11. Utilisation prévue

Le modèle est destiné à :
- assister les équipes de modération ;
- attribuer un score de risque à un contenu multimodal ;
- prioriser les contenus nécessitant une vérification humaine ;
- servir de base expérimentale à de futurs systèmes de modération.

Le modèle ne doit pas être utilisé seul pour :
- bannir définitivement un utilisateur ;
- supprimer automatiquement des contenus sans mécanisme de recours ;
- prendre des décisions juridiques ou disciplinaires ;
- établir une intention haineuse sans analyse contextuelle.

## 12. Recommandations de déploiement

Avant une utilisation réelle :

1. Effectuer une validation externe sur des données récentes et représentatives.
2. Étudier les performances par langue, catégorie de contenu et groupe concerné, lorsque les données le permettent.
3. Définir le seuil selon le coût respectif des faux positifs et faux négatifs.
4. Recalibrer les probabilités sur des données de validation indépendantes.
5. Mettre en place une vérification humaine pour les décisions sensibles.
6. Conserver des mécanismes de contestation et de correction.
7. Surveiller la dérive des données et des performances.
8. Réévaluer régulièrement le modèle.

## 13. Sélection finale

L'architecture `fusion_retenue` est sélectionnée comme modèle de référence de la Task 5.

Le checkpoint `fusion_retenue_seed2.pt` est retenu comme candidat principal, car il présente le meilleur AUROC et le meilleur F1 parmi les trois graines évaluées.

Cette sélection est expérimentale. Elle ne signifie pas que le modèle est prêt pour une modération autonome en production.

Les autres checkpoints, les résultats d'ablation, les essais Optuna et les artefacts d'évaluation sont conservés pour assurer la traçabilité et la reproductibilité.

---

**Statut :** modèle expérimental documenté — validation externe et supervision humaine nécessaires.
