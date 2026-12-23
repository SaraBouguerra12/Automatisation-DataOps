# IA responsable et analyse des risques

**Projet :** Automatisation-DataOps  
**Document :** Responsible AI  
**Version :** 1.0  
**Périmètre :** Modération multimodale — Task 6

## 1. Présentation et objectif

Le projet Automatisation-DataOps développe une plateforme de modération multimodale destinée à analyser des publications contenant du texte, des images ou les deux.

Le système utilise des représentations textuelles et visuelles issues de CLIP, associées à un modèle de fusion multimodale et de classification. Il produit une prédiction indiquant si un contenu est potentiellement haineux.

L'objectif est d'assister les opérateurs dans l'identification des contenus nécessitant une attention particulière. Le système ne doit pas être considéré comme une autorité définitive pour juger un contenu ou prendre automatiquement une décision ayant des conséquences importantes sur un utilisateur.

Ce document présente les principaux risques, les limites connues et les mesures de précaution associées au projet.

## 2. Utilisation prévue et utilisations à éviter

### 2.1 Utilisation prévue

La plateforme peut être utilisée pour :

- Analyser des publications textuelles et visuelles.
- Identifier des contenus potentiellement haineux.
- Prioriser les contenus nécessitant une vérification humaine.
- Faciliter la révision et la traçabilité des décisions.
- Évaluer les prédictions à partir d'annotations humaines.
- Surveiller les changements de distribution des données.

### 2.2 Utilisations à éviter

Le système ne doit pas être utilisé :

- Comme unique fondement d'une sanction ou d'une exclusion.
- Pour surveiller ou profiler des personnes en raison de leurs opinions.
- Pour identifier automatiquement l'appartenance politique, religieuse ou ethnique d'une personne.
- Pour prendre seul des décisions concernant l'emploi, l'accès aux services ou les droits fondamentaux.
- Pour produire des classements individuels sans justification légitime.
- Pour contourner les mécanismes de modération et de recours humains.

Toute utilisation dans un contexte sensible nécessite une analyse spécifique des risques et des garanties supplémentaires.

## 3. Analyse des principaux risques

| Risque | Description | Conséquence possible |
|---|---|---|
| Faux positif | Un contenu non haineux est classé comme haineux. | Modération injustifiée ou atteinte à la liberté d'expression. |
| Faux négatif | Un contenu haineux est classé comme non haineux. | Contenu préjudiciable non détecté. |
| Ambiguïté contextuelle | Le modèle interprète mal l'ironie, le sarcasme ou une citation. | Classification incorrecte. |
| Biais des données | Les données d'entraînement ne représentent pas toutes les populations et situations. | Performances inégales selon les contextes. |
| Dérive des données | Les nouveaux contenus diffèrent des données de référence. | Fiabilité potentiellement réduite des prédictions. |
| Mauvaise interprétation | Un utilisateur considère le score comme une certitude. | Décision inadaptée ou excessive. |
| Utilisation abusive | Le système est détourné pour surveiller ou censurer des opinions. | Atteinte aux droits et libertés. |

## 4. Biais et limites des données

Le projet utilise notamment les jeux de données Hateful Memes et Sentiment140.

Ces jeux de données ne représentent pas nécessairement l'ensemble des langues, cultures, communautés et contextes dans lesquels la plateforme pourrait être utilisée.

Les principaux risques sont :

- Une représentation insuffisante de certaines communautés.
- Des différences culturelles dans l'expression de l'humour, de l'ironie et de l'offense.
- Des termes ambigus pouvant être interprétés différemment selon le contexte.
- Des déséquilibres éventuels entre les classes.
- Des différences entre les données d'entraînement et les contenus réels.

Les performances mesurées sur les jeux de test ne garantissent pas les mêmes résultats sur toutes les populations ou tous les domaines. Une évaluation complémentaire sur des données représentatives du contexte réel est nécessaire avant tout déploiement opérationnel.

## 5. Limites du modèle multimodal

Le modèle repose sur des représentations textuelles et visuelles issues de CLIP, puis sur un mécanisme de fusion multimodale.

Ses principales limites sont :

- Une image et son texte associé peuvent transmettre un sens différent de celui interprété séparément.
- Le contexte culturel ou conversationnel peut être insuffisant.
- L'ironie, l'humour et les expressions détournées sont difficiles à interpréter.
- Les contenus rares ou éloignés des données d'entraînement peuvent produire des prédictions peu fiables.
- Une prédiction ne constitue pas une explication complète du fonctionnement interne du modèle.
- Le score produit ne représente pas une certitude quant à la présence réelle de contenu haineux.

Le seuil de décision actuellement utilisé dans le projet est de **0,28**. Il s'agit d'un paramètre opérationnel du projet et non d'une frontière universelle entre contenu haineux et non haineux. Toute modification de ce seuil doit être accompagnée d'une nouvelle évaluation sur un jeu de validation adapté.

## 6. Supervision et intervention humaines

La plateforme intègre un mécanisme de révision humaine.

Les opérateurs peuvent notamment :

- Consulter les analyses nécessitant une attention particulière.
- Examiner les informations associées à une prédiction.
- Valider, rejeter ou demander une vérification complémentaire.
- Enregistrer une annotation indépendante correspondant à la classe réelle.

L'annotation de la classe réelle utilise les valeurs suivantes :

- `0` : non haineux.
- `1` : haineux.

Cette annotation est indépendante de l'action de modération. Elle permet de comparer les prédictions du modèle aux annotations humaines pour calculer des métriques de performance.

Une décision humaine doit tenir compte du contexte et ne pas se limiter au score produit par le modèle.

## 7. Surveillance et suivi des risques

Le projet intègre plusieurs mécanismes de surveillance :

- PSI pour détecter les changements de distribution des probabilités prédites.
- Taux d'images manquantes.
- Taux de textes manquants.
- Taux de prédictions positives.
- Accuracy, precision, recall et F1 à partir des annotations humaines disponibles.
- Métriques techniques exposées pour Prometheus.

Une alerte de dérive signale un changement de distribution des données observées. Elle ne démontre pas, à elle seule, une dégradation des performances du modèle.

Les métriques calculées à partir des annotations humaines doivent être interprétées en tenant compte du nombre et de la représentativité des exemples annotés. Une couverture faible ne permet pas de conclure sur les performances générales du système.

Un réentraînement doit être précédé d'une analyse des nouvelles données, d'une validation et d'une comparaison avec le modèle actuellement déployé. Une alerte de dérive ne doit pas déclencher automatiquement un remplacement du modèle.

## 8. Mesures de réduction des risques

| Domaine | Mesure recommandée |
|---|---|
| Décision | Prévoir une vérification humaine pour les cas sensibles. |
| Biais | Évaluer les performances sur des données diversifiées et représentatives. |
| Qualité des données | Contrôler les données avant leur utilisation. |
| Seuil de décision | Justifier le seuil et réévaluer son impact. |
| Monitoring | Surveiller les changements de distribution. |
| Performance | Utiliser des annotations humaines indépendantes. |
| Traçabilité | Conserver les informations nécessaires à l'audit. |
| Sécurité | Limiter les accès aux données et aux interfaces d'administration. |
| Évolution du modèle | Valider tout nouveau modèle avant sa mise en production. |

Ces mesures constituent des principes de réduction des risques. Leur application complète doit être accompagnée de procédures organisationnelles adaptées au contexte réel de déploiement.

## 9. Informations à communiquer aux utilisateurs

Les utilisateurs de la plateforme doivent être informés que :

- Le résultat est une prédiction automatique et non un jugement définitif.
- Une erreur de classification est possible.
- Le modèle peut ne pas interpréter correctement certains contextes.
- Le score produit ne constitue pas une preuve.
- Une vérification humaine est nécessaire avant toute décision sensible.
- Les performances dépendent des données d'entraînement et d'évaluation.
- Une alerte de dérive indique un changement de distribution, et non nécessairement une perte de précision.

## 10. Conclusion

La plateforme Automatisation-DataOps doit être considérée comme un outil d'assistance à la modération multimodale.

Une utilisation responsable nécessite une supervision humaine, une évaluation continue, une surveillance des données et une communication transparente sur les limites du modèle.

Le système doit rester considéré comme un prototype d'ingénierie et de recherche tant que les validations complémentaires, les garanties organisationnelles et les exigences propres à un déploiement réel ne sont pas établies.
