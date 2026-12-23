# Politique de confidentialité et protection des données

**Projet :** Automatisation-DataOps  
**Document :** Data Privacy  
**Version :** 1.0  
**Périmètre :** Modération multimodale — Task 6

## 1. Objectif

Ce document décrit les données traitées par la plateforme de modération multimodale Automatisation-DataOps, les modalités de stockage observées dans le projet, les risques liés à leur traitement et les mesures recommandées pour renforcer leur protection.

La plateforme est conçue pour analyser des contenus textuels et visuels, produire des prédictions de modération et permettre leur révision humaine.

Cette documentation décrit l'implémentation technique observée. Elle ne constitue pas une certification de conformité réglementaire.

## 2. Catégories de données traitées

La plateforme peut traiter les catégories de données suivantes :

| Catégorie | Données concernées | Utilisation |
|---|---|---|
| Contenu textuel | Texte soumis à l'analyse | Analyse multimodale et classification |
| Contenu visuel | Images JPEG, PNG ou WEBP | Extraction des caractéristiques visuelles |
| Résultats du modèle | Classe prédite, score et seuil | Présentation du résultat de modération |
| Informations techniques | Nom du modèle et version | Traçabilité des prédictions |
| Informations de révision | Statut, action, note et date de révision | Suivi des interventions humaines |
| Annotations | Classe réelle (0 ou 1) | Évaluation des performances du modèle |
| Métadonnées | Identifiant et date de création de l'analyse | Consultation et suivi des analyses |

Le projet ne nécessite pas, pour son fonctionnement de base, de collecter volontairement des informations d'identification personnelle. Toutefois, les textes et images soumis peuvent contenir des informations personnelles ou sensibles.

Il est donc recommandé de ne soumettre que les contenus nécessaires aux objectifs de test et de modération.

## 3. Finalités du traitement

Les données sont utilisées pour :

- Analyser les contenus textuels et visuels soumis à la plateforme.
- Produire une prédiction de classification.
- Afficher les résultats et les informations associées.
- Permettre la révision humaine des contenus.
- Enregistrer les annotations de référence.
- Calculer les métriques de performance.
- Surveiller les changements de distribution des données.
- Assurer le suivi technique et l'évaluation du modèle.

Les données ne doivent pas être réutilisées pour des finalités incompatibles avec ces objectifs sans évaluation préalable.

## 4. Collecte et traitement des données

La route `/predict` accepte une image, un texte ou les deux.

Les contrôles observés dans le code comprennent :

- La présence d'au moins une modalité non vide.
- Une limite de 2 000 caractères pour le texte.
- L'acceptation des formats JPEG, PNG et WEBP.
- La génération d'un nom de fichier UUID pour les images enregistrées.

Les images sont enregistrées dans :

`backend_api/uploads/`

Les informations relatives aux analyses sont enregistrées dans une base SQLite.

Le traitement comprend les étapes suivantes :

1. Réception du contenu soumis.
2. Validation des entrées.
3. Extraction des représentations textuelles et visuelles.
4. Inférence par le modèle multimodal.
5. Enregistrement du résultat et des métadonnées.
6. Consultation et révision éventuelle par un opérateur.

## 5. Stockage et conservation

### 5.1 Base de données

Le projet utilise SQLite pour enregistrer les analyses.

La table `analyses` contient notamment :

- `created_at` : date de création.
- `image_filename` : nom du fichier image.
- `text` : texte soumis.
- `label` : classe prédite.
- `probability` : score de prédiction.
- `threshold` : seuil utilisé.
- `decision` : décision issue de la classification.
- `model_name` et `model_version` : informations sur le modèle.
- `status` : statut de l'analyse.
- `review_action` : action de révision.
- `review_note` : note associée à la révision.
- `reviewed_at` : date de révision.
- `ground_truth` : annotation humaine de référence.

### 5.2 Persistance Docker

La configuration Docker Compose utilise un volume pour conserver la base SQLite entre les redémarrages du conteneur.

Les images téléversées sont stockées dans le répertoire `backend_api/uploads/`. Leur persistance et leur sauvegarde doivent être gérées explicitement dans la configuration de déploiement.

### 5.3 Durée de conservation

Aucune durée de conservation automatique ni politique de suppression périodique n'a été identifiée dans les éléments du code examinés.

Une politique de conservation doit être définie avant un déploiement opérationnel. Elle doit préciser :

- La durée de conservation des textes.
- La durée de conservation des images.
- La durée de conservation des résultats et annotations.
- Les conditions de suppression des données.
- Les modalités de gestion des sauvegardes.

Les données ne devraient être conservées que pendant la durée nécessaire aux finalités définies.

## 6. Accès aux données et sécurité

### 6.1 Éléments observés

Le projet comporte :

- Une base SQLite locale.
- Un stockage des images dans un répertoire dédié.
- Une génération de noms d'images par UUID.
- Une vérification du nom de fichier dans la route de consultation des images.
- Une configuration CORS limitant les origines autorisées à une liste définie.
- Une configuration Docker avec persistance des données.

La configuration CORS contrôle les origines autorisées par le navigateur. Elle ne remplace pas un mécanisme d'authentification ou d'autorisation.

### 6.2 Limites identifiées

Dans les routes et extraits examinés, aucun mécanisme d'authentification ou de contrôle d'accès par utilisateur n'a été identifié pour les opérations de consultation et de révision.

Aucun mécanisme de chiffrement des données stockées ni aucune politique de rotation des secrets n'ont été confirmés dans cet audit.

Ces points doivent être vérifiés et renforcés avant toute exposition de l'API à des utilisateurs ou à des réseaux non maîtrisés.

### 6.3 Mesures recommandées

Les mesures suivantes sont recommandées :

- Ajouter une authentification pour les utilisateurs de l'application.
- Définir des rôles et des autorisations pour les opérations de consultation et de révision.
- Protéger les communications avec HTTPS en environnement de déploiement.
- Restreindre les accès au système de fichiers et à la base SQLite.
- Protéger les secrets et les paramètres sensibles à l'aide de variables d'environnement adaptées.
- Étudier le chiffrement des données au repos.
- Mettre en place des sauvegardes protégées.
- Éviter l'exposition publique des fichiers téléversés sans contrôle d'accès.
- Limiter les informations sensibles présentes dans les journaux techniques.

## 7. Gestion des images téléversées

Les images sont enregistrées avec un nom généré par UUID afin de ne pas utiliser directement leur nom d'origine.

La route `/uploads/{filename}` permet de récupérer une image enregistrée. Elle vérifie que le nom fourni ne contient pas de chemin différent de son nom de fichier.

Cette vérification contribue à limiter les accès par traversée de répertoires, mais ne constitue pas à elle seule un contrôle d'autorisation.

Pour un déploiement réel, il est recommandé de :

- Contrôler les autorisations avant de retourner une image.
- Limiter la taille maximale des fichiers.
- Vérifier le format réel du contenu et ne pas se fier uniquement au type MIME déclaré.
- Prévoir une suppression contrôlée des fichiers devenus inutiles.
- Empêcher l'accès direct non autorisé au répertoire de stockage.

## 8. Droits et demandes relatives aux données

Une procédure organisationnelle doit être définie pour traiter les demandes relatives aux données, notamment :

- La consultation des données conservées.
- La correction des informations inexactes.
- La suppression des données lorsque cela est applicable.
- La prise en compte des demandes de limitation du traitement.
- La gestion des incidents liés à la confidentialité.

Les routes examinées ne permettent pas de confirmer l'existence d'une procédure complète de gestion de ces demandes.

Les modalités applicables doivent être définies selon le contexte de déploiement et les obligations réglementaires pertinentes.

## 9. Responsabilités et bonnes pratiques

Les personnes utilisant la plateforme doivent :

- Ne soumettre que les contenus nécessaires à l'analyse.
- Éviter les données personnelles non indispensables.
- Ne pas partager publiquement les contenus téléversés.
- Vérifier les résultats avant toute décision de modération.
- Protéger les accès à l'application et à son environnement.
- Signaler les incidents de sécurité ou de confidentialité.
- Respecter les règles de conservation et de suppression définies par l'organisation.

## 10. Améliorations recommandées avant déploiement

| Domaine | Amélioration |
|---|---|
| Authentification | Mettre en place une authentification des utilisateurs. |
| Autorisations | Définir les rôles et les permissions. |
| Chiffrement | Évaluer le chiffrement des données au repos et en transit. |
| Conservation | Définir des durées de conservation adaptées. |
| Suppression | Ajouter un mécanisme contrôlé de suppression des analyses et images. |
| Sauvegardes | Définir une politique de sauvegarde et de restauration sécurisée. |
| Journalisation | Éviter l'enregistrement de contenus sensibles dans les logs. |
| Sécurité des uploads | Renforcer les validations et les contrôles d'accès aux images. |
| Gouvernance | Définir les responsabilités et les procédures de traitement des demandes. |

## 11. Conclusion

La plateforme traite des contenus textuels et visuels qui peuvent contenir des informations personnelles. La protection de ces données doit donc être prise en compte dès la conception et tout au long du cycle de vie du projet.

L'implémentation actuelle prévoit un stockage SQLite, un répertoire dédié aux images et une persistance Docker. L'audit met également en évidence des points à renforcer, notamment l'authentification, les autorisations, la conservation et la suppression des données.

Avant tout déploiement opérationnel, ces mesures doivent être évaluées, mises en œuvre et documentées en fonction des exigences de sécurité et de confidentialité applicables.
