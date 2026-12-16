# Projet Ventes : Plateforme d'analyse et de prédiction

## Objectif du projet

Ce projet transforme un jeu de données de ventes (fichier `Donnees_Ventes.xlsx`) en une **plateforme web interactive** qui permet de :

- explorer les données de ventes grâce à des statistiques et des diagrammes ;
- comprendre les facteurs qui influencent les ventes (produit, région, vendeur, mois) ;
- obtenir une **prédiction** grâce à un modèle de machine learning intégré à la plateforme ;
- consulter les **performances** du modèle.

Le projet couvre toute la chaîne de traitement de la donnée : **nettoyage, analyse, modélisation, déploiement**.

## Les données

Le jeu de données contient **500 lignes** et **7 colonnes** :

| Colonne | Description |
|---|---|
| Mois | Mois de la vente (12 mois) |
| Produit | Jeans, Vestes, Chaussures, Robes, T-shirts |
| Quantité Vendue | Nombre d'articles vendus |
| Prix Unitaire (€) | Prix d'un article |
| Total (€) | Montant de la vente (Quantité × Prix) |
| Vendeur | Alice, Bob, Charlie, Diana, Eva, Farid |
| Région | Nord, Sud, Est, Ouest |

**Qualité des données** : des valeurs manquantes sont présentes dans `Quantité Vendue`, `Prix Unitaire (€)` et `Vendeur` (50 par colonne). Comme `Total = Quantité × Prix`, une partie des valeurs manquantes peut être reconstituée par calcul.

## Les étapes du projet

### 1. Nettoyage et préparation des données
- Chargement et inspection du fichier.
- Traitement des valeurs manquantes (reconstitution par calcul quand c'est possible, suppression ou remplacement sinon).
- Vérification des types, des doublons et des valeurs aberrantes.
- Export du jeu de données propre : `data/ventes_clean.csv`.

### 2. Analyse exploratoire (EDA)
- Statistiques descriptives (moyenne, médiane, écart-type, minimum, maximum).
- Analyse des ventes par produit, par région, par vendeur et par mois.
- Étude des corrélations entre les variables.
- Création des diagrammes : histogrammes, boxplots, courbes d'évolution mensuelle, diagrammes en barres, heatmap de corrélation.

### 3. Modèle de machine learning
- Choix du problème : prédiction du montant des ventes (`Total (€)`) à partir du mois, du produit, de la région et du vendeur.
- Encodage des variables catégorielles et séparation entraînement / test.
- Entraînement et comparaison de plusieurs modèles (régression linéaire, Random Forest, Gradient Boosting).
- Évaluation avec les métriques RMSE, MAE et R².
- Sauvegarde du meilleur modèle : `models/modele.joblib`.

> La quantité et le prix ne sont pas utilisés comme variables d'entrée, car leur produit donne directement le total.

### 4. Plateforme web (Streamlit)
- **Accueil** : présentation du projet et des données.
- **Statistiques** : indicateurs clés et tableaux.
- **Visualisations** : diagrammes interactifs avec filtres (mois, produit, région, vendeur).
- **Prédiction** : formulaire de saisie et résultat du modèle en direct.
- **Performance du modèle** : métriques et graphiques d'évaluation.

### 5. Déploiement et documentation
- Tests de l'application.
- Déploiement sur Streamlit Community Cloud.
- Rapport et présentation finale.

## Structure du dépôt

```
projet-ventes/
├── data/              # Données nettoyées (ventes_clean.csv)
├── notebooks/         # Notebooks Colab : 01_EDA.ipynb, 02_Modele.ipynb
├── models/            # Modèle sauvegardé (modele.joblib)
├── app/               # Application Streamlit (app.py)
├── requirements.txt   # Bibliothèques Python nécessaires
├── .gitignore
└── README.md
```

## Technologies utilisées

- **Python** : pandas, numpy
- **Visualisation** : matplotlib, seaborn, plotly
- **Machine learning** : scikit-learn, joblib
- **Plateforme web** : Streamlit
- **Outils de travail** : Google Colab, Google Drive, Git et GitHub, VS Code

## Répartition de l'équipe

| Rôle | Membre | Responsabilités |
|---|---|---|
| Data et analyse | À compléter | Nettoyage, EDA, diagrammes |
| Machine learning | À compléter | Modèle, évaluation, sauvegarde |
| Plateforme | À compléter | Application Streamlit, intégration, déploiement |

## Installation et lancement

1. Cloner le dépôt :
   ```bash
   git clone https://github.com/TON_PSEUDO/projet-ventes.git
   cd projet-ventes
   ```
2. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```
3. Lancer l'application :
   ```bash
   streamlit run app/app.py
   ```
4. Ouvrir `http://localhost:8501` dans le navigateur.

## Organisation du travail

- Les notebooks de travail sont développés sur **Google Colab**, avec les données partagées sur **Google Drive**.
- Le code et les fichiers finaux sont versionnés sur **GitHub**.
- Chaque membre travaille sur sa propre branche, les fusions vers `main` se font par Pull Request.

## Avancement

- [ ] Nettoyage des données
- [ ] Analyse exploratoire et diagrammes
- [ ] Modèle de machine learning
- [ ] Plateforme Streamlit
- [ ] Déploiement
- [ ] Rapport et présentation