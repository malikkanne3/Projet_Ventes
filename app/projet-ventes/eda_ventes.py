"""
EDA_ventes.py
Étape 2 du projet : Analyse exploratoire des données (EDA) sur ventes_clean.csv
Basé sur le cours Analyse_de_donnees_Python_L3 — section 5 (Matplotlib/Seaborn/Plotly)

Génère :
- Statistiques descriptives
- Analyse des corrélations (heatmap)
- Évolution mensuelle des ventes
- Top produits
- Ventes par région / par vendeur
- Export des figures en PNG (pour le rapport) + en HTML interactif (Plotly, pour l'app Streamlit)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from pathlib import Path

# --- Configuration des chemins (identique à preparer_donnees.py) ---
RACINE = Path(__file__).resolve().parent
FICHIER_DONNEES = RACINE / "data" / "ventes_clean.csv"
DOSSIER_FIGURES = RACINE / "figures"
DOSSIER_FIGURES.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# --- Chargement ---
df = pd.read_csv(FICHIER_DONNEES)
print(f"Données chargées : {df.shape[0]} lignes, {df.shape[1]} colonnes")
print(df.dtypes)

# S'assurer que Mois est bien ordonné chronologiquement si c'est une chaîne de type "2024-01"
if df["Mois"].dtype == object:
    try:
        df["Mois"] = pd.to_datetime(df["Mois"])
    except Exception:
        pass

# ============================================================
# 1. Statistiques descriptives
# ============================================================
print("\n=== Statistiques descriptives ===")
stats = df.describe(include="all")
print(stats)
stats.to_csv(DOSSIER_FIGURES / "statistiques_descriptives.csv")

# ============================================================
# 2. Corrélations (variables numériques uniquement)
# ============================================================
colonnes_numeriques = df.select_dtypes(include="number").columns
corr = df[colonnes_numeriques].corr()

plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True)
plt.title("Heatmap de corrélation")
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / "heatmap_correlation.png", dpi=150)
plt.close()
print("✅ heatmap_correlation.png généré")

# ============================================================
# 3. Évolution mensuelle du Total des ventes
# ============================================================
evolution_mensuelle = df.groupby("Mois")["Total (€)"].sum().reset_index()

plt.figure(figsize=(9, 5))
sns.lineplot(data=evolution_mensuelle, x="Mois", y="Total (€)", marker="o")
plt.title("Évolution mensuelle du Total des ventes")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / "evolution_mensuelle.png", dpi=150)
plt.close()
print("✅ evolution_mensuelle.png généré")

# Version interactive Plotly (réutilisable directement dans app.py, page Visualisations)
fig_evolution = px.line(
    evolution_mensuelle, x="Mois", y="Total (€)",
    title="Évolution mensuelle du Total des ventes", markers=True
)
fig_evolution.write_html(DOSSIER_FIGURES / "evolution_mensuelle.html")

# ============================================================
# 4. Top produits (par Total des ventes)
# ============================================================
top_produits = (
    df.groupby("Produit")["Total (€)"].sum()
    .sort_values(ascending=False)
    .reset_index()
)

plt.figure(figsize=(8, 5))
sns.barplot(data=top_produits, x="Total (€)", y="Produit", palette="viridis")
plt.title("Total des ventes par produit")
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / "top_produits.png", dpi=150)
plt.close()
print("✅ top_produits.png généré")

fig_produits = px.bar(
    top_produits, x="Total (€)", y="Produit", orientation="h",
    title="Total des ventes par produit"
)
fig_produits.write_html(DOSSIER_FIGURES / "top_produits.html")

# ============================================================
# 5. Ventes par région
# ============================================================
ventes_region = df.groupby("Région")["Total (€)"].sum().sort_values(ascending=False).reset_index()

plt.figure(figsize=(7, 5))
sns.barplot(data=ventes_region, x="Région", y="Total (€)", palette="mako")
plt.title("Total des ventes par région")
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / "ventes_par_region.png", dpi=150)
plt.close()
print("✅ ventes_par_region.png généré")

# ============================================================
# 6. Ventes par vendeur
# ============================================================
ventes_vendeur = df.groupby("Vendeur")["Total (€)"].sum().sort_values(ascending=False).reset_index()

plt.figure(figsize=(8, 5))
sns.barplot(data=ventes_vendeur, x="Total (€)", y="Vendeur", palette="crest")
plt.title("Total des ventes par vendeur")
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / "ventes_par_vendeur.png", dpi=150)
plt.close()
print("✅ ventes_par_vendeur.png généré")

print("\n🎉 EDA terminée. Toutes les figures sont dans le dossier 'figures/'.")