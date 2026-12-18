"""
corriger_ventes_clean.py
Corrige les lignes de ventes_clean.csv où Quantité Vendue ET Prix Unitaire (€)
manquent en même temps (cas non reconstructible par calcul direct).

Stratégie :
1. Imputer Quantité Vendue par la médiane du même Produit (lignes complètes uniquement)
2. Déduire Prix Unitaire (€) = Total (€) / Quantité Vendue imputée
   -> garde une cohérence EXACTE avec le Total déjà connu, au lieu d'imputer
      les deux valeurs indépendamment.
"""

import pandas as pd
from pathlib import Path

RACINE = Path(__file__).resolve().parent
FICHIER = RACINE / "data" / "ventes_clean.csv"

df = pd.read_csv(FICHIER)

avant = df[["Quantité Vendue", "Prix Unitaire (€)"]].isnull().sum()
print("Valeurs manquantes AVANT correction :")
print(avant)

# Lignes où les deux colonnes manquent en même temps
masque_double_nan = df["Quantité Vendue"].isnull() & df["Prix Unitaire (€)"].isnull()
print(f"\n{masque_double_nan.sum()} ligne(s) avec double valeur manquante détectée(s) :")
print(df.loc[masque_double_nan, ["Mois", "Produit", "Total (€)", "Vendeur", "Région"]])

# Médiane de Quantité Vendue par Produit, calculée sur les lignes complètes uniquement
medianes_par_produit = (
    df.loc[~masque_double_nan]
    .groupby("Produit")["Quantité Vendue"]
    .median()
)

for idx in df.index[masque_double_nan]:
    produit = df.loc[idx, "Produit"]
    total = df.loc[idx, "Total (€)"]

    quantite_imputee = round(medianes_par_produit[produit])
    prix_deduit = round(total / quantite_imputee, 2)

    df.loc[idx, "Quantité Vendue"] = quantite_imputee
    df.loc[idx, "Prix Unitaire (€)"] = prix_deduit

    print(
        f"\n-> Ligne {idx} ({produit}, Total={total}) corrigée : "
        f"Quantité={quantite_imputee} (médiane du produit), "
        f"Prix déduit={prix_deduit} (= Total / Quantité)"
    )

apres = df[["Quantité Vendue", "Prix Unitaire (€)"]].isnull().sum()
print("\nValeurs manquantes APRÈS correction :")
print(apres)

assert apres.sum() == 0, "Il reste des valeurs manquantes !"
assert df.duplicated().sum() == 0, "Des doublons ont été introduits !"

df.to_csv(FICHIER, index=False)
print(f"\n✅ {FICHIER} corrigé et sauvegardé : {df.shape[0]} lignes, 0 valeur manquante, 0 doublon.")