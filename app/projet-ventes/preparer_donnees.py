"""Nettoyage provisoire, à remplacer par celui de la personne A."""
import pandas as pd

df = pd.read_excel("data/Donnees_Ventes.xlsx")
q, p, t = "Quantité Vendue", "Prix Unitaire (€)", "Total (€)"
df[q] = df[q].fillna(df[t] / df[p])
df[p] = df[p].fillna(df[t] / df[q])
df["Vendeur"] = df["Vendeur"].fillna("Inconnu")
df.to_csv("data/ventes_clean.csv", index=False)
print(len(df), "lignes ;", int(df[q].isna().sum()), "sans quantité ni prix")
