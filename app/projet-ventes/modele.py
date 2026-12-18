import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Exécuté depuis projet-ventes/ -> data/ et models/ sont dans ce même dossier
RACINE = Path(__file__).resolve().parent
FICHIER_DONNEES = RACINE / "data" / "ventes_clean.csv"
DOSSIER_MODELS = RACINE / "models"
DOSSIER_MODELS.mkdir(exist_ok=True)

df = pd.read_csv(FICHIER_DONNEES)
print(f"Données chargées : {df.shape[0]} lignes, {df.shape[1]} colonnes")

# --- 2. Features et cible ---
FEATURES = ["Mois", "Produit", "Région", "Vendeur"]
CIBLE = "Total (€)"

X = df[FEATURES]
y = df[CIBLE]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train : {X_train.shape[0]} lignes | Test : {X_test.shape[0]} lignes")

# --- 3. Prétraitement ---
preprocesseur = ColumnTransformer(
    transformers=[
        ("categorique", OneHotEncoder(handle_unknown="ignore"), FEATURES)
    ]
)

# --- 4. Entraînement et comparaison des modèles ---
modeles = {
    "RegressionLineaire": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
}

resultats = {}
pipelines = {}

for nom, modele in modeles.items():
    pipeline = Pipeline(steps=[
        ("preprocessing", preprocesseur),
        ("modele", modele),
    ])
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    mae = float(mean_absolute_error(y_test, predictions))
    r2 = float(r2_score(y_test, predictions))

    resultats[nom] = {"RMSE": rmse, "MAE": mae, "R2": r2}
    pipelines[nom] = pipeline

    print(f"{nom:20s} -> RMSE={rmse:.2f}  MAE={mae:.2f}  R2={r2:.3f}")

# --- 5. Tableau comparatif et sélection du meilleur modèle ---
comparaison = pd.DataFrame(resultats).T.sort_values("RMSE")
print("\n=== Comparaison des modèles ===")
print(comparaison)

meilleur_nom = comparaison.index[0]
meilleur_pipeline = pipelines[meilleur_nom]
print(f"\n✅ Meilleur modèle (RMSE le plus bas) : {meilleur_nom}")

# --- 6. Export des livrables (models/) ---
chemin_modele = DOSSIER_MODELS / "modele.joblib"
joblib.dump(meilleur_pipeline, chemin_modele)
print(f"✅ {chemin_modele} exporté")

metriques = {
    "modele_retenu": meilleur_nom,
    "RMSE": resultats[meilleur_nom]["RMSE"],
    "MAE": resultats[meilleur_nom]["MAE"],
    "R2": resultats[meilleur_nom]["R2"],
    "comparaison": resultats,
}
chemin_metriques = DOSSIER_MODELS / "metriques.json"
with open(chemin_metriques, "w", encoding="utf-8") as f:
    json.dump(metriques, f, indent=2, ensure_ascii=False)
print(f"✅ {chemin_metriques} exporté")

predictions_test = X_test.copy()
predictions_test["reel"] = y_test.values
predictions_test["predit"] = meilleur_pipeline.predict(X_test)
chemin_predictions = DOSSIER_MODELS / "predictions_test.csv"
predictions_test.to_csv(chemin_predictions, index=False)
print(f"✅ {chemin_predictions} exporté")

print("\n🎉 Les 3 fichiers attendus par INTEGRATION.md sont dans models/.")

# --- 7. Vérification rapide ---
pipeline_recharge = joblib.load(chemin_modele)
exemple = pd.DataFrame([{
    "Mois": "Décembre",
    "Produit": "Robes",
    "Région": "Est",
    "Vendeur": "Alice",
}])
prediction_exemple = pipeline_recharge.predict(exemple)[0]
print(f"\nPrédiction exemple (Décembre, Robes, Est, Alice) : {prediction_exemple:.2f} €")