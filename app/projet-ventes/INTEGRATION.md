# Ce que la plateforme attend

## Lancer
    pip install -r requirements.txt
    streamlit run app/app.py

## Personne A (données)
Fichier `data/ventes_clean.csv`, séparateur virgule, avec exactement ces colonnes :
`Mois, Produit, Région, Vendeur, Quantité Vendue, Prix Unitaire (€), Total (€)`

## Personne B (modèle)
1. `models/modele.joblib` : un Pipeline scikit-learn **complet** (encodage + modèle), qui accepte
   un DataFrame `Mois, Produit, Région, Vendeur` avec les mêmes valeurs que le CSV.
2. `models/metriques.json` : {"RMSE": 0.0, "MAE": 0.0, "R2": 0.0}
3. `models/predictions_test.csv` : colonnes `reel,predit`

Code à ajouter à la fin du notebook (adapter les noms de variables) :

    import json, joblib, pandas as pd
    joblib.dump(pipeline, "models/modele.joblib")
    json.dump({"RMSE": float(rmse), "MAE": float(mae), "R2": float(r2)},
              open("models/metriques.json", "w"))
    pd.DataFrame({"reel": y_test, "predit": y_pred}).to_csv("models/predictions_test.csv", index=False)

B doit utiliser la même version de scikit-learn que la plateforme : une fois le modèle reçu,
fixez-la dans requirements.txt (`scikit-learn==x.y.z`).
