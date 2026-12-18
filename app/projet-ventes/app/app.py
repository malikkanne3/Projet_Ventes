"""ModaPulse : plateforme d'analyse et de prédiction des ventes (Streamlit)."""
import base64
import html
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ASSETS = Path(__file__).resolve().parent / "assets"
COULEURS = ["#7C6CFF", "#3DE0E8", "#FF7A9C", "#FFC46B", "#6EE7A8", "#B9A8FF", "#8389B8"]

# ---------- Contrat avec les personnes A et B ----------
RACINE = Path(__file__).resolve().parent.parent
FICHIER_DONNEES = RACINE / "data" / "ventes_clean.csv"
FICHIER_MODELE = RACINE / "models" / "modele.joblib"
FICHIER_METRIQUES = RACINE / "models" / "metriques.json"
FICHIER_PREDICTIONS = RACINE / "models" / "predictions_test.csv"

QTE, PRIX, TOTAL = "Quantité Vendue", "Prix Unitaire (€)", "Total (€)"
ENTREES = ["Mois", "Produit", "Région", "Vendeur"]
COLONNES = ENTREES + [QTE, PRIX, TOTAL]
MOIS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
           "août", "septembre", "octobre", "novembre", "décembre"]


def trier_mois(valeurs):
    """Ordre du calendrier (noms français), sinon ordre naturel."""
    def cle(v):
        texte = str(v).strip().lower()
        if texte in MOIS_FR:
            return (0, MOIS_FR.index(texte), "")
        if texte.isdigit():
            return (0, int(texte), "")
        return (1, 0, texte)
    return sorted(valeurs, key=cle)


# ---------- Chargement ----------
def donnees_demo():
    rng = np.random.default_rng(42)
    n = 500
    df = pd.DataFrame({
        "Mois": rng.choice([m.capitalize() for m in MOIS_FR], n),
        "Produit": rng.choice(["Jeans", "Vestes", "Chaussures", "Robes", "T-shirts"], n),
        "Région": rng.choice(["Nord", "Sud", "Est", "Ouest"], n),
        "Vendeur": rng.choice(["Alice", "Bob", "Charlie", "Diana", "Eva", "Farid"], n),
        QTE: rng.integers(1, 21, n),
        PRIX: rng.uniform(10, 100, n).round(2),
    })
    df[TOTAL] = (df[QTE] * df[PRIX]).round(2)
    return df


@st.cache_data
def charger_donnees():
    if not FICHIER_DONNEES.exists():
        return donnees_demo(), True
    df = pd.read_csv(FICHIER_DONNEES)
    manquantes = [c for c in COLONNES if c not in df.columns]
    if manquantes:
        st.error(f"Colonnes absentes de {FICHIER_DONNEES.name} : {', '.join(manquantes)}")
        st.stop()
    df["Vendeur"] = df["Vendeur"].fillna("Inconnu")
    return df, False


@st.cache_resource
def charger_modele(df):
    """Modèle de B s'il existe, sinon modèle provisoire évalué sur un jeu de test."""
    if FICHIER_MODELE.exists():
        metriques = (json.loads(FICHIER_METRIQUES.read_text(encoding="utf-8"))
                     if FICHIER_METRIQUES.exists() else None)
        preds = pd.read_csv(FICHIER_PREDICTIONS) if FICHIER_PREDICTIONS.exists() else None
        return joblib.load(FICHIER_MODELE), metriques, preds, False

    d = df.dropna(subset=[TOTAL])
    X_train, X_test, y_train, y_test = train_test_split(
        d[ENTREES].astype(str), d[TOTAL], test_size=0.2, random_state=42)
    modele = make_pipeline(
        ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ENTREES)]),
        LinearRegression())
    modele.fit(X_train, y_train)
    y_pred = modele.predict(X_test)
    metriques = {"RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                 "MAE": float(mean_absolute_error(y_test, y_pred)),
                 "R2": float(r2_score(y_test, y_pred))}
    preds = pd.DataFrame({"reel": y_test.values, "predit": y_pred})
    return modele, metriques, preds, True


def filtrer(df):
    """Filtres de la barre latérale. Aucune sélection = tout garder."""
    st.sidebar.header("Filtres")
    for col in ENTREES:
        valeurs = df[col].dropna().unique()
        options = trier_mois(valeurs) if col == "Mois" else sorted(valeurs, key=str)
        cle = f"filtre_{col}"
        # conserve la sélection quand on change de page
        if cle in st.session_state:
            st.session_state[cle] = st.session_state[cle]
        choix = st.sidebar.multiselect(col, options, key=cle, placeholder="Tous")
        if choix:
            df = df[df[col].isin(choix)]
    if df.empty:
        st.warning("Aucune vente ne correspond à ces filtres.")
        st.stop()
    return df


def euros(x, decimales=0):
    return f"{x:,.{decimales}f} €".replace(",", "\u202f").replace(".", ",")


# ---------- Habillage ----------
def style():
    css = (ASSETS / "style.css").read_text(encoding="utf-8")
    for nom, famille, poids in [("space-grotesk-latin-600", "Space Grotesk", 600),
                                ("space-grotesk-latin-700", "Space Grotesk", 700),
                                ("inter-latin-400", "Inter", 400),
                                ("inter-latin-600", "Inter", 600)]:
        data = base64.b64encode((ASSETS / f"{nom}.woff2").read_bytes()).decode()
        css += (f"@font-face{{font-family:'{famille}';font-weight:{poids};"
                f"src:url(data:font/woff2;base64,{data}) format('woff2')}}")
    st.html(f"<style>{css}</style>")

    pio.templates["modapulse"] = go.layout.Template(layout=dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=COULEURS,
        font=dict(family="Inter, sans-serif", color="#C4C9EE"),
        title=dict(font=dict(family="Space Grotesk, sans-serif", size=17, color="#ECEEFF")),
        xaxis=dict(gridcolor="#1E2350", zeroline=False),
        yaxis=dict(gridcolor="#1E2350", zeroline=False),
        hoverlabel=dict(bgcolor="#141842", bordercolor="#7C6CFF"),
        margin=dict(l=60, r=20, t=60, b=50), separators=", "))
    pio.templates.default = "modapulse"


def graphique(fig):
    with st.container(border=True):
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def entete(titre, texte):
    st.title(titre)
    st.html(f'<p class="chapeau">{texte}</p>')


def cartes(elements):
    """Liste de (libellé, valeur, précision facultative)."""
    blocs = "".join(
        f'<div class="kpi"><span>{html.escape(l)}</span><strong>{html.escape(str(v))}</strong>'
        f'<small>{html.escape(p)}</small></div>' for l, v, p in elements)
    st.html(f'<div class="grille">{blocs}</div>')


def courbe_pouls(serie):
    """Courbe SVG des ventes mensuelles réelles, signature de l'accueil."""
    v = serie.to_numpy(dtype=float)
    etendue = (v.max() - v.min()) or 1
    n = max(len(v) - 1, 1)
    pts = [(30 + i * 1140 / n, 140 - (x - v.min()) / etendue * 110) for i, x in enumerate(v)]
    ligne = " ".join(f"{x:.0f},{y:.0f}" for x, y in pts)
    points = "".join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="5" fill="#3DE0E8"/>' for x, y in pts)
    abreges = {"juin": "Juin", "juillet": "Juil", "août": "Août"}
    noms = "".join(f'<text x="{x:.0f}" y="172" text-anchor="middle">'
                   f'{html.escape(abreges.get(str(m).lower(), str(m)[:3]))}</text>'
                   for (x, _), m in zip(pts, serie.index))
    # st.html retire les balises SVG : la courbe est donc intégrée comme image
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 184">
      <style>text{{font:18px sans-serif;fill:#8389B8}}
      polyline{{stroke-dasharray:1;animation:t 1.8s ease-out}}
      @keyframes t{{from{{stroke-dashoffset:1}}to{{stroke-dashoffset:0}}}}
      @media (prefers-reduced-motion:reduce){{polyline{{animation:none}}}}</style>
      <defs><linearGradient id="g" x1="0" x2="1200" y1="0" y2="0" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#7C6CFF"/><stop offset="1" stop-color="#3DE0E8"/></linearGradient></defs>
      <polyline pathLength="1" points="{ligne}" fill="none" stroke="url(#g)" stroke-width="4"
       stroke-linejoin="round"/>{points}{noms}</svg>"""
    data = base64.b64encode(svg.encode("utf-8")).decode()
    return (f'<img alt="Évolution mensuelle des ventes" '
            f'src="data:image/svg+xml;base64,{data}">')


def par_mois(d):
    serie = d.groupby("Mois")[TOTAL].sum()
    return serie.reindex(trier_mois(serie.index))


def meilleur(d, col):
    serie = d[d[col] != "Inconnu"].groupby(col)[TOTAL].sum()
    if serie.empty:
        return "Non renseigné", ""
    return serie.idxmax(), euros(serie.max())


# ---------- Pages ----------
def accueil():
    st.html('<div class="hero"><div class="texte"><h1>Le pouls de vos ventes de mode</h1>'
            "<p>ModaPulse explore les ventes, montre comment elles varient selon le produit, "
            "la région, le vendeur et le mois, puis estime le montant d'une vente.</p></div>"
            f"{courbe_pouls(par_mois(df))}</div>")
    cartes([("Chiffre d'affaires", euros(df[TOTAL].sum()), f"{len(df)} ventes"),
            ("Produit en tête", *meilleur(df, "Produit")),
            ("Région en tête", *meilleur(df, "Région")),
            ("Meilleur vendeur", *meilleur(df, "Vendeur"))])
    for colonne, cible, libelle, icone in zip(
            st.columns(4), PAGES[1:],
            ["Voir les statistiques", "Explorer les graphiques", "Estimer une vente",
             "Évaluer le modèle"],
            [":material/table_chart:", ":material/monitoring:", ":material/bolt:",
             ":material/speed:"]):
        colonne.page_link(cible, label=libelle, icon=icone, width="stretch")
    st.subheader("Les données")
    st.write(f"{len(df)} ventes et {len(COLONNES)} informations par vente : mois, produit, "
             "région, vendeur, quantité, prix unitaire et total.")
    st.dataframe(df.head(10), hide_index=True)


def statistiques():
    entete("Statistiques", "Les indicateurs clés, recalculés selon vos filtres.")
    d = filtrer(df)
    cartes([("Chiffre d'affaires", euros(d[TOTAL].sum()), ""),
            ("Nombre de ventes", len(d), ""),
            ("Vente moyenne", euros(d[TOTAL].mean()), ""),
            ("Vente médiane", euros(d[TOTAL].median()), "")])
    st.subheader("Statistiques descriptives")
    st.dataframe(d[[QTE, PRIX, TOTAL]].agg(["mean", "median", "std", "min", "max"]).round(2)
                 .rename(index={"mean": "Moyenne", "median": "Médiane", "std": "Écart-type",
                                "min": "Minimum", "max": "Maximum"}))
    st.subheader("Ventes par catégorie")
    axe = st.selectbox("Regrouper par", ["Produit", "Région", "Vendeur", "Mois"])
    tableau = d.groupby(axe)[TOTAL].agg(["sum", "mean", "count"]).round(2)
    if axe == "Mois":
        tableau = tableau.reindex(trier_mois(tableau.index))
    else:
        tableau = tableau.sort_values("sum", ascending=False)
    tableau.columns = ["Total (€)", "Moyenne (€)", "Ventes"]
    st.dataframe(tableau, column_config={"Total (€)": st.column_config.ProgressColumn(
        "Total (€)", format="%.0f", min_value=0, max_value=float(tableau["Total (€)"].max()))})


def visualisations():
    entete("Visualisations", "Survolez un graphique pour lire les valeurs.")
    d = filtrer(df)
    evolution, comparaison, distribution, correlation = st.tabs(
        ["Évolution", "Comparaisons", "Distributions", "Corrélations"])
    with evolution:
        fig = px.area(par_mois(d).reset_index(), x="Mois", y=TOTAL, markers=True,
                      title="Ventes par mois")
        fig.update_traces(line=dict(color="#3DE0E8", width=3), fillcolor="rgba(124,108,255,.22)")
        fig.update_xaxes(range=[-.4, d["Mois"].nunique() - .6])
        graphique(fig)
    with comparaison:
        axe = st.segmented_control("Comparer par", ["Produit", "Région", "Vendeur"],
                                   default="Produit", key="axe_barres") or "Produit"
        total = d.groupby(axe, as_index=False)[TOTAL].sum().sort_values(TOTAL, ascending=False)
        graphique(px.bar(total, x=axe, y=TOTAL, color=axe,
                         title=f"Total des ventes par {axe.lower()}").update_layout(showlegend=False))
    with distribution:
        axe_b = st.segmented_control("Dispersion par", ["Produit", "Région", "Vendeur"],
                                     default="Produit", key="axe_boites") or "Produit"
        g, dr = st.columns(2)
        with g:
            graphique(px.histogram(d, x=TOTAL, nbins=30, title="Répartition des montants")
                      .update_layout(bargap=.08, yaxis_title="Ventes"))
        with dr:
            graphique(px.box(d, x=axe_b, y=TOTAL, color=axe_b,
                             title=f"Montants par {axe_b.lower()}").update_layout(showlegend=False))
    with correlation:
        graphique(px.imshow(d[[QTE, PRIX, TOTAL]].corr(), text_auto=".2f", zmin=-1, zmax=1,
                            color_continuous_scale=["#FF7A9C", "#111433", "#3DE0E8"],
                            title="Corrélations entre les variables numériques"))


def prediction():
    entete("Prédiction", "Décrivez une vente pour obtenir une estimation de son montant.")
    gauche, droite = st.columns([1, 1.1], gap="large")
    with gauche, st.form("formulaire"):
        saisie = {}
        for col in ENTREES:
            valeurs = df.loc[df[col] != "Inconnu", col].dropna().unique()
            options = trier_mois(valeurs) if col == "Mois" else sorted(valeurs, key=str)
            saisie[col] = st.selectbox(col, options)
        envoye = st.form_submit_button("Prédire le montant")
    with droite:
        if not envoye:
            st.html('<div class="resultat attente"><p>Choisissez le mois, le produit, la région '
                    "et le vendeur, puis lancez la prédiction.</p></div>")
            return
        entree = pd.DataFrame([saisie])[ENTREES]
        if modele_demo:
            entree = entree.astype(str)
        try:
            resultat = float(modele.predict(entree)[0])
        except Exception as e:
            st.error(f"Le modèle n'accepte pas ces entrées : {e}")
            return
        marge = (f"Erreur moyenne du modèle : {euros(metriques['MAE'])}." if metriques else "")
        resume = html.escape(", ".join(str(v) for v in saisie.values()))
        st.html(f'<div class="resultat"><p>Montant estimé</p><strong>{euros(resultat)}</strong>'
                f"<p>{resume}</p><p>{marge}</p></div>")


def performance():
    entete("Performance du modèle", "Ces mesures comparent les montants prédits aux montants réels.")
    if not metriques:
        st.info("Ajoutez models/metriques.json pour afficher les métriques.")
        return
    cartes([("RMSE", euros(metriques["RMSE"]), "Pénalise les grandes erreurs"),
            ("MAE", euros(metriques["MAE"]), "Erreur moyenne par vente"),
            ("R²", f"{metriques['R2']:.3f}".replace(".", ","), "1 = prédiction parfaite")])
    if metriques["R2"] < 0.3:
        st.warning("R² faible : le mois, le produit, la région et le vendeur "
                   "expliquent peu le montant des ventes. À lire comme une indication.")
    if preds is None:
        return
    g, dr = st.columns(2)
    with g:
        fig = px.scatter(preds, x="reel", y="predit", title="Réel et prédit (jeu de test)",
                         labels={"reel": "Réel (€)", "predit": "Prédit (€)"})
        bornes = [preds[["reel", "predit"]].min().min(), preds[["reel", "predit"]].max().max()]
        fig.add_shape(type="line", x0=bornes[0], y0=bornes[0], x1=bornes[1], y1=bornes[1],
                      line=dict(dash="dash", color="#3DE0E8"))
        graphique(fig)
    with dr:
        graphique(px.histogram(preds.assign(erreur=preds["reel"] - preds["predit"]), x="erreur",
                               title="Répartition des erreurs", labels={"erreur": "Erreur (€)"})
                  .update_layout(bargap=.08, yaxis_title="Ventes"))


# ---------- Application ----------
st.set_page_config(page_title="ModaPulse", page_icon=str(ASSETS / "icone.svg"), layout="wide")
style()
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icone.svg"), size="large")
df, donnees_sont_demo = charger_donnees()
modele, metriques, preds, modele_demo = charger_modele(df)

PAGES = [
    st.Page(accueil, title="Accueil", icon=":material/home:", default=True),
    st.Page(statistiques, title="Statistiques", icon=":material/table_chart:"),
    st.Page(visualisations, title="Visualisations", icon=":material/monitoring:"),
    st.Page(prediction, title="Prédiction", icon=":material/bolt:"),
    st.Page(performance, title="Performance du modèle", icon=":material/speed:"),
]
page = st.navigation(PAGES)
if donnees_sont_demo:
    st.warning("Mode démonstration : données fictives (data/ventes_clean.csv absent).")
elif modele_demo:
    st.sidebar.caption("Modèle provisoire en attendant models/modele.joblib.")
page.run()
