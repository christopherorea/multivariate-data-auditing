"""Ejercicios 1, 2 y 3 de Análisis Multivariante sobre el portafolio de GitHub."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
ENRICHED_PATH = BASE_DIR / "repos_enriched.json"
AI_DESC_PATH = BASE_DIR / "ai_descriptions.json"


def section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def load_portfolio() -> pd.DataFrame:
    raw = json.loads(ENRICHED_PATH.read_text(encoding="utf-8"))
    ai_desc = json.loads(AI_DESC_PATH.read_text(encoding="utf-8")) if AI_DESC_PATH.exists() else {}

    rows = []
    for r in raw:
        readme = r.get("readme_snippet") or ""
        top_files = r.get("top_files") or []
        topics = r.get("topics") or []
        user_desc = (r.get("user_description") or "").strip()
        rows.append(
            {
                "name": r["name"],
                "visibility": r["visibility"],
                "is_public": int(r["visibility"] == "public"),
                "is_fork": int(bool(r.get("is_fork"))),
                "language": r.get("language") or "Sin lenguaje",
                "has_pages": int(bool(r.get("has_pages"))),
                "has_user_desc": int(len(user_desc) > 0),
                "has_readme": int(len(readme.strip()) > 0),
                "readme_len": len(readme),
                "n_top_files": len(top_files),
                "n_topics": len(topics),
                "has_docker": int(any("docker" in f.lower() for f in top_files)),
                "created_at": pd.to_datetime(r.get("created_at")),
                "updated_at": pd.to_datetime(r.get("updated_at")),
                "text_blob": f"{r['name']} {user_desc} {ai_desc.get(r['name'], '')} {' '.join(topics)} {readme[:500]}",
            }
        )
    df = pd.DataFrame(rows)
    ref_date = df["updated_at"].max()
    df["created_year"] = df["created_at"].dt.year
    df["age_days"] = (ref_date - df["created_at"]).dt.days
    df["days_since_update"] = (ref_date - df["updated_at"]).dt.days
    return df


def main() -> None:
    df = load_portfolio()
    print(f"Total repositorios cargados: {len(df)}")

    # =========================================================================
    section("EJERCICIO 1A: CHI-CUADRADO EN CONTEOS (LENGUAJE VS GITHUB PAGES Y VISIBILIDAD)")
    # Agrupar lenguajes en familias para cumplir frecuencias esperadas
    web_langs = {"JavaScript", "HTML", "TypeScript", "CSS"}
    df["lang_group"] = np.where(
        df["language"].isin(web_langs),
        "Web/Frontend",
        np.where(df["language"].isin({"Python", "Jupyter Notebook"}), "Python/DS", "Otros"),
    )
    ct_pages = pd.crosstab(df["lang_group"], df["has_pages"])
    chi2_p, p_p, dof_p, _ = stats.chi2_contingency(ct_pages)
    print("Tabla Grupo de Lenguaje vs has_pages (0=No, 1=Sí):")
    print(ct_pages)
    print(f"Chi2 = {chi2_p:.3f}, dof = {dof_p}, p = {p_p:.4e}")

    ct_vis = pd.crosstab(df["lang_group"], df["visibility"])
    chi2_v, p_v, dof_v, _ = stats.chi2_contingency(ct_vis)
    print("\nTabla Grupo de Lenguaje vs Visibilidad:")
    print(ct_vis)
    print(f"Chi2 = {chi2_v:.3f}, dof = {dof_v}, p = {p_v:.4e}")

    # =========================================================================
    section("EJERCICIO 1B: PCA + K-MEANS (ARQUETIPOS DE PROYECTOS)")
    pca_cols = ["is_public", "has_pages", "has_user_desc", "readme_len", "n_top_files", "n_topics", "has_docker", "age_days"]
    X_scaled = StandardScaler().fit_transform(df[pca_cols])
    pca = PCA(n_components=4)
    pcs = pca.fit_transform(X_scaled)
    print("Varianza explicada por PC1-PC4 (%):", (pca.explained_variance_ratio_ * 100).round(2))
    print("Varianza acumulada (%):", (np.cumsum(pca.explained_variance_ratio_) * 100).round(2))
    loadings = pd.DataFrame(pca.components_.T, index=pca_cols, columns=["PC1", "PC2", "PC3", "PC4"]).round(3)
    print("\nCargas PCA:")
    print(loadings)

    # Elegir k por silhouette
    best_k, best_sil = 3, -1.0
    for k in [3, 4, 5]:
        km = KMeans(n_clusters=k, random_state=42, n_init=20).fit(X_scaled)
        sil = silhouette_score(X_scaled, km.labels_)
        print(f"k={k} -> silhouette={sil:.3f}")
        if sil > best_sil:
            best_k, best_sil = k, sil

    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=20).fit(X_scaled)
    df["cluster_meta"] = km_final.labels_
    print(f"\nPerfiles de los {best_k} clusters (promedios):")
    print(df.groupby("cluster_meta")[pca_cols + ["created_year"]].mean().round(2))
    print("Conteo por cluster y grupo de lenguaje:")
    print(pd.crosstab(df["cluster_meta"], df["lang_group"]))

    # =========================================================================
    section("EJERCICIO 1C: REGRESIÓN LOGÍSTICA MULTIVARIANTE PARA PREDECIR has_pages")
    # Nota: todos los has_pages==1 son public, así que predecimos sobre todos con lang_group + readme_len + age_days + has_user_desc
    logit_cols = ["lang_group", "readme_len", "n_top_files", "age_days", "has_user_desc"]
    df_pub = df[df["is_public"] == 1].copy()
    print(f"Repos públicos: {len(df_pub)} (con Pages: {df_pub['has_pages'].sum()})")
    X_log = pd.get_dummies(df_pub[logit_cols], drop_first=True, dtype=float)
    y_log = df_pub["has_pages"]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs = cross_val_score(clf, X_log, y_log, cv=cv, scoring="roc_auc")
    print(f"ROC-AUC CV (5-fold) prediciendo has_pages en repos públicos: {aucs.mean():.3f} ± {aucs.std():.3f}")

    clf.fit(X_log, y_log)
    coefs = pd.Series(clf.named_steps["logisticregression"].coef_[0], index=X_log.columns).sort_values(ascending=False)
    print("Coeficientes estandarizados (log-odds) para has_pages:")
    print(coefs.round(3))

    # =========================================================================
    section("EJERCICIO 2: EVOLUCIÓN TEMPORAL DEL STACK Y DOCUMENTACIÓN (2018-2026)")
    df["era"] = pd.cut(
        df["created_year"],
        bins=[2017, 2021, 2023, 2027],
        labels=["1_Inicial (2018-2021)", "2_Intermedia (2022-2023)", "3_Reciente (2024-2026)"],
    )
    print("Distribución de lenguajes por etapa:")
    print(pd.crosstab(df["era"], df["lang_group"]))
    print("\nMétricas promedio por etapa:")
    print(
        df.groupby("era", observed=False)[["readme_len", "has_readme", "has_user_desc", "has_docker", "has_pages", "n_top_files"]]
        .mean()
        .round(2)
    )
    groups_r = [g["readme_len"].values for _, g in df.groupby("era", observed=False)]
    kw_r, p_r = stats.kruskal(*groups_r)
    print(f"Kruskal-Wallis longitud de README entre etapas: H={kw_r:.3f}, p={p_r:.4e}")

    # =========================================================================
    section("EJERCICIO 3: NLP MULTIVARIANTE (TF-IDF + SVD + K-MEANS SOBRE TEXTOS)")
    vec = TfidfVectorizer(max_features=400, stop_words=None, ngram_range=(1, 2), min_df=2)
    tfidf = vec.fit_transform(df["text_blob"])
    svd = TruncatedSVD(n_components=10, random_state=42)
    X_nlp = svd.fit_transform(tfidf)
    print("Varianza explicada por 10 componentes SVD (%):", round(svd.explained_variance_ratio_.sum() * 100, 2))

    km_nlp = KMeans(n_clusters=4, random_state=42, n_init=20).fit(X_nlp)
    df["cluster_nlp"] = km_nlp.labels_
    terms = np.array(vec.get_feature_names_out())
    for c in range(4):
        idx = np.where(df["cluster_nlp"] == c)[0]
        mean_tfidf = np.asarray(tfidf[idx].mean(axis=0)).ravel()
        top_terms = terms[np.argsort(mean_tfidf)[-8:][::-1]]
        sample_repos = df.iloc[idx]["name"].head(5).tolist()
        print(f"Cluster NLP {c} (n={len(idx)}): términos={list(top_terms)} | ejemplos={sample_repos}")


if __name__ == "__main__":
    main()
