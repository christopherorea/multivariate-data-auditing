"""Análisis multivariante robusto del portafolio de GitHub con commits, tamaño, lenguajes y CI."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
ENRICHED_PATH = BASE_DIR / "repos_enriched.json"
METRICS_PATH = BASE_DIR / "repos_metrics.json"


def section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    enr = pd.DataFrame(json.loads(ENRICHED_PATH.read_text(encoding="utf-8")))
    met = pd.DataFrame(json.loads(METRICS_PATH.read_text(encoding="utf-8")))
    df = enr.merge(met, on=["name", "full_name"], how="inner")

    df["created_at"] = pd.to_datetime(df["created_at"])
    df["updated_at"] = pd.to_datetime(df["updated_at"])
    df["created_year"] = df["created_at"].dt.year
    df["active_span_days"] = (df["updated_at"] - df["created_at"]).dt.days.clip(lower=0)
    df["is_public"] = (df["visibility"] == "public").astype(int)
    df["has_pages_int"] = df["has_pages"].astype(int)
    df["has_readme"] = df["readme_snippet"].fillna("").str.strip().ne("").astype(int)
    df["readme_len"] = df["readme_snippet"].fillna("").str.len()
    df["has_docker"] = df["top_files"].apply(lambda fs: int(any("docker" in f.lower() for f in (fs or []))))

    web_langs = {"JavaScript", "HTML", "TypeScript", "CSS"}
    df["lang_group"] = np.where(
        df["language"].isin(web_langs),
        "Web/Frontend",
        np.where(df["language"].isin({"Python", "Jupyter Notebook"}), "Python/DS", "Otros"),
    )
    df["era"] = pd.cut(
        df["created_year"],
        bins=[2017, 2021, 2023, 2027],
        labels=["1_Inicial_18_21", "2_Intermedia_22_23", "3_Reciente_24_26"],
    )

    section("1. RADIOGRAFÍA REAL DE INGENIERÍA (86 REPOS)")
    print(f"Total commits acumulados: {df['commit_count'].sum():,} | Mediana commits/repo: {df['commit_count'].median():.1f} | Max: {df['commit_count'].max()}")
    print(f"Repos con CI (.github/): {df['has_ci'].sum()} | Con Docker: {df['has_docker'].sum()} | Con manifest de paquetes: {df['has_pkg_manifest'].sum()}")
    print("\nTop 8 repos por número de commits:")
    print(df.nlargest(8, "commit_count")[["name", "visibility", "language", "commit_count", "active_span_days", "n_languages", "has_ci", "has_docker"]].to_string(index=False))

    section("2. PÚBLICOS VS PRIVADOS (¿DÓNDE ESTÁ EL TRABAJO PESADO?)")
    for col in ["commit_count", "size_kb", "code_bytes", "active_span_days", "n_languages", "readme_len"]:
        g_pub = df[df["is_public"] == 1][col]
        g_pri = df[df["is_public"] == 0][col]
        _, p = stats.mannwhitneyu(g_pub, g_pri)
        print(f"  {col:18s} -> Público (med={g_pub.median():8.1f}, mean={g_pub.mean():9.1f}) vs Privado (med={g_pri.median():8.1f}, mean={g_pri.mean():9.1f}) | p={p:.3e}")

    for flag in ["has_docker", "has_ci", "has_pkg_manifest", "has_readme"]:
        ct = pd.crosstab(df["is_public"], df[flag])
        _, p, _, _ = stats.chi2_contingency(ct)
        print(f"  Chi2 Público vs {flag:16s}: pub={df[df['is_public']==1][flag].mean()*100:4.1f}% vs pri={df[df['is_public']==0][flag].mean()*100:4.1f}% | p={p:.3e}")

    section("3. EVOLUCIÓN DE MADUREZ DE INGENIERÍA POR ETAPA (2018-2026)")
    print(
        df.groupby("era", observed=False)[
            ["commit_count", "n_languages", "active_span_days", "has_docker", "has_ci", "has_pkg_manifest"]
        ].agg({"commit_count": "median", "n_languages": "mean", "active_span_days": "median", "has_docker": "mean", "has_ci": "mean", "has_pkg_manifest": "mean"}).round(2)
    )
    for col in ["commit_count", "n_languages", "active_span_days"]:
        grps = [g[col].values for _, g in df.groupby("era", observed=False)]
        h, p = stats.kruskal(*grps)
        print(f"  Kruskal-Wallis {col:18s} entre etapas: H={h:.3f}, p={p:.3e}")

    section("4. OLS MULTIVARIANTE: ¿QUÉ EXPLICA EL ESFUERZO EN COMMITS (log1p(commit_count))?")
    mod = smf.ols(
        "np.log1p(commit_count) ~ np.log1p(active_span_days) + is_public + has_docker + has_ci + has_pages_int + n_languages + C(lang_group) + C(era)",
        data=df,
    ).fit(cov_type="HC3")
    print(f"OLS log1p(commit_count) (n={len(df)}): R²={mod.rsquared:.4f}, Adj R²={mod.rsquared_adj:.4f}, F-p={mod.f_pvalue:.3e}")
    for t in mod.params.index:
        print(f"  {t:38s}: coef={mod.params[t]:+6.3f}, p={mod.pvalues[t]:.3e}")

    section("5. PCA + CLUSTERING DE MADUREZ DE INGENIERÍA (86 REPOS)")
    feats = ["commit_count", "size_kb", "code_bytes", "active_span_days", "n_languages", "has_docker", "has_ci", "has_pages_int"]
    X_raw = df[feats].copy()
    for c in ["commit_count", "size_kb", "code_bytes", "active_span_days"]:
        X_raw[c] = np.log1p(X_raw[c])
    X_sc = StandardScaler().fit_transform(X_raw)
    pca = PCA(n_components=3).fit(X_sc)
    print("Varianza explicada PC1-PC3 (%):", (pca.explained_variance_ratio_ * 100).round(2))
    print(pd.DataFrame(pca.components_.T, index=feats, columns=["PC1", "PC2", "PC3"]).round(3))

    best_k, best_sil = 4, -1.0
    for k in [3, 4, 5]:
        km = KMeans(n_clusters=k, random_state=42, n_init=20).fit(X_sc)
        sil = silhouette_score(X_sc, km.labels_)
        print(f"  k={k} -> silhouette={sil:.3f}")
        if sil > best_sil:
            best_k, best_sil = k, sil

    km = KMeans(n_clusters=best_k, random_state=42, n_init=20).fit(X_sc)
    df["cluster"] = km.labels_
    print(f"\nArquetipos reales de ingeniería (k={best_k}, medianas / proporciones):")
    print(
        df.groupby("cluster")[["commit_count", "size_kb", "active_span_days", "n_languages", "has_docker", "has_ci", "has_pages_int", "is_public"]]
        .agg({"commit_count": "median", "size_kb": "median", "active_span_days": "median", "n_languages": "mean", "has_docker": "mean", "has_ci": "mean", "has_pages_int": "mean", "is_public": "mean"})
        .round(2)
    )
    for c in range(best_k):
        top = df[df["cluster"] == c].nlargest(4, "commit_count")["name"].tolist()
        print(f"  Cluster {c} (n={(df['cluster']==c).sum()}): {top}")


if __name__ == "__main__":
    main()
