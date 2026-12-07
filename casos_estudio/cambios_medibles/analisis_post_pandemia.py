"""Análisis Post-Pandemia del IGAE México (2021-2023 vs nivel base 2019)."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))
from analisis_multivariante import DATA_DIR, SUBSECTOR_SHORT, parse_igae  # noqa: E402


def section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    idx_df = parse_igae(DATA_DIR / "IGAE_1.xlsx")
    sub_cols = [c for c in idx_df.columns if c in SUBSECTOR_SHORT]
    idx_sub = idx_df[sub_cols].rename(columns=SUBSECTOR_SHORT).dropna()
    idx_total = idx_df["Total"].loc[idx_sub.index]

    # Re-indexar cada subsector a base promedio 2019 = 100 para medir recuperación real
    base_2019 = idx_sub.loc["2019-01":"2019-12"].mean()
    rel = (idx_sub / base_2019) * 100.0
    rel_total = (idx_total / idx_total.loc["2019-01":"2019-12"].mean()) * 100.0

    section("1. RECUPERACIÓN REAL VS NIVEL 2019 (= 100) POR AÑO")
    annual_rel = rel.loc["2019-01":"2023-05"].groupby(rel.loc["2019-01":"2023-05"].index.year).mean().T
    annual_rel["Total_IGAE"] = np.nan
    tot_yr = rel_total.loc["2019-01":"2023-05"].groupby(rel_total.loc["2019-01":"2023-05"].index.year).mean()

    summary = pd.DataFrame(
        {
            "2019_base": annual_rel[2019],
            "2020_COVID": annual_rel[2020],
            "2021_rebote": annual_rel[2021],
            "2022_post": annual_rel[2022],
            "2023_ene_may": annual_rel[2023],
            "Cambio_2022_23_vs_2019_%": rel.loc["2022-01":"2023-05"].mean() - 100.0,
        }
    ).sort_values("Cambio_2022_23_vs_2019_%", ascending=False)
    print(summary.round(2).to_string())
    print("\nTotal IGAE (base 2019=100):", tot_yr.round(2).to_dict())

    # Prueba pareada 2019 vs 2022-2023 en los 14 subsectores
    pre_m = rel.loc["2019-01":"2019-12"].mean()
    post_m = rel.loc["2022-01":"2023-05"].mean()
    w_stat, w_p = stats.wilcoxon(pre_m, post_m)
    print(f"Wilcoxon 14 subsectores (2019 vs 2022-2023): W={w_stat:.1f}, p={w_p:.4f}")

    section("2. CLUSTERING DE TRAYECTORIAS POST-PANDEMIA (2020-01 A 2023-05, BASE 2019=100)")
    traj = rel.loc["2020-01":"2023-05"].T
    X_sc = StandardScaler().fit_transform(traj)
    pca = PCA(n_components=3).fit(X_sc)
    print("Varianza explicada PC1-PC3 (%):", (pca.explained_variance_ratio_ * 100).round(2))

    km = KMeans(n_clusters=4, random_state=42, n_init=20).fit(X_sc)
    cl_df = pd.DataFrame(
        {
            "Subsector": traj.index,
            "Cluster": km.labels_,
            "Min_2020": rel.loc["2020-01":"2020-12"].min().values,
            "Prom_2021": annual_rel[2021].values,
            "Prom_2022_23": rel.loc["2022-01":"2023-05"].mean().values,
        }
    ).sort_values(["Cluster", "Prom_2022_23"], ascending=[True, False])
    print(cl_df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
