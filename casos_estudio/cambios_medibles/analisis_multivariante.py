"""Caso de Estudio: Análisis Multivariante del IGAE México (1993-2023) y Choque COVID."""

from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datos"

MONTH_MAP = {
    "Enero": 1, "Febrero": 2, "Marzo": 3, "Abril": 4, "Mayo": 5, "Junio": 6,
    "Julio": 7, "Agosto": 8, "Septiembre": 9, "Octubre": 10, "Noviembre": 11, "Diciembre": 12,
}

SUBSECTOR_SHORT = {
    "Actividades primarias": "Primarias",
    "21 - Minería": "21_Mineria",
    "22 - Generación, transmisión y distribución de energía eléctrica, suministro de agua y de gas por ductos al consumidor final": "22_Energia_Agua",
    "23 - Construcción": "23_Construccion",
    "31-33 - Industrias manufactureras": "31-33_Manufacturas",
    "43 - Comercio al por mayor": "43_Comercio_Mayor",
    "46 - Comercio al por menor": "46_Comercio_Menor",
    "48-49-51 - Transportes, correos y almacenamiento. Información en medios masivos": "48-51_Transp_Medios",
    "52-53 - Servicios financieros y de seguros. Servicios inmobiliarios y de alquiler de bienes muebles e intangibles": "52-53_Financ_Inmob",
    "54-55-56 - Servicios profesionales, científicos y técnicos. Corporativos. Servicios de apoyo a los negocios y manejo de residuos y desechos, y servicios de remediación": "54-56_Serv_Prof",
    "61-62 - Servicios educativos. Servicios de salud y de asistencia social": "61-62_Educ_Salud",
    "71-81 - Servicios de esparcimiento culturales y deportivos, y otros servicios recreativos. Otros servicios excepto actividades gubernamentales": "71-81_Esparcimiento",
    "72 - Servicios de alojamiento temporal y de preparación de alimentos y bebidas": "72_Alojam_Alimentos",
    "93 - Actividades legislativas, gubernamentales, de impartición de justicia y de organismos internacionales y extraterritoriales": "93_Gobierno",
}


def parse_igae(xlsx_path: Path) -> pd.DataFrame:
    raw = pd.read_excel(xlsx_path, sheet_name="Tabulado", header=None)
    years = raw.iloc[4, 1:].ffill()
    months = raw.iloc[5, 1:]

    dates = []
    valid_cols = []
    for col_idx, (yr, mo) in zip(range(1, raw.shape[1]), zip(years, months)):
        mo_clean = re.sub(r"[PR]+$", "", str(mo).strip())
        yr_clean = re.sub(r"[^0-9]", "", str(yr))
        if mo_clean in MONTH_MAP and yr_clean:
            dates.append(pd.Timestamp(year=int(yr_clean), month=MONTH_MAP[mo_clean], day=1))
            valid_cols.append(col_idx)

    # Extraer filas 6..22 (conceptos)
    sub = raw.iloc[6:23, [0] + valid_cols].copy()
    sub[0] = sub[0].astype(str).str.strip()
    sub = sub.set_index(0).T
    sub.index = pd.DatetimeIndex(dates, name="Fecha")
    for c in sub.columns:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    return sub.dropna(how="all")


def section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    idx_df = parse_igae(DATA_DIR / "IGAE_1.xlsx")
    yoy_df = parse_igae(DATA_DIR / "IGAE_2.xlsx")

    # Renombrar subsectores a nombres cortos
    sub_cols = [c for c in yoy_df.columns if c in SUBSECTOR_SHORT]
    yoy_sub = yoy_df[sub_cols].rename(columns=SUBSECTOR_SHORT).dropna()
    yoy_total = yoy_df["Total"].loc[yoy_sub.index]

    section("1. COBERTURA TEMPORAL REAL (IGAE_1 E IGAE_2)")
    print(f"IGAE_1 (Índice 2013=100): {idx_df.index.min().strftime('%Y-%m')} -> {idx_df.index.max().strftime('%Y-%m')} ({len(idx_df)} meses)")
    print(f"IGAE_2 (Var % anual):    {yoy_sub.index.min().strftime('%Y-%m')} -> {yoy_sub.index.max().strftime('%Y-%m')} ({len(yoy_sub)} meses)")

    section("2. IMPACTO POR SUBSECTOR: PRE-COVID (2015-19) VS COVID (2020) VS RECUPERACIÓN (2021-23)")
    pre = yoy_sub.loc["2015-01":"2019-12"]
    cov = yoy_sub.loc["2020-01":"2020-12"]
    rec = yoy_sub.loc["2021-01":"2023-05"]

    rows = []
    for col in yoy_sub.columns:
        _, p_mw = stats.mannwhitneyu(pre[col], cov[col])
        rows.append(
            {
                "Subsector": col,
                "Pre_mean_%": pre[col].mean(),
                "COVID2020_mean_%": cov[col].mean(),
                "COVID2020_min_%": cov[col].min(),
                "Recup21_23_mean_%": rec[col].mean(),
                "Caida_2020_vs_Pre": cov[col].mean() - pre[col].mean(),
                "p_Pre_vs_2020": p_mw,
            }
        )
    imp_df = pd.DataFrame(rows).sort_values("Caida_2020_vs_Pre")
    print(imp_df.round(2).to_string(index=False))

    # Prueba global de Friedman entre 3 periodos sobre los 14 subsectores (promedios)
    fr_s, fr_p = stats.friedmanchisquare(imp_df["Pre_mean_%"], imp_df["COVID2020_mean_%"], imp_df["Recup21_23_mean_%"])
    print(f"\nFriedman entre etapas (14 subsectores): chi2={fr_s:.3f}, p={fr_p:.4e}")

    section("3. PCA + CLUSTERING DE LOS 14 SUBSECTORES (DINÁMICA 1994-2023)")
    # Transponer: cada fila es un subsector, cada columna un mes (estandarizado por subsector)
    X_sec = StandardScaler().fit_transform(yoy_sub.T)
    pca = PCA(n_components=3).fit(X_sec)
    print("Varianza explicada PC1-PC3 (%):", (pca.explained_variance_ratio_ * 100).round(2))
    km = KMeans(n_clusters=3, random_state=42, n_init=20).fit(X_sec)
    sec_profiles = pd.DataFrame(
        {
            "Subsector": yoy_sub.columns,
            "Cluster": km.labels_,
            "Volatilidad_std": yoy_sub.std().values,
            "Peor_mes_2020_%": cov.min().values,
            "Media_historica_%": yoy_sub.mean().values,
        }
    ).sort_values(["Cluster", "Peor_mes_2020_%"])
    print(sec_profiles.round(2).to_string(index=False))

    section("4. MODELO TEMPORAL SIN IDENTIDAD CONTABLE (PREDICCIÓN t+1 CON SPLIT TEMPORAL)")
    # Predecir Total_YoY(t+1) usando rezagos t y t-1 de los 14 subsectores (sin usar Total(t+1)!)
    X_lag1 = yoy_sub.shift(1).add_suffix("_lag1")
    X_lag2 = yoy_sub.shift(2).add_suffix("_lag2")
    df_ts = pd.concat([yoy_total.rename("Total_t"), X_lag1, X_lag2], axis=1).dropna()

    # Split temporal estricto (primeros 80% meses -> train, últimos 20% -> test, incluye 2017-2023)
    split = int(len(df_ts) * 0.8)
    X_tr, X_te = df_ts.iloc[:split].drop(columns=["Total_t"]), df_ts.iloc[split:].drop(columns=["Total_t"])
    y_tr, y_te = df_ts.iloc[:split]["Total_t"], df_ts.iloc[split:]["Total_t"]

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(X_tr, y_tr)
    pred_tr = ridge.predict(X_tr)
    pred_te = ridge.predict(X_te)
    print(f"Train ({df_ts.index[0].strftime('%Y-%m')} a {df_ts.index[split-1].strftime('%Y-%m')}, n={len(X_tr)}): R²={r2_score(y_tr, pred_tr):.4f}, RMSE={root_mean_squared_error(y_tr, pred_tr):.2f}")
    print(f"Test  ({df_ts.index[split].strftime('%Y-%m')} a {df_ts.index[-1].strftime('%Y-%m')}, n={len(X_te)}): R²={r2_score(y_te, pred_te):.4f}, RMSE={root_mean_squared_error(y_te, pred_te):.2f}")

    coefs = pd.Series(ridge.named_steps["ridge"].coef_, index=X_tr.columns).sort_values(key=abs, ascending=False)
    print("\nTop 8 indicadores adelantados (coeficientes estandarizados Ridge):")
    print(coefs.head(8).round(3))


if __name__ == "__main__":
    main()
