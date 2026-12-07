"""Caso de Estudio: Análisis Multivariante del Backlog de Videojuegos (Mis_juegos.csv)."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent / "bronze"
GAMES_PATH = BASE_DIR / "Mis_juegos.csv"
ORDERS_PATH = BASE_DIR / "pedidos.csv"


def section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    df = pd.read_csv(GAMES_PATH)
    ped = pd.read_csv(ORDERS_PATH)

    section("1. ESTRUCTURA, ESCALAS Y VALORES EN CERO")
    print(f"Total juegos: {len(df)}")
    print("Consolas:", df["Consola"].value_counts().to_dict())
    print("Propietario:", df["Propietario"].value_counts().to_dict())
    print("Estatus:", df["Estatus"].value_counts().to_dict())
    print("Planes:", df["Planes"].value_counts().to_dict())
    print("\nCategorías:")
    print(df["Categoria_Humor"].value_counts())

    print("\n¿Qué significa Calificacion == 0?")
    print(pd.crosstab(df["Estatus"], df["Calificacion"]))
    print(f"Calificacion == 0: {(df['Calificacion'] == 0).sum()} juegos | > 0: {(df['Calificacion'] > 0).sum()} juegos")
    print(f"Costo == 0 (gratis/prestado/GP): {(df['Costo'] == 0).sum()} | Costo > 0: {(df['Costo'] > 0).sum()}")
    print(f"Duracion_Hrs == 0: {(df['Duracion_Hrs'] == 0).sum()}")

    df["es_pagado"] = (df["Costo"] > 0).astype(int)
    df["es_terminado"] = (df["Estatus"] == "Terminado").astype(int)
    df["es_chris"] = (df["Propietario"] == "Chris").astype(int)

    section("2. ANÁLISIS POR CONSOLA Y PROPIETARIO")
    print(
        df.groupby("Consola").agg(
            n=("ID_Juego", "count"),
            pct_terminado=("es_terminado", lambda s: s.mean() * 100),
            completado_medio=("Completado_Pct", lambda s: s.mean() * 100),
            duracion_med=("Duracion_Hrs", "median"),
            costo_medio=("Costo", "mean"),
            costo_med=("Costo", "median"),
        ).round(2)
    )
    ct_cons = pd.crosstab(df["Consola"], df["Estatus"])
    # Filtrar consolas con al menos 5 juegos para Chi2 limpio
    main_cons = df["Consola"].value_counts()[df["Consola"].value_counts() >= 5].index
    ct_cons_m = pd.crosstab(df[df["Consola"].isin(main_cons)]["Consola"], df[df["Consola"].isin(main_cons)]["Estatus"])
    chi2_c, p_c, dof_c, _ = stats.chi2_contingency(ct_cons_m)
    print(f"\nChi2 Consola principal vs Estatus: chi2={chi2_c:.3f}, dof={dof_c}, p={p_c:.4e}")

    print("\nPor Propietario:")
    print(
        df.groupby("Propietario").agg(
            n=("ID_Juego", "count"),
            pct_terminado=("es_terminado", lambda s: s.mean() * 100),
            costo_medio=("Costo", "mean"),
            duracion_med=("Duracion_Hrs", "median"),
        ).round(2)
    )

    section("3. ¿QUÉ EXPLICA QUE TERMINES UN JUEGO? (ES_TERMINADO / COMPLETADO_PCT)")
    # Costo hundido: pagado vs gratis
    p_paid = df[df["es_pagado"] == 1]["Completado_Pct"]
    p_free = df[df["es_pagado"] == 0]["Completado_Pct"]
    u_pf, p_upf = stats.mannwhitneyu(p_paid, p_free)
    print(
        f"Completado_Pct -> Pagados (n={len(p_paid)}, mean={p_paid.mean()*100:.1f}%, med={p_paid.median()*100:.1f}%) "
        f"vs Gratis (n={len(p_free)}, mean={p_free.mean()*100:.1f}%, med={p_free.median()*100:.1f}%): U={u_pf:.1f}, p={p_upf:.4e}"
    )

    # Duración vs Completado_Pct
    df_dur = df[df["Duracion_Hrs"] > 0]
    r_dc, p_dc = stats.spearmanr(df_dur["Duracion_Hrs"], df_dur["Completado_Pct"])
    print(f"Spearman Duracion_Hrs vs Completado_Pct (n={len(df_dur)}): rho={r_dc:.4f}, p={p_dc:.4e}")

    # Regresión Logística y OLS para es_terminado / Completado_Pct (sobre consolas principales)
    df_m = df[df["Consola"].isin(main_cons)].copy()
    df_m["log_dur"] = np.log1p(df_m["Duracion_Hrs"])
    df_m["log_costo"] = np.log1p(df_m["Costo"])
    logit_term = smf.logit(
        "es_terminado ~ C(Consola) + es_pagado + log_dur + es_chris + C(Categoria_Humor)",
        data=df_m,
    ).fit(disp=False)
    print(f"\nLogit es_terminado (n={len(df_m)}, Pseudo-R²={logit_term.prsquared:.4f}, LLR-p={logit_term.llr_pvalue:.3e}):")
    for t in logit_term.params.index:
        if "Categoria" not in t or logit_term.pvalues[t] < 0.1:
            print(f"  {t:48s}: coef={logit_term.params[t]:+6.3f}, p={logit_term.pvalues[t]:.3e}")

    section("4. ¿QUÉ EXPLICA TU CALIFICACIÓN? (SOLO JUEGOS CALIFICADOS > 0)")
    df_rated = df[df["Calificacion"] > 0].copy()
    print(f"Juegos calificados (Calificacion > 0): n = {len(df_rated)} (media={df_rated['Calificacion'].mean():.2f})")
    for col in ["Duracion_Hrs", "Completado_Pct", "Costo"]:
        r_s, p_s = stats.spearmanr(df_rated[col], df_rated["Calificacion"])
        print(f"  Spearman {col:15s} vs Calificacion: rho={r_s:+.4f}, p={p_s:.3e}")

    df_rm = df_rated[df_rated["Consola"].isin(main_cons)].copy()
    df_rm["log_dur"] = np.log1p(df_rm["Duracion_Hrs"])
    df_rm["es_pagado"] = (df_rm["Costo"] > 0).astype(int)
    ols_cal = smf.ols(
        "Calificacion ~ Completado_Pct + log_dur + es_pagado + C(Consola) + C(Categoria_Humor)",
        data=df_rm,
    ).fit(cov_type="HC3")
    print(f"\nOLS Calificacion (n={len(df_rm)}, R²={ols_cal.rsquared:.4f}, Adj R²={ols_cal.rsquared_adj:.4f}, F-p={ols_cal.f_pvalue:.3e}):")
    for t in ols_cal.params.index:
        if "Categoria" not in t or ols_cal.pvalues[t] < 0.1:
            print(f"  {t:48s}: coef={ols_cal.params[t]:+6.3f}, p={ols_cal.pvalues[t]:.3e}")

    section("5. VALOR POR HORA ($ MXN / HORA JUGADA) EN JUEGOS PAGADOS")
    df_val = df[(df["Costo"] > 0) & (df["Duracion_Hrs"] > 0)].copy()
    df_val["horas_jugadas"] = df_val["Duracion_Hrs"] * df_val["Completado_Pct"]
    df_val["costo_por_hora_total"] = df_val["Costo"] / df_val["Duracion_Hrs"]
    print(f"Juegos pagados con duración > 0: n = {len(df_val)}")
    print(
        df_val.groupby("Consola")[["Costo", "Duracion_Hrs", "horas_jugadas", "costo_por_hora_total"]]
        .median()
        .round(2)
    )

    section("6. PCA EN BACKLOG (DIMENSIONES LATENTES)")
    pca_cols = ["Duracion_Hrs", "Completado_Pct", "Restante_Hrs", "Costo", "Calificacion"]
    X_sc = StandardScaler().fit_transform(df[pca_cols])
    pca = PCA(n_components=3).fit(X_sc)
    print("Varianza explicada PC1-PC3 (%):", (pca.explained_variance_ratio_ * 100).round(2))
    print(pd.DataFrame(pca.components_.T, index=pca_cols, columns=["PC1", "PC2", "PC3"]).round(3))

    section("7. CRUCE CON PEDIDOS.CSV (TÍTULOS COINCIDENTES)")
    df["norm_name"] = df["Nombre"].astype(str).str.strip().str.lower()
    ped["norm_name"] = ped["Titulo"].astype(str).str.strip().str.lower()
    ped_agg = ped.groupby("norm_name", as_index=False).agg(
        Amount_sum=("Amount", "sum"),
        Fecha_max=("Fecha", "max"),
    )
    matched = df.merge(ped_agg, on="norm_name", how="inner")
    print(f"Coincidencias exactas por nombre normalizado: {len(matched)} juegos")
    if not matched.empty:
        print(
            matched[["Nombre", "Consola", "Costo", "Amount_sum", "Fecha_max", "Estatus", "Completado_Pct"]]
            .head(15)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
