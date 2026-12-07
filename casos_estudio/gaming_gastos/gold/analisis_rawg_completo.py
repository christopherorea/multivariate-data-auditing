"""Análisis multivariante completo sobre los 307 juegos enriquecidos con RAWG."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "silver" / "juegos_unificados_rawg.csv"


def section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    # Filtrar coincidencias razonables de RAWG
    df_r = df[df["match_sim"].fillna(0) >= 0.6].copy()

    section("1. COBERTURA Y GÉNEROS REALES EN TODO TU UNIVERSO (307 JUEGOS)")
    print(f"Total filas: {len(df)} | Con match RAWG >= 0.6: {len(df_r)} | Con Metacritic: {df_r['rawg_metacritic'].notna().sum()}")
    print("\nDistribución de género primario RAWG (top 10):")
    gen_all = df_r.groupby("rawg_primary_genre").agg(
        total=("Juego", "count"),
        en_mis_juegos=("En_Mis_Juegos", "sum"),
        con_logros=("Tiene_Logros_Xbox", "sum"),
        gasto_pedidos=("gasto_pedidos", "sum"),
        metacritic_med=("rawg_metacritic", "median"),
    ).sort_values("total", ascending=False)
    print(gen_all.head(10).round(1).to_string())

    # ¿Cambia el género entre lo que curas en Mis_juegos vs lo que dejas fuera?
    top6 = gen_all.head(6).index
    ct_gen = pd.crosstab(df_r[df_r["rawg_primary_genre"].isin(top6)]["En_Mis_Juegos"], df_r[df_r["rawg_primary_genre"].isin(top6)]["rawg_primary_genre"])
    chi2_g, p_g, dof_g, _ = stats.chi2_contingency(ct_gen)
    print(f"\nChi2 Género RAWG vs estar en Mis_juegos.csv: chi2={chi2_g:.3f}, dof={dof_g}, p={p_g:.4e}")

    section("2. TU CALIFICACIÓN VS METACRITIC Y RATING DE COMUNIDAD (RAWG)")
    rated = df_r[(df_r["Calificacion"] > 0) & (df_r["rawg_metacritic"].notna())].copy()
    print(f"Juegos con tu Calificacion (>0) y Metacritic: n = {len(rated)}")
    for col in ["rawg_metacritic", "rawg_rating", "Completado_Pct", "Duracion_Hrs", "Costo", "rawg_year"]:
        sub = rated[[col, "Calificacion"]].dropna()
        r_s, p_s = stats.spearmanr(sub[col], sub["Calificacion"])
        print(f"  Spearman {col:16s} vs Calificacion: rho={r_s:+.4f}, p={p_s:.3e}")

    rated["es_pagado"] = (rated["Costo"].fillna(0) > 0).astype(int)
    rated_m = rated[rated["Consola"].isin(["Xbox", "Switch"])].dropna(subset=["Completado_Pct", "Duracion_Hrs", "rawg_metacritic", "rawg_year"]).copy()
    mod_cal = smf.ols(
        "Calificacion ~ Completado_Pct + np.log1p(Duracion_Hrs) + rawg_metacritic + es_pagado + C(Consola)",
        data=rated_m,
    ).fit(cov_type="HC3")
    print(f"\nOLS Calificacion (n={len(rated_m)}, R²={mod_cal.rsquared:.4f}, Adj R²={mod_cal.rsquared_adj:.4f}, F-p={mod_cal.f_pvalue:.3e}):")
    for t in mod_cal.params.index:
        print(f"  {t:30s}: coef={mod_cal.params[t]:+6.4f}, p={mod_cal.pvalues[t]:.3e}")

    section("3. ¿METACRITIC O AÑO DE LANZAMIENTO EXPLICAN SI TERMINAS UN JUEGO?")
    mj_r = df_r[df_r["En_Mis_Juegos"] & df_r["rawg_metacritic"].notna()].copy()
    mj_r["es_terminado"] = (mj_r["Estatus"] == "Terminado").astype(int)
    mj_r["es_pagado"] = (mj_r["Costo"] > 0).astype(int)
    t_term = mj_r[mj_r["es_terminado"] == 1]["rawg_metacritic"]
    t_pend = mj_r[mj_r["es_terminado"] == 0]["rawg_metacritic"]
    u_m, p_um = stats.mannwhitneyu(t_term, t_pend)
    print(f"Metacritic -> Terminados (n={len(t_term)}, med={t_term.median():.1f}) vs Pendientes (n={len(t_pend)}, med={t_pend.median():.1f}): p={p_um:.4e}")

    logit_m = smf.logit(
        "es_terminado ~ es_pagado + np.log1p(Duracion_Hrs) + rawg_metacritic + rawg_year",
        data=mj_r.dropna(subset=["Duracion_Hrs", "rawg_year"]),
    ).fit(disp=False)
    print(f"Logit es_terminado (n={int(logit_m.nobs)}, Pseudo-R²={logit_m.prsquared:.4f}, LLR-p={logit_m.llr_pvalue:.3e}):")
    for t in logit_m.params.index:
        print(f"  {t:30s}: coef={logit_m.params[t]:+6.4f}, p={logit_m.pvalues[t]:.3e}")

    section("4. TELEMETRÍA XBOX VS METACRITIC Y AÑO DE LANZAMIENTO")
    xbox_r = df_r[df_r["Tiene_Logros_Xbox"] & df_r["rawg_metacritic"].notna()].copy()
    print(f"Juegos Xbox con logros y Metacritic: n = {len(xbox_r)}")
    for col in ["n_logros", "gamerscore", "taratio_max", "active_days"]:
        r_s, p_s = stats.spearmanr(xbox_r["rawg_metacritic"], xbox_r[col])
        print(f"  Spearman Metacritic vs {col:12s}: rho={r_s:+.4f}, p={p_s:.3e}")

    section("5. TOP TAGS EN TUS JUEGOS TERMINADOS VS PENDIENTES")
    for label, subset in [
        ("Terminados", df_r[df_r["Estatus"] == "Terminado"]),
        ("Pendientes", df_r[df_r["Estatus"] == "Pendiente"]),
    ]:
        cnt: Counter[str] = Counter()
        for row in subset["rawg_tags"].dropna():
            for tag in [x.strip() for x in row.split(",") if x.strip()]:
                cnt[tag] += 1
        print(f"{label} (n={len(subset)}): {cnt.most_common(12)}")


if __name__ == "__main__":
    main()
