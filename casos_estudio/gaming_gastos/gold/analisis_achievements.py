"""Caso de Estudio: Análisis Multivariante de Telemetría de Logros (achivements.csv) y cruce con Backlog/Compras."""

from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent / "bronze"
ACH_PATH = BASE_DIR / "achivements.csv"
GAMES_PATH = BASE_DIR / "Mis_juegos.csv"
ORDERS_PATH = BASE_DIR / "pedidos.csv"


def section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def norm_title(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"\(xbox one\)|\(xbox series x\|s\)|\(pc\)|xbox", "", s)
    s = re.sub(r"[®™:]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main() -> None:
    ach = pd.read_csv(ACH_PATH)
    ach = ach.drop(columns=[c for c in ach.columns if c.startswith("Unnamed")])
    ach["UnlockDate"] = pd.to_datetime(ach["UnlockDate"], utc=True)
    ach["UnlockLocal"] = ach["UnlockDate"].dt.tz_convert("America/Mexico_City")
    ach["year"] = ach["UnlockLocal"].dt.year
    ach["hour"] = ach["UnlockLocal"].dt.hour
    ach["is_weekend"] = (ach["UnlockLocal"].dt.dayofweek >= 5).astype(int)
    ach["has_dlc"] = ach["DLCName"].notna().astype(int)
    ach["norm_name"] = ach["GameName"].apply(norm_title)

    mj = pd.read_csv(GAMES_PATH)
    mj["norm_name"] = mj["Nombre"].apply(norm_title)

    ped = pd.read_csv(ORDERS_PATH)
    ped["norm_name"] = ped["Titulo"].apply(norm_title)
    ped_paid_titles = set(ped[ped["Amount"] > 0]["norm_name"])
    ped_all_titles = set(ped["norm_name"])

    section("1. TELEMETRÍA GENERAL DE LOGROS (1,651 LOGROS / 122 JUEGOS)")
    print(f"Rango de fechas (CDMX): {ach['UnlockLocal'].min()} -> {ach['UnlockLocal'].max()}")
    print(f"Gamerscore total: {ach['Gamerscore'].sum():,} | TAScore total: {ach['TAScore'].sum():,}")
    print(f"TARatio -> media: {ach['TARatio'].mean():.2f}, mediana: {ach['TARatio'].median():.2f}, max: {ach['TARatio'].max():.2f}")
    print(f"Logros de DLC: {ach['has_dlc'].sum()} ({ach['has_dlc'].mean()*100:.1f}%)")
    print("\nLogros por año:")
    print(
        ach.groupby("year").agg(
            n_logros=("AchievementName", "count"),
            n_juegos=("GameName", "nunique"),
            gamerscore=("Gamerscore", "sum"),
            taratio_mean=("TARatio", "mean"),
            taratio_med=("TARatio", "median"),
        ).round(2).to_string()
    )

    section("2. HÁBITOS DE JUEGO (HORA DEL DÍA Y FIN DE SEMANA)")
    print(f"Logros en fin de semana: {ach['is_weekend'].mean()*100:.1f}% (vs 28.6% esperado uniforme)")
    bins = [-1, 5, 11, 17, 23]
    labels = ["Madrugada (00-05)", "Mañana (06-11)", "Tarde (12-17)", "Noche (18-23)"]
    ach["franja"] = pd.cut(ach["hour"], bins=bins, labels=labels)
    print("\nDistribución por franja horaria:")
    print(ach.groupby("franja", observed=False).agg(n=("AchievementName", "count"), taratio_med=("TARatio", "median")).round(2))

    section("3. AGREGACIÓN A NIVEL JUEGO (122 JUEGOS) Y CRUCE CON BACKLOG/COMPRAS")
    g_ach = ach.groupby("GameName", as_index=False).agg(
        norm_name=("norm_name", "first"),
        n_logros=("AchievementName", "count"),
        gamerscore=("Gamerscore", "sum"),
        tascore=("TAScore", "sum"),
        taratio_mean=("TARatio", "mean"),
        taratio_max=("TARatio", "max"),
        first_unlock=("UnlockLocal", "min"),
        last_unlock=("UnlockLocal", "max"),
        active_days=("UnlockLocal", lambda s: s.dt.date.nunique()),
        n_dlc_logros=("has_dlc", "sum"),
    )
    g_ach["span_days"] = (g_ach["last_unlock"] - g_ach["first_unlock"]).dt.days + 1
    g_ach["en_mis_juegos"] = g_ach["norm_name"].isin(set(mj["norm_name"])).astype(int)
    g_ach["en_pedidos_pagados"] = g_ach["norm_name"].isin(ped_paid_titles).astype(int)
    g_ach["en_pedidos_total"] = g_ach["norm_name"].isin(ped_all_titles).astype(int)

    print(f"Juegos únicos en achievements: {len(g_ach)}")
    print(f"  En Mis_juegos.csv: {g_ach['en_mis_juegos'].sum()} ({g_ach['en_mis_juegos'].mean()*100:.1f}%)")
    print(f"  En pedidos.csv (pagados): {g_ach['en_pedidos_pagados'].sum()} | (cualquiera): {g_ach['en_pedidos_total'].sum()}")

    # Comparar juegos en Mis_juegos vs fuera de Mis_juegos
    in_mj = g_ach[g_ach["en_mis_juegos"] == 1]
    out_mj = g_ach[g_ach["en_mis_juegos"] == 0]
    u_io, p_io = stats.mannwhitneyu(in_mj["n_logros"], out_mj["n_logros"])
    print(
        f"\nLogros por juego -> En Mis_juegos (n={len(in_mj)}, med={in_mj['n_logros'].median():.1f}, mean={in_mj['n_logros'].mean():.1f}) "
        f"vs Fuera (n={len(out_mj)}, med={out_mj['n_logros'].median():.1f}, mean={out_mj['n_logros'].mean():.1f}): p={p_io:.4e}"
    )

    section("4. VALIDACIÓN OBJETIVA DEL BACKLOG (TELEMETRÍA VS AUTO-REPORTE)")
    # Merge con Mis_juegos (solo Xbox para comparación justa)
    mj_xbox = mj[mj["Consola"] == "Xbox"].copy()
    merged = mj_xbox.merge(g_ach, on="norm_name", how="inner")
    print(f"Juegos de Xbox en Mis_juegos con logros registrados: {len(merged)} de {len(mj_xbox)}")

    merged["es_pagado"] = (merged["Costo"] > 0).astype(int)
    merged["es_terminado"] = (merged["Estatus"] == "Terminado").astype(int)

    # ¿Los pagados tienen más logros, días activos y TARatio más difícil que los gratis?
    paid_m = merged[merged["es_pagado"] == 1]
    free_m = merged[merged["es_pagado"] == 0]
    for col in ["n_logros", "gamerscore", "active_days", "taratio_max"]:
        u_v, p_v = stats.mannwhitneyu(paid_m[col], free_m[col])
        print(
            f"  {col:12s} -> Pagados (n={len(paid_m)}, med={paid_m[col].median():.2f}) "
            f"vs Gratis (n={len(free_m)}, med={free_m[col].median():.2f}): p={p_v:.4e}"
        )

    # Correlación entre telemetría objetiva y auto-reporte
    print("\nCorrelaciones Spearman (telemetría objetiva vs Completado_Pct):")
    for col in ["n_logros", "gamerscore", "active_days", "taratio_max"]:
        r_s, p_s = stats.spearmanr(merged[col], merged["Completado_Pct"])
        print(f"  {col:12s} vs Completado_Pct: rho={r_s:+.4f}, p={p_s:.3e}")

    rated_m = merged[merged["Calificacion"] > 0].copy()
    print(f"\nOLS Calificacion (n={len(rated_m)}) combinando telemetría + backlog:")
    mod_cal = smf.ols(
        "Calificacion ~ Completado_Pct + np.log1p(Duracion_Hrs) + np.log1p(n_logros) + taratio_max + es_pagado",
        data=rated_m,
    ).fit(cov_type="HC3")
    print(f"  R²={mod_cal.rsquared:.4f}, Adj R²={mod_cal.rsquared_adj:.4f}, F-p={mod_cal.f_pvalue:.3e}")
    for t in mod_cal.params.index:
        print(f"  {t:30s}: coef={mod_cal.params[t]:+6.3f}, p={mod_cal.pvalues[t]:.3e}")

    section("5. PREDICCIÓN DE TERMINADO USANDO SOLO TELEMETRÍA OBJETIVA")
    logit_obj = smf.logit(
        "es_terminado ~ np.log1p(n_logros) + taratio_max + np.log1p(active_days) + es_pagado",
        data=merged,
    ).fit(disp=False)
    print(f"Logit es_terminado (n={len(merged)}, Pseudo-R²={logit_obj.prsquared:.4f}, LLR-p={logit_obj.llr_pvalue:.3e}):")
    for t in logit_obj.params.index:
        print(f"  {t:30s}: coef={logit_obj.params[t]:+6.3f}, p={logit_obj.pvalues[t]:.3e}")


if __name__ == "__main__":
    main()
