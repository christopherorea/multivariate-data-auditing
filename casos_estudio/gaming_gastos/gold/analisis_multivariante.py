"""Caso de Estudio: Análisis Multivariante de Gastos en Videojuegos (2021-2026)."""

from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "bronze" / "pedidos.csv"


def section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def classify_title(title: str) -> str:
    t = title.lower()
    if "número de pedido" in t:
        return "Sin_Titulo"
    if "game pass" in t:
        return "Suscripcion_GamePass"
    special_kw = [
        "deluxe", "premium", "special", "definitiva", "definitive", "upgrade",
        "dlc", "pase", "mooncrash", "colección", "collection", "bundle",
        "credits", "créditos", "anniversary", "preorder", "dolby atmos",
        "pack", "erdtree", "gesto", "jiga",
    ]
    if any(re.search(rf"\b{kw}\b", t) for kw in special_kw) or "sunbreak" in t:
        return "Edicion_o_DLC"
    return "Juego_Base"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values("Fecha").reset_index(drop=True)

    df["year"] = df["Fecha"].dt.year
    df["ym"] = df["Fecha"].dt.to_period("M")
    df["is_weekend"] = (df["Fecha"].dt.dayofweek >= 5).astype(int)
    df["is_free"] = (df["Amount"] == 0).astype(int)
    df["categoria"] = df["Titulo"].apply(classify_title)
    df["items_same_day"] = df.groupby("Fecha")["Titulo"].transform("count")
    df["is_multi_day"] = (df["items_same_day"] > 1).astype(int)

    df_paid = df[df["Amount"] > 0].copy()
    df_paid["log_amount"] = np.log(df_paid["Amount"])

    section("1. DESCOMPOSICIÓN ANUAL (TOTALES VS COMPRAS PAGADAS Amount > 0)")
    annual_all = df.groupby("year").agg(
        n_total=("Amount", "count"),
        n_gratis=("is_free", "sum"),
        n_pagadas=("Amount", lambda s: (s > 0).sum()),
        gasto_total=("Amount", "sum"),
    )
    annual_paid = df_paid.groupby("year").agg(
        ticket_medio_pagado=("Amount", "mean"),
        ticket_mediano_pagado=("Amount", "median"),
        ticket_std_pagado=("Amount", "std"),
    )
    annual = annual_all.join(annual_paid)
    print(annual.round(2).to_string())

    section("2. ESTADÍSTICAS POR CATEGORÍA (SOLO COMPRAS PAGADAS vs TODAS)")
    cat_paid = df_paid.groupby("categoria").agg(
        n_pagadas=("Amount", "count"),
        gasto_total=("Amount", "sum"),
        pct_gasto=("Amount", lambda s: s.sum() / df_paid["Amount"].sum() * 100),
        mean=("Amount", "mean"),
        median=("Amount", "median"),
        std=("Amount", "std"),
    )
    cat_free = df.groupby("categoria")["is_free"].agg(n_total="count", n_gratis="sum")
    print(cat_free.join(cat_paid).round(2).to_string())

    cats_main = ["Juego_Base", "Edicion_o_DLC", "Suscripcion_GamePass"]
    groups_cat = [df_paid[df_paid["categoria"] == c]["Amount"].values for c in cats_main]
    kw_c, p_c = stats.kruskal(*groups_cat)
    print(f"Kruskal-Wallis Amount pagado entre categorías: H={kw_c:.3f}, p={p_c:.4e}")

    groups_yr = [df_paid[df_paid["year"] == y]["Amount"].values for y in [2022, 2023, 2024, 2025, 2026]]
    kw_y, p_y = stats.kruskal(*groups_yr)
    print(f"Kruskal-Wallis Amount pagado entre años (2022-2026): H={kw_y:.3f}, p={p_y:.4e}")

    section("3. CHI-CUADRADO EN CONTEOS (MIX DE CATEGORÍAS Y GRATUITOS POR ETAPA)")
    df["era"] = np.where(df["year"] <= 2023, "2021-2023", "2024-2026")
    ct_cat = pd.crosstab(df["era"], df[df["categoria"] != "Sin_Titulo"]["categoria"])
    chi2_m, p_m, dof_m, _ = stats.chi2_contingency(ct_cat)
    print(ct_cat)
    print(f"Chi2 mix categorías (2021-2023 vs 2024-2026): chi2={chi2_m:.3f}, dof={dof_m}, p={p_m:.4e}")

    ct_free = pd.crosstab(df["era"], df["is_free"])
    chi2_f, p_f, dof_f, _ = stats.chi2_contingency(ct_free)
    print("\nGratis (1) vs Pagadas (0) por etapa:")
    print(ct_free)
    print(f"Chi2 gratis vs pagadas por etapa: chi2={chi2_f:.3f}, dof={dof_f}, p={p_f:.4e}")

    section("4. PRUEBAS NO PARAMÉTRICAS DE HÁBITO (COMPRAS PAGADAS)")
    g_multi = df_paid[df_paid["is_multi_day"] == 1]["Amount"]
    g_single = df_paid[df_paid["is_multi_day"] == 0]["Amount"]
    u_m, p_um = stats.mannwhitneyu(g_multi, g_single)
    print(
        f"Compra múltiple mismo día (n={len(g_multi)}, med={g_multi.median():.1f}) vs "
        f"individual (n={len(g_single)}, med={g_single.median():.1f}): U={u_m:.1f}, p={p_um:.4e}"
    )

    g_wknd = df_paid[df_paid["is_weekend"] == 1]["Amount"]
    g_wkdy = df_paid[df_paid["is_weekend"] == 0]["Amount"]
    u_w, p_uw = stats.mannwhitneyu(g_wknd, g_wkdy)
    print(
        f"Fin de semana (n={len(g_wknd)}, med={g_wknd.median():.1f}) vs "
        f"entre semana (n={len(g_wkdy)}, med={g_wkdy.median():.1f}): U={u_w:.1f}, p={p_uw:.4e}"
    )

    section("5. REGRESIÓN MULTIVARIANTE (log(Amount) EN COMPRAS PAGADAS)")
    df_reg = df_paid[df_paid["categoria"] != "Sin_Titulo"].copy()
    df_reg["year_c"] = df_reg["year"] - 2024
    mod = smf.ols(
        "log_amount ~ C(categoria, Treatment(reference='Juego_Base')) + year_c + is_weekend + is_multi_day",
        data=df_reg,
    ).fit(cov_type="HC3")
    print(f"OLS log(Amount) (n={len(df_reg)}): R²={mod.rsquared:.4f}, Adj R²={mod.rsquared_adj:.4f}, F-p={mod.f_pvalue:.3e}")
    for term in mod.params.index:
        pct_effect = (np.exp(mod.params[term]) - 1) * 100
        print(f"  {term:55s}: coef={mod.params[term]:+6.3f} ({pct_effect:+6.1f}%), p={mod.pvalues[term]:.3e}")

    section("6. ANÁLISIS AGREGADO MENSUAL (SOLO MESES CON GASTO > 0)")
    monthly = df_paid.groupby("ym").agg(
        gasto_mes=("Amount", "sum"),
        n_pagadas=("Amount", "count"),
        ticket_medio=("Amount", "mean"),
    )
    print(f"Meses con al menos 1 compra pagada: {len(monthly)}")
    r_n, p_rn = stats.pearsonr(monthly["n_pagadas"], monthly["gasto_mes"])
    r_t, p_rt = stats.pearsonr(monthly["ticket_medio"], monthly["gasto_mes"])
    print(f"Correlación con gasto_mes -> n_pagadas: r={r_n:.4f} (p={p_rn:.3e}) | ticket_medio: r={r_t:.4f} (p={p_rt:.3e})")
    mod_m = smf.ols("gasto_mes ~ n_pagadas + ticket_medio", data=monthly).fit(cov_type="HC3")
    print(f"OLS mensual R²={mod_m.rsquared:.4f} | coef n_pagadas={mod_m.params['n_pagadas']:.2f}, ticket_medio={mod_m.params['ticket_medio']:.2f}")


if __name__ == "__main__":
    main()
