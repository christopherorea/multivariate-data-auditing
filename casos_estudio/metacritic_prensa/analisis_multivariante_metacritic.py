"""Análisis multivariante real del dataset de Metacritic (2011-2019)."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

DATA_PATH = Path(__file__).resolve().parent / "metacritic_games.csv"


def section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df["release_date_dt"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["year"] = df["release_date_dt"].dt.year
    df["gap"] = df["metascore"] - df["user_score"]

    section("1. ESTRUCTURA DEL DATASET Y RANGO TEMPORAL POR PLATAFORMA")
    print("Total filas:", len(df), "| Columnas:", df.columns.tolist())
    print("\nConteo por plataforma (todas):")
    print(df["platform"].value_counts())

    sub = df[df["platform"].isin(["PS4", "XONE", "Switch"])].copy()
    print("\nResumen PS4 / XONE / Switch:")
    summary = sub.groupby("platform").agg(
        n=("game", "count"),
        min_year=("year", "min"),
        max_year=("year", "max"),
        meta_mean=("metascore", "mean"),
        meta_std=("metascore", "std"),
        user_mean=("user_score", "mean"),
        user_std=("user_score", "std"),
        gap_mean=("gap", "mean"),
    )
    print(summary.round(2))

    section("2. PRENSA VS USUARIOS (PRUEBAS PAREADAS DENTRO DE CADA CONSOLA)")
    for plat in ["PS4", "XONE", "Switch"]:
        p_df = sub[sub["platform"] == plat].dropna(subset=["metascore", "user_score"])
        t_stat, t_p = stats.ttest_rel(p_df["metascore"], p_df["user_score"])
        w_stat, w_p = stats.wilcoxon(p_df["metascore"], p_df["user_score"])
        r_p, _ = stats.pearsonr(p_df["metascore"], p_df["user_score"])
        print(
            f"{plat:6s} (n={len(p_df):4d}): gap medio={p_df['gap'].mean():+5.2f} | "
            f"t-pareado={t_stat:6.2f} (p={t_p:.2e}) | Wilcoxon p={w_p:.2e} | r={r_p:.3f}"
        )

    section("3. PRUEBA REAL DE VARIANZAS (LEVENE) VS MEDIAS (ANOVA / KRUSKAL)")
    g_ps4 = sub[sub["platform"] == "PS4"]["metascore"].dropna()
    g_xone = sub[sub["platform"] == "XONE"]["metascore"].dropna()
    g_sw = sub[sub["platform"] == "Switch"]["metascore"].dropna()

    lev_all, lev_p_all = stats.levene(g_ps4, g_xone, g_sw)
    print(f"Levene (varianzas iguales PS4, XONE, Switch): F={lev_all:.3f}, p={lev_p_all:.4e}")
    for a_name, a, b_name, b in [
        ("XONE", g_xone, "Switch", g_sw),
        ("XONE", g_xone, "PS4", g_ps4),
        ("PS4", g_ps4, "Switch", g_sw),
    ]:
        l_f, l_p = stats.levene(a, b)
        print(f"  Levene {a_name} vs {b_name}: F={l_f:.3f}, p={l_p:.4e} (std: {a.std():.2f} vs {b.std():.2f})")

    kw_f, kw_p = stats.kruskal(g_ps4, g_xone, g_sw)
    print(f"Kruskal-Wallis metascore entre 3 consolas: H={kw_f:.3f}, p={kw_p:.4e}")

    section("4. EXPERIMENTO CONTROLADO: MISMOS JUEGOS EN LAS 3 CONSOLAS")
    # Tomar una fila por (game, platform)
    multi = sub.groupby(["game", "platform"], as_index=False)[["metascore", "user_score", "gap"]].mean()
    piv_meta = multi.pivot(index="game", columns="platform", values="metascore").dropna()
    piv_user = multi.pivot(index="game", columns="platform", values="user_score").dropna()
    print(f"Juegos presentes en las 3 plataformas (PS4, XONE, Switch): n = {len(piv_meta)}")
    print("Medias en juegos idénticos (metascore):")
    print(piv_meta.mean().round(2))
    fr_m, fr_m_p = stats.friedmanchisquare(piv_meta["PS4"], piv_meta["XONE"], piv_meta["Switch"])
    print(f"Friedman metascore (mismos juegos): chi2={fr_m:.3f}, p={fr_m_p:.4e}")

    print("\nMedias en juegos idénticos (user_score):")
    print(piv_user.mean().round(2))
    fr_u, fr_u_p = stats.friedmanchisquare(piv_user["PS4"], piv_user["XONE"], piv_user["Switch"])
    print(f"Friedman user_score (mismos juegos): chi2={fr_u:.3f}, p={fr_u_p:.4e}")

    # Pares PS4 vs XONE en juegos compartidos (muestra mucho más grande)
    piv_px = multi.pivot(index="game", columns="platform", values="metascore")[["PS4", "XONE"]].dropna()
    t_px, p_px = stats.ttest_rel(piv_px["PS4"], piv_px["XONE"])
    print(
        f"\nJuegos compartidos PS4 vs XONE (n={len(piv_px)}): "
        f"PS4={piv_px['PS4'].mean():.2f} vs XONE={piv_px['XONE'].mean():.2f} | "
        f"diff={ (piv_px['PS4'] - piv_px['XONE']).mean():+.2f}, p={p_px:.4e}"
    )

    section("5. MODELO MULTIVARIANTE COMPLETO (CONTROLANDO POR AÑO, GÉNERO Y RATING)")
    model_df = sub.dropna(subset=["metascore", "user_score", "genre", "year", "rating"]).copy()
    # Agrupar géneros poco frecuentes para estabilidad
    top_genres = model_df["genre"].value_counts().head(12).index
    model_df["genre_clean"] = np.where(model_df["genre"].isin(top_genres), model_df["genre"], "Other")
    model_df["year_c"] = model_df["year"] - 2016

    for target in ["metascore", "user_score", "gap"]:
        mod = smf.ols(
            f"{target} ~ C(platform, Treatment(reference='PS4')) + C(genre_clean) + year_c + C(rating)",
            data=model_df,
        ).fit(cov_type="cluster", cov_kwds={"groups": model_df["game"]})
        print(f"\n--- Target: {target} (n={len(model_df)}, R²={mod.rsquared:.4f}, Adj R²={mod.rsquared_adj:.4f}) ---")
        for term in mod.params.index:
            if "platform" in term or term in ["Intercept", "year_c"]:
                print(
                    f"  {term:48s}: coef={mod.params[term]:+6.3f}, SE={mod.bse[term]:5.3f}, p={mod.pvalues[term]:.3e}"
                )

    section("6. MISMO ANÁLISIS EN PERIODO COMPARABLE (2017-2019, CUANDO YA EXISTÍA SWITCH)")
    sub_17 = model_df[model_df["year"] >= 2017].copy()
    print(f"Filas 2017-2019: {len(sub_17)}")
    mod_17 = smf.ols(
        "metascore ~ C(platform, Treatment(reference='PS4')) + C(genre_clean) + year_c + C(rating)",
        data=sub_17,
    ).fit(cov_type="cluster", cov_kwds={"groups": sub_17["game"]})
    print(f"2017-2019 metascore R²={mod_17.rsquared:.4f}")
    for term in mod_17.params.index:
        if "platform" in term or term in ["Intercept", "year_c"]:
            print(
                f"  {term:48s}: coef={mod_17.params[term]:+6.3f}, SE={mod_17.bse[term]:5.3f}, p={mod_17.pvalues[term]:.3e}"
            )

    section("7. JUEGOS ÚNICOS / EXCLUSIVOS ESTRICTOS (SOLO 1 PLATAFORMA EN TODO EL DATASET)")
    game_counts = df.groupby("game")["platform"].nunique()
    strict_excl = game_counts[game_counts == 1].index
    excl_df = sub[sub["game"].isin(strict_excl)].copy()
    excl_df["tot_u"] = excl_df["positive_users"] + excl_df["neutral_users"] + excl_df["negative_users"]
    excl_df["pct_pos"] = excl_df["positive_users"] / excl_df["tot_u"] * 100
    excl_df["pct_neg"] = excl_df["negative_users"] / excl_df["tot_u"] * 100

    print(
        excl_df.groupby("platform").agg(
            n=("game", "count"),
            meta_mean=("metascore", "mean"),
            meta_med=("metascore", "median"),
            user_mean=("user_score", "mean"),
            gap_mean=("gap", "mean"),
            pct_pos=("pct_pos", "mean"),
            pct_neg=("pct_neg", "mean"),
        ).round(2)
    )

    section("8. PREFERENCIA DE USUARIOS (CON Y SIN METASCORE, GENERAL Y EXCLUSIVOS)")
    m2_all = smf.ols(
        "user_score ~ C(platform, Treatment(reference='PS4')) + metascore + C(genre_clean) + year_c + C(rating)",
        data=model_df,
    ).fit(cov_type="cluster", cov_kwds={"groups": model_df["game"]})
    print(f"Catálogo general controlando por metascore (n={len(model_df)}, R²={m2_all.rsquared:.4f}):")
    for t in [
        "C(platform, Treatment(reference='PS4'))[T.Switch]",
        "C(platform, Treatment(reference='PS4'))[T.XONE]",
        "metascore",
    ]:
        print(f"  {t:52s}: coef={m2_all.params[t]:+6.3f}, p={m2_all.pvalues[t]:.3e}")

    excl_m = excl_df.dropna(subset=["user_score", "metascore", "genre", "year", "rating"]).copy()
    top_ge = excl_m["genre"].value_counts().head(10).index
    excl_m["genre_clean"] = np.where(excl_m["genre"].isin(top_ge), excl_m["genre"], "Other")
    excl_m["year_c"] = excl_m["year"] - 2016

    e1 = smf.ols(
        "user_score ~ C(platform, Treatment(reference='PS4')) + C(genre_clean) + year_c + C(rating)",
        data=excl_m,
    ).fit(cov_type="HC3")
    e2 = smf.ols(
        "user_score ~ C(platform, Treatment(reference='PS4')) + metascore + C(genre_clean) + year_c + C(rating)",
        data=excl_m,
    ).fit(cov_type="HC3")
    print(f"\nExclusivos SIN metascore (n={len(excl_m)}, R²={e1.rsquared:.4f}):")
    for t in ["C(platform, Treatment(reference='PS4'))[T.Switch]", "C(platform, Treatment(reference='PS4'))[T.XONE]"]:
        print(f"  {t:52s}: coef={e1.params[t]:+6.3f}, p={e1.pvalues[t]:.3e}")
    print(f"Exclusivos CONTROLANDO por metascore (n={len(excl_m)}, R²={e2.rsquared:.4f}):")
    for t in [
        "C(platform, Treatment(reference='PS4'))[T.Switch]",
        "C(platform, Treatment(reference='PS4'))[T.XONE]",
        "metascore",
    ]:
        print(f"  {t:52s}: coef={e2.params[t]:+6.3f}, p={e2.pvalues[t]:.3e}")


if __name__ == "__main__":
    main()
