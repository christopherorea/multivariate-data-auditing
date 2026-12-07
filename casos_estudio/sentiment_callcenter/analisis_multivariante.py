"""Análisis multivariante completo del caso de estudio Sentiment."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

DATA_PATH = Path(__file__).resolve().parent / "Study Case Sentiment1.xlsx - Raw Data.csv"


def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    pct_cols = ["ANC%", "WO", "Sentiment", "SC% Trial", "Transf%"]
    for col in pct_cols:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.rstrip("%")
            .replace({"nan": np.nan, "": np.nan})
            .astype(float)
        )
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%y %H:%M", errors="coerce")
    df["Tenure"] = pd.Categorical(
        df["Tenure"], categories=["0-30", "31-60", "61-90", "90+"], ordered=True
    )
    return df


def section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    df = load_and_clean()
    num_features = ["ANC%", "WO", "SC% Trial", "Hold", "Calls", "AHT", "Transf%"]

    section("1. ESTRUCTURA DE DATOS Y PATRÓN DE FALTANTES")
    print(f"Total filas: {len(df)} | Agentes únicos (CCMS): {df['CCMS'].nunique()} | Fechas: {df['Date'].nunique()}")
    df_worked = df[df["Calls"].notna()].copy()
    print(f"Filas con Calls > 0 (días trabajados): {len(df_worked)} ({len(df_worked)/len(df)*100:.1f}%)")
    print("Faltantes dentro de días trabajados (%):")
    print((df_worked[num_features + ["Sentiment"]].isna().mean() * 100).round(2))

    # Filas con Sentiment válido
    df_sent = df[df["Sentiment"].notna()].copy()
    print(f"\nFilas con Sentiment válido: {len(df_sent)} ({len(df_sent)/len(df)*100:.1f}%)")
    print(f"Proporción Sentiment > 0.5 (escala -100..100): {(df_sent['Sentiment'] > 0.5).mean()*100:.2f}%")
    print(f"Proporción Sentiment > 50 (escala -100..100): {(df_sent['Sentiment'] > 50).mean()*100:.2f}%")

    section("2. CORRELACIONES BIVARIADAS CON SENTIMENT (SIN IMPUTAR TARGET)")
    corr_rows = []
    for col in num_features:
        sub = df_sent[[col, "Sentiment"]].dropna()
        r_p, p_p = stats.pearsonr(sub[col], sub["Sentiment"])
        r_s, p_s = stats.spearmanr(sub[col], sub["Sentiment"])
        corr_rows.append(
            {
                "Variable": col,
                "n": len(sub),
                "Pearson_r": round(r_p, 4),
                "Pearson_p": f"{p_p:.2e}",
                "Spearman_rho": round(r_s, 4),
                "Spearman_p": f"{p_s:.2e}",
            }
        )
    print(pd.DataFrame(corr_rows).to_string(index=False))

    section("3. DIFERENCIAS POR TENURE (KRUSKAL-WALLIS Y ANOVA)")
    tenure_summary = df_sent.groupby("Tenure", observed=False)["Sentiment"].agg(["count", "mean", "median", "std"])
    print(tenure_summary.round(2))
    groups = [g["Sentiment"].values for _, g in df_sent.groupby("Tenure", observed=False)]
    kw_stat, kw_p = stats.kruskal(*groups)
    f_stat, f_p = stats.f_oneway(*groups)
    print(f"Kruskal-Wallis H={kw_stat:.3f}, p={kw_p:.4e} | ANOVA F={f_stat:.3f}, p={f_p:.4e}")

    section("4. REGRESIÓN LINEAL MÚLTIPLE (CASOS COMPLETOS) + VIF + SE CLUSTEREADOS POR AGENTE")
    df_cc = df_sent.dropna(subset=num_features + ["Sentiment"]).copy()
    print(f"Casos completos (todas las variables numéricas + Sentiment): n = {len(df_cc)}")

    # Estandarizar predictores para coeficientes beta comparables
    X_raw = df_cc[num_features].copy()
    tenure_dummies = pd.get_dummies(df_cc["Tenure"], prefix="Tenure", drop_first=True, dtype=float)
    X_full = pd.concat([X_raw, tenure_dummies], axis=1)
    y = df_cc["Sentiment"]

    X_sm = sm.add_constant(X_full)
    ols_cluster = sm.OLS(y, X_sm).fit(cov_type="cluster", cov_kwds={"groups": df_cc["CCMS"]})
    print(f"OLS R² = {ols_cluster.rsquared:.4f} | Adj R² = {ols_cluster.rsquared_adj:.4f} | F-p = {ols_cluster.f_pvalue:.2e}")

    # Coeficientes estandarizados
    X_std = (X_full - X_full.mean()) / X_full.std()
    y_std = (y - y.mean()) / y.std()
    ols_std = sm.OLS(y_std, X_std).fit(cov_type="cluster", cov_kwds={"groups": df_cc["CCMS"]})

    coef_df = pd.DataFrame(
        {
            "Coef": ols_cluster.params.round(4),
            "Beta_std": pd.concat([pd.Series({"const": np.nan}), ols_std.params]).round(4),
            "SE_cluster": ols_cluster.bse.round(4),
            "t": ols_cluster.tvalues.round(3),
            "p_value": ols_cluster.pvalues.map(lambda v: f"{v:.3e}"),
        }
    )
    print(coef_df.to_string())

    # VIF solo en numéricas
    X_vif = sm.add_constant(X_raw)
    vifs = [
        {"Variable": col, "VIF": round(variance_inflation_factor(X_vif.values, i + 1), 3)}
        for i, col in enumerate(num_features)
    ]
    print("\nVIF (Multicolinealidad):")
    print(pd.DataFrame(vifs).to_string(index=False))

    section("5. ANÁLISIS DE COMPONENTES PRINCIPALES (PCA) EN MÉTRICAS OPERATIVAS")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    pca = PCA()
    pcs = pca.fit_transform(X_scaled)
    exp_var = pd.DataFrame(
        {
            "PC": [f"PC{i+1}" for i in range(len(num_features))],
            "Var_Explicada_%": (pca.explained_variance_ratio_ * 100).round(2),
            "Var_Acumulada_%": (np.cumsum(pca.explained_variance_ratio_) * 100).round(2),
        }
    )
    print(exp_var.to_string(index=False))
    loadings = pd.DataFrame(
        pca.components_[:4].T,
        index=num_features,
        columns=["PC1", "PC2", "PC3", "PC4"],
    ).round(3)
    print("\nCargas (Loadings) PC1-PC4:")
    print(loadings.to_string())
    pc_corrs = {f"PC{i+1}": round(stats.pearsonr(pcs[:, i], y)[0], 4) for i in range(4)}
    print("\nCorrelación de PC1-PC4 con Sentiment:", pc_corrs)

    section("6. MODELOS NO LINEALES CON VALIDACIÓN CRUZADA (NIVEL DIARIO)")
    gkf = GroupKFold(n_splits=5)
    rf = RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=20, random_state=42, n_jobs=1)
    hgb = HistGradientBoostingRegressor(max_iter=150, max_depth=5, min_samples_leaf=30, random_state=42)

    rf_scores = cross_val_score(rf, X_full, y, cv=gkf, groups=df_cc["CCMS"], scoring="r2")
    hgb_scores = cross_val_score(hgb, X_full, y, cv=gkf, groups=df_cc["CCMS"], scoring="r2")
    print(f"RandomForest GroupKFold R²: {rf_scores.mean():.4f} ± {rf_scores.std():.4f}")
    print(f"HistGradientBoosting GroupKFold R²: {hgb_scores.mean():.4f} ± {hgb_scores.std():.4f}")

    # Permutation importance en último fold o fit completo (informativo)
    rf.fit(X_full, y)
    perm = permutation_importance(rf, X_full, y, n_repeats=10, random_state=42, n_jobs=1)
    imp_df = pd.DataFrame(
        {"Variable": X_full.columns, "Perm_Importance": perm.importances_mean.round(4)}
    ).sort_values("Perm_Importance", ascending=False)
    print("\nImportancia por permutación (RandomForest, nivel diario):")
    print(imp_df.to_string(index=False))

    section("7. EFECTOS FIJOS POR AGENTE (VARIACIÓN INTRA-AGENTE)")
    # Restar la media de cada agente (demeaning) para aislar cambios dentro del mismo agente
    df_fe = df_cc.copy()
    agent_counts = df_fe["CCMS"].value_counts()
    valid_agents = agent_counts[agent_counts >= 5].index
    df_fe = df_fe[df_fe["CCMS"].isin(valid_agents)].copy()
    for col in num_features + ["Sentiment"]:
        df_fe[col] = df_fe[col] - df_fe.groupby("CCMS")[col].transform("mean")
    ols_fe = sm.OLS(df_fe["Sentiment"], df_fe[num_features]).fit(
        cov_type="cluster", cov_kwds={"groups": df_fe["CCMS"]}
    )
    print(f"Agentes con >=5 días completos: {df_fe['CCMS'].nunique()} (n={len(df_fe)})")
    print(f"Within-Agent R² = {ols_fe.rsquared:.4f} | F-p = {ols_fe.f_pvalue:.2e}")
    print(
        pd.DataFrame(
            {
                "Coef_within": ols_fe.params.round(4),
                "p_value": ols_fe.pvalues.map(lambda v: f"{v:.3e}"),
            }
        ).to_string()
    )

    section("8. ANÁLISIS AGREGADO A NIVEL AGENTE (PROMEDIO DE LOS 25 DÍAS)")
    agg_dict = {col: "mean" for col in num_features + ["Sentiment"]}
    agg_dict["Date"] = "count"
    df_agent = df_sent.groupby("CCMS").agg(agg_dict).rename(columns={"Date": "days_with_sent"})
    df_agent_min5 = df_agent[df_agent["days_with_sent"] >= 5].dropna().copy()
    print(f"Agentes con >=5 días de Sentiment y métricas completas: n = {len(df_agent_min5)}")

    agent_corrs = []
    for col in num_features:
        r_p, p_p = stats.pearsonr(df_agent_min5[col], df_agent_min5["Sentiment"])
        r_s, p_s = stats.spearmanr(df_agent_min5[col], df_agent_min5["Sentiment"])
        agent_corrs.append(
            {
                "Variable": col,
                "Pearson_r": round(r_p, 4),
                "Pearson_p": f"{p_p:.2e}",
                "Spearman_rho": round(r_s, 4),
                "Spearman_p": f"{p_s:.2e}",
            }
        )
    print(pd.DataFrame(agent_corrs).to_string(index=False))

    X_ag = sm.add_constant(df_agent_min5[num_features])
    ols_ag = sm.OLS(df_agent_min5["Sentiment"], X_ag).fit(cov_type="HC3")
    print(f"\nOLS Nivel Agente R² = {ols_ag.rsquared:.4f} | Adj R² = {ols_ag.rsquared_adj:.4f} | F-p = {ols_ag.f_pvalue:.2e}")
    print(
        pd.DataFrame(
            {"Coef": ols_ag.params.round(4), "p_value": ols_ag.pvalues.map(lambda v: f"{v:.3e}")}
        ).to_string()
    )

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rf_ag = RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=10, random_state=42, n_jobs=1)
    rf_ag_scores = cross_val_score(rf_ag, df_agent_min5[num_features], df_agent_min5["Sentiment"], cv=kf, scoring="r2")
    print(f"RandomForest CV R² (nivel agente): {rf_ag_scores.mean():.4f} ± {rf_ag_scores.std():.4f}")

    # ¿Cuánto de la varianza de Sentiment es entre-agentes (ICC)?
    grand_mean = df_cc["Sentiment"].mean()
    ss_total = ((df_cc["Sentiment"] - grand_mean) ** 2).sum()
    agent_means = df_cc.groupby("CCMS")["Sentiment"].transform("mean")
    ss_between = ((agent_means - grand_mean) ** 2).sum()
    print(f"\nVarianza explicada solo por identidad del agente (R² fijo de CCMS): {ss_between/ss_total:.4f}")


if __name__ == "__main__":
    main()
