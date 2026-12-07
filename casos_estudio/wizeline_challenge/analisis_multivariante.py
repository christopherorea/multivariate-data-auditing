"""Caso de Estudio: Auditoría Multivariante de Wizeline Challenge (training_data.csv)."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

DATA_PATH = Path(__file__).resolve().parent / "training_data.csv"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["target"])
    y = df["target"]

    print(f"Shape: {df.shape} | Nulos: {df.isna().sum().sum()}")

    print("\n=== 1. CORRELACIONES TOP CON TARGET ===")
    corrs = []
    for col in X.columns:
        rp, pp = stats.pearsonr(X[col], y)
        rs, _ = stats.spearmanr(X[col], y)
        corrs.append({"feature": col, "pearson_r": round(rp, 4), "p": f"{pp:.2e}", "spearman_rho": round(rs, 4)})
    print(pd.DataFrame(corrs).sort_values("pearson_r", key=abs, ascending=False).head(10).to_string(index=False))

    print("\n=== 2. OLS + VIF ===")
    X_sm = sm.add_constant(X)
    ols = sm.OLS(y, X_sm).fit(cov_type="HC3")
    print(f"OLS R² = {ols.rsquared:.4f} | Adj R² = {ols.rsquared_adj:.4f} | F-p = {ols.f_pvalue:.3e}")
    vifs = [variance_inflation_factor(X_sm.values, i + 1) for i in range(X.shape[1])]
    print(f"Max VIF across 20 features: {max(vifs):.3f}")

    print("\n=== 3. VALIDACIÓN CRUZADA (5-FOLD) ===")
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "LassoCV": make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=42)),
        "RandomForest (default)": make_pipeline(MinMaxScaler(), RandomForestRegressor(random_state=42, n_jobs=1)),
        "ExtraTrees": make_pipeline(MinMaxScaler(), ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=1)),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
    }
    for name, model in models.items():
        r2 = cross_val_score(model, X, y, cv=cv, scoring="r2")
        rmse = -cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
        print(f"  {name:24s}: R² = {r2.mean():.4f} ± {r2.std():.4f} | RMSE = {rmse.mean():.4f}")

    rf = RandomForestRegressor(random_state=42, n_jobs=1).fit(X, y)
    perm = permutation_importance(rf, X, y, n_repeats=10, random_state=42, n_jobs=1)
    print("\nTop 8 Permutation Importance (RF):")
    print(pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False).head(8).round(4))


if __name__ == "__main__":
    main()
