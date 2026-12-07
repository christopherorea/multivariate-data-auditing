"""Análisis multivariante de sagas y arquetipos de logros en Xbox."""

from __future__ import annotations

from pathlib import Path
import re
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

BASE_DIR = Path(__file__).resolve().parent.parent
STD_PATH = BASE_DIR / "silver" / "juegos_estandarizados.csv"
ACH_PATH = BASE_DIR / "bronze" / "achivements.csv"

SAGA_RULES = [
    ("Zelda / Hyrule Warriors", r"zelda|hyrule warriors"),
    ("Xenoblade Chronicles", r"xenoblade"),
    ("NINJA GAIDEN", r"ninja gaiden"),
    ("Batman: Arkham / LEGO", r"batman|arkham"),
    ("Sonic", r"\bsonic\b"),
    ("Halo", r"\bhalo\b"),
    ("Assassin's Creed", r"assassin's creed"),
    ("Castlevania", r"castlevania"),
    ("Resident Evil", r"resident evil"),
    ("Monster Hunter", r"monster hunter"),
    ("Devil May Cry", r"devil may cry"),
    ("Wolfenstein", r"wolfenstein"),
    ("Atlus (SMT / Metaphor / TMS)", r"shin megami tensei|metaphor|tokyo mirage"),
    ("FromSoftware (Souls/Elden/Sekiro)", r"dark souls|elden ring|sekiro"),
    ("Like a Dragon / Yakuza", r"like a dragon|yakuza|judgment"),
    ("Crackdown", r"crackdown"),
    ("Minecraft", r"minecraft"),
    ("Street Fighter", r"street fighter"),
    ("Star Wars", r"star wars"),
    ("Marvel", r"marvel"),
    ("Hollow Knight", r"hollow knight"),
    ("Kirby", r"kirby"),
    ("Klonoa", r"klonoa"),
    ("Saints Row", r"saints row"),
    ("Hitman", r"\bhitman\b"),
    ("Warhammer", r"warhammer"),
    ("DOOM", r"\bdoom\b"),
    ("Prey / Arkane", r"\bprey\b|dishonored"),
    ("Metroid", r"metroid"),
    ("Mario", r"\bmario\b|luigi|peach"),
    ("Pokémon", r"pokémon|pokopia"),
    ("Just Cause", r"just cause"),
    ("Fallout", r"fallout"),
    ("Lost Planet", r"lost planet"),
    ("Guitar Hero", r"guitar hero"),
    ("Killer Instinct", r"killer instinct"),
    ("Hydro Thunder", r"hydro thunder"),
    ("Call of Duty", r"call of duty"),
    ("EA SPORTS FC", r"ea sports fc"),
    ("LEGO (Otros)", r"\blego\b"),
    ("Gears of War", r"\bgears\b"),
    ("No More Heroes", r"no more heroes"),
]


def get_saga(name: str) -> str | None:
    s = str(name).lower()
    for saga, pat in SAGA_RULES:
        if re.search(pat, s):
            return saga
    return None


def main() -> None:
    df = pd.read_csv(STD_PATH)
    ach = pd.read_csv(ACH_PATH)

    df["Saga"] = df["Nombre_Estandar"].apply(get_saga)
    df["es_saga"] = df["Saga"].notna().astype(int)
    df["es_terminado"] = (df["Estatus_Estandar"] == "Terminado").astype(int)
    df["es_pagado"] = (df["Costo"].fillna(0) > 0).astype(int)

    print(f"Total juegos en alguna saga: {df['es_saga'].sum()} de {len(df)} ({df['es_saga'].mean()*100:.1f}%)")
    print("\n--- RESUMEN POR SAGA (TOP 25) ---")
    df["cal_valid"] = df["Calificacion"].where(df["Calificacion"] > 0)
    saga_tbl = df[df["es_saga"] == 1].groupby("Saga").agg(
        juegos=("Nombre_Estandar", "count"),
        en_backlog=("En_Mis_Juegos", "sum"),
        terminados=("es_terminado", "sum"),
        cal_media=("cal_valid", "mean"),
        costo_bl=("Costo", "sum"),
        gasto_ped=("gasto_pedidos", "sum"),
        logros=("n_logros", "sum"),
        gs=("gamerscore", "sum"),
        ta_max=("taratio_max", "max"),
        meta_med=("rawg_metacritic", "median"),
    ).sort_values(["juegos", "costo_bl", "logros"], ascending=[False, False, False])
    print(saga_tbl.head(25).round(2).to_string())

    print("\n" + "=" * 80)
    print("1. ¿JUGAR EN SAGA VS JUEGO SUELTO CAMBIA TUS MÉTRICAS? (n=201 en Mis_juegos)")
    print("=" * 80)
    mj = df[df["En_Mis_Juegos"]].copy()
    for col in ["Completado_Pct", "Costo", "Duracion_Hrs", "n_logros", "taratio_max"]:
        g1 = mj[mj["es_saga"] == 1][col].dropna()
        g0 = mj[mj["es_saga"] == 0][col].dropna()
        u, p = stats.mannwhitneyu(g1, g0)
        print(f"  {col:15s} -> Saga (n={len(g1)}, mean={g1.mean():.2f}, med={g1.median():.2f}) vs Suelto (n={len(g0)}, mean={g0.mean():.2f}, med={g0.median():.2f}) | p={p:.3e}")

    cal_s = mj[(mj["es_saga"] == 1) & (mj["Calificacion"] > 0)]["Calificacion"]
    cal_0 = mj[(mj["es_saga"] == 0) & (mj["Calificacion"] > 0)]["Calificacion"]
    u_c, p_c = stats.mannwhitneyu(cal_s, cal_0)
    print(f"  {'Calificacion':15s} -> Saga (n={len(cal_s)}, mean={cal_s.mean():.2f}, med={cal_s.median():.2f}) vs Suelto (n={len(cal_0)}, mean={cal_0.mean():.2f}, med={cal_0.median():.2f}) | p={p_c:.3e}")

    # Regresión multivariante: ¿es_saga sigue importando al controlar por es_pagado y Duracion_Hrs?
    logit_s = smf.logit("es_terminado ~ es_saga + es_pagado + np.log1p(Duracion_Hrs)", data=mj).fit(disp=False)
    print(f"\nLogit es_terminado (n={len(mj)}, Pseudo-R²={logit_s.prsquared:.4f}):")
    for t in logit_s.params.index:
        print(f"  {t:28s}: coef={logit_s.params[t]:+6.3f}, p={logit_s.pvalues[t]:.3e}")

    print("\n" + "=" * 80)
    print("2. PCA + CLUSTERING DE ARQUETIPOS DE LOGROS (122 JUEGOS EN XBOX)")
    print("=" * 80)
    ach["UnlockLocal"] = pd.to_datetime(ach["UnlockDate"], utc=True).dt.tz_convert("America/Mexico_City")
    g_ach = ach.groupby("GameName", as_index=False).agg(
        n_logros=("AchievementName", "count"),
        gamerscore=("Gamerscore", "sum"),
        taratio_mean=("TARatio", "mean"),
        taratio_max=("TARatio", "max"),
        active_days=("UnlockLocal", lambda s: s.dt.date.nunique()),
        first=("UnlockLocal", "min"),
        last=("UnlockLocal", "max"),
    )
    g_ach["span_days"] = (g_ach["last"] - g_ach["first"]).dt.days + 1
    g_ach["Saga"] = g_ach["GameName"].apply(get_saga)

    feats = ["n_logros", "gamerscore", "taratio_mean", "taratio_max", "active_days"]
    X = StandardScaler().fit_transform(np.log1p(g_ach[feats]))
    pca = PCA(n_components=3).fit(X)
    print("Varianza explicada PC1-PC3 (%):", (pca.explained_variance_ratio_ * 100).round(2))
    print(pd.DataFrame(pca.components_.T, index=feats, columns=["PC1", "PC2", "PC3"]).round(3))

    best_k, best_sil = 3, -1.0
    for k in [3, 4]:
        km = KMeans(n_clusters=k, random_state=42, n_init=20).fit(X)
        sil = silhouette_score(X, km.labels_)
        print(f"k={k} -> silhouette={sil:.3f}")
        if sil > best_sil:
            best_k, best_sil = k, sil

    km = KMeans(n_clusters=best_k, random_state=42, n_init=20).fit(X)
    g_ach["cluster"] = km.labels_
    print(f"\nPerfiles de los {best_k} arquetipos de logros (medianas):")
    print(g_ach.groupby("cluster")[feats].median().round(2).to_string())
    for c in range(best_k):
        ejemplos = g_ach[g_ach["cluster"] == c].sort_values("n_logros", ascending=False)["GameName"].head(6).tolist()
        print(f"  Cluster {c} (n={(g_ach['cluster']==c).sum()}): {ejemplos}")

    print("\n" + "=" * 80)
    print("3. ¿QUÉ EXPLICA QUE SAQUES LOGROS MÁS DIFÍCILES (taratio_max)?")
    print("=" * 80)
    mod_ta = smf.ols("np.log(taratio_max) ~ np.log1p(active_days) + np.log1p(n_logros)", data=g_ach).fit(cov_type="HC3")
    print(f"OLS log(taratio_max) (n={len(g_ach)}): R²={mod_ta.rsquared:.4f}, Adj R²={mod_ta.rsquared_adj:.4f}, F-p={mod_ta.f_pvalue:.3e}")
    for t in mod_ta.params.index:
        print(f"  {t:28s}: coef={mod_ta.params[t]:+6.3f}, p={mod_ta.pvalues[t]:.3e}")


if __name__ == "__main__":
    main()
