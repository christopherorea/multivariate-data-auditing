"""Genera la lista unificada de juegos jugados/adquiridos y analiza preferencias por género."""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
BRONZE_DIR = BASE_DIR / "bronze"
SILVER_DIR = BASE_DIR / "silver"
MJ_PATH = BRONZE_DIR / "Mis_juegos.csv"
ACH_PATH = BRONZE_DIR / "achivements.csv"
PED_PATH = BRONZE_DIR / "pedidos.csv"
OUT_PATH = SILVER_DIR / "juegos_unificados.csv"


def clean_title(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(
        r"\(xbox one\)|\(xbox series x\|s\)|\(pc\)|xbox 360|xbox|"
        r"become as gods edition|standard edition|definitive edition|edición definitiva|"
        r"special edition|anniversary edition|deluxe edition|premium edition|preorder|"
        r"the official video game|edición juego del año",
        "",
        s,
    )
    s = re.sub(r"[®™:\-–—]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def match_key(target: str, candidates: list[str], threshold: float = 0.88) -> str | None:
    if target in candidates:
        return target
    best_k, best_r = None, 0.0
    for c in candidates:
        r = SequenceMatcher(None, target, c).ratio()
        if r > best_r:
            best_k, best_r = c, r
    return best_k if best_r >= threshold else None


def main() -> None:
    mj = pd.read_csv(MJ_PATH)
    ach = pd.read_csv(ACH_PATH)
    ped = pd.read_csv(PED_PATH)

    # 1. Análisis por género en Mis_juegos.csv
    mj["es_terminado"] = (mj["Estatus"] == "Terminado").astype(int)
    mj["cal_valid"] = mj["Calificacion"].where(mj["Calificacion"] > 0)

    print("=" * 80)
    print("1. PREFERENCIAS POR GÉNERO (Categoria_Humor en Mis_juegos.csv, n=201)")
    print("=" * 80)
    gen_stats = mj.groupby("Categoria_Humor").agg(
        n=("ID_Juego", "count"),
        pct_terminado=("es_terminado", lambda s: s.mean() * 100),
        completado_medio=("Completado_Pct", lambda s: s.mean() * 100),
        calif_media=("cal_valid", "mean"),
        n_calificados=("cal_valid", "count"),
        duracion_med=("Duracion_Hrs", "median"),
        costo_total=("Costo", "sum"),
        costo_medio=("Costo", "mean"),
    ).sort_values("n", ascending=False)
    print(gen_stats.round(2).to_string())

    # Pruebas estadísticas entre géneros
    groups_comp = [g["Completado_Pct"].values for _, g in mj.groupby("Categoria_Humor")]
    kw_comp, p_comp = stats.kruskal(*groups_comp)
    groups_cal = [g["cal_valid"].dropna().values for _, g in mj.groupby("Categoria_Humor") if g["cal_valid"].notna().sum() >= 3]
    kw_cal, p_cal = stats.kruskal(*groups_cal)
    print(f"\nKruskal-Wallis Completado_Pct entre géneros: H={kw_comp:.3f}, p={p_comp:.4f}")
    print(f"Kruskal-Wallis Calificacion (>0) entre géneros: H={kw_cal:.3f}, p={p_cal:.4f}")

    # 2. Construir lista unificada (Mis_juegos + achivements + pedidos de juegos)
    mj["key"] = mj["Nombre"].apply(clean_title)
    mj_keys = mj["key"].tolist()

    ach["UnlockLocal"] = pd.to_datetime(ach["UnlockDate"], utc=True).dt.tz_convert("America/Mexico_City")
    ach["key_raw"] = ach["GameName"].apply(clean_title)
    ach["key"] = ach["key_raw"].apply(lambda k: match_key(k, mj_keys) or k)

    g_ach = ach.groupby("key", as_index=False).agg(
        GameName_Xbox=("GameName", "first"),
        n_logros=("AchievementName", "count"),
        gamerscore=("Gamerscore", "sum"),
        taratio_max=("TARatio", "max"),
        active_days=("UnlockLocal", lambda s: s.dt.date.nunique()),
        last_played=("UnlockLocal", "max"),
    )

    ped_games = ped[~ped["Titulo"].str.contains("game pass", case=False, na=False)].copy()
    ped_games["key_raw"] = ped_games["Titulo"].apply(clean_title)
    all_known_keys = list(set(mj_keys) | set(g_ach["key"]))
    ped_games["key"] = ped_games["key_raw"].apply(lambda k: match_key(k, all_known_keys) or k)
    g_ped = ped_games.groupby("key", as_index=False).agg(
        Titulo_Pedido=("Titulo", "first"),
        gasto_pedidos=("Amount", "sum"),
        ultima_compra=("Fecha", "max"),
    )

    # Outer merge de las 3 fuentes
    unified = mj[["key", "ID_Juego", "Nombre", "Consola", "Categoria_Humor", "Duracion_Hrs", "Completado_Pct", "Estatus", "Costo", "Calificacion"]].merge(
        g_ach, on="key", how="outer"
    ).merge(g_ped, on="key", how="outer")

    unified["Juego"] = unified["Nombre"].fillna(unified["GameName_Xbox"]).fillna(unified["Titulo_Pedido"])
    unified["En_Mis_Juegos"] = unified["ID_Juego"].notna()
    unified["Tiene_Logros_Xbox"] = unified["n_logros"].notna()
    unified["En_Pedidos"] = unified["Titulo_Pedido"].notna()
    unified = unified.sort_values(by=["En_Mis_Juegos", "n_logros", "gasto_pedidos"], ascending=[False, False, False]).reset_index(drop=True)

    cols_out = [
        "Juego", "Consola", "Categoria_Humor", "Estatus", "Completado_Pct", "Calificacion",
        "Duracion_Hrs", "Costo", "n_logros", "gamerscore", "taratio_max", "active_days",
        "gasto_pedidos", "ultima_compra", "En_Mis_Juegos", "Tiene_Logros_Xbox", "En_Pedidos",
    ]
    unified[cols_out].to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print(f"2. LISTA UNIFICADA EXPORTADA: {OUT_PATH.name} ({len(unified)} juegos únicos)")
    print("=" * 80)
    print(f"En Mis_juegos.csv: {unified['En_Mis_Juegos'].sum()}")
    print(f"Solo en Logros Xbox (no en Mis_juegos): {(~unified['En_Mis_Juegos'] & unified['Tiene_Logros_Xbox']).sum()}")
    print(f"Solo en Pedidos (no en Mis_juegos ni Logros): {(~unified['En_Mis_Juegos'] & ~unified['Tiene_Logros_Xbox'] & unified['En_Pedidos']).sum()}")
    print(f"Sin género asignado (para enriquecer con RAWG/IGDB): {unified['Categoria_Humor'].isna().sum()}")


if __name__ == "__main__":
    main()
