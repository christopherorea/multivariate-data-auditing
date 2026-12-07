"""Estandariza y consolida el catálogo maestro de juegos (Mis_juegos + achivements + pedidos + RAWG)."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
BRONZE_DIR = BASE_DIR / "bronze"
SILVER_DIR = BASE_DIR / "silver"
MJ_PATH = BRONZE_DIR / "Mis_juegos.csv"
ACH_PATH = BRONZE_DIR / "achivements.csv"
PED_PATH = BRONZE_DIR / "pedidos.csv"
CACHE_PATH = BRONZE_DIR / "rawg_cache.json"
OUT_PATH = SILVER_DIR / "juegos_estandarizados.csv"

# Mapeo explícito de alias, traducciones y DLCs/Upgrades hacia su juego canónico
CANONICAL_MAP = {
    "reserva de black myth wukong": "black myth wukong",
    "wo long fallen dynasty complete edition": "wo long fallen dynasty",
    "metaphor refantazio edición digital del 35 º aniversario de atlus": "metaphor refantazio",
    "metaphor refantazio edición digital del 35.º aniversario de atlus": "metaphor refantazio",
    "like a dragon gaiden el hombre que borró su nombre": "like a dragon gaiden the man who erased his name",
    "like a dragon gaiden": "like a dragon gaiden the man who erased his name",
    "sekiro shadows die twice edición juego del año": "sekiro shadows die twice",
    "sekiro shadows die twice goty edition": "sekiro shadows die twice",
    "sekiro": "sekiro shadows die twice",
    "juegos olímpicos de tokyo 2020 el videojuego oficial": "olympic games tokyo 2020",
    "olympic games tokyo 2020 the official video game": "olympic games tokyo 2020",
    "pase anual de back 4 blood": "back 4 blood",
    "hitman world of assassination part one": "hitman world of assassination",
    "hitman world of assassination deluxe pack": "hitman world of assassination",
    "elden ring shadow of the erdtree": "elden ring",
    "prey mooncrash": "prey",
    "prey 2017": "prey",
    "starfield premium edition upgrade": "starfield",
    "starfield 500 creation credits": "starfield",
    "ninja gaiden 4 preorder standard edition": "ninja gaiden 4",
    "ninja gaiden 4 deluxe edition upgrade": "ninja gaiden 4",
    "devil may cry hd collection & 4se bundle": "devil may cry hd collection",
    "nier automata become as gods edition": "nier automata",
    "nierautomata become as gods edition": "nier automata",
    "nierautomata": "nier automata",
    "star wars battlefront ii edición de celebración": "star wars battlefront ii",
    "doom eternal standard edition": "doom eternal",
    "apex legends pack supercarga de prodigio": "apex legends",
    "fall guys conejito robótico": "fall guys",
    "sunset sarsaparilla bundle": "fallout 76",
    "vault 33 survival pack": "fallout 76",
    "halo the master chief collection": "halo the master chief collection",
    "killer instinct anniversary edition": "killer instinct",
    "the game of life 2 la colección de la vida deluxe": "the game of life 2",
    "minecraft legends": "minecraft legends",
    "minecraft windows": "minecraft",
}

NON_GAME_PATTERNS = [
    r"game pass",
    r"dolby atmos",
    r"csv - 200",
    r"1,000 créditos halo",
]


def normalize_key(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"\(xbox one\)|\(xbox series x\|s\)|\(pc\)|\(windows\)|\(windows 8\)", "", s)
    s = re.sub(r"[®™:\-–—]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s in CANONICAL_MAP:
        return CANONICAL_MAP[s]
    # Quitar sufijos genéricos de edición si no estaba en el mapa
    s_clean = re.sub(
        r"\b(become as gods edition|standard edition|definitive edition|edición definitiva|"
        r"special edition|anniversary edition|deluxe edition|premium edition|complete edition|"
        r"goty edition|edición juego del año|preorder)\b",
        "",
        s,
    )
    s_clean = re.sub(r"\s+", " ", s_clean).strip()
    return CANONICAL_MAP.get(s_clean, s_clean)


def fuzzy_match(k: str, pool: list[str], thr: float = 0.90) -> str:
    if k in pool:
        return k
    best_c, best_r = k, 0.0
    for c in pool:
        r = SequenceMatcher(None, k, c).ratio()
        if r > best_r:
            best_c, best_r = c, r
    return best_c if best_r >= thr else k


def main() -> None:
    mj = pd.read_csv(MJ_PATH)
    ach = pd.read_csv(ACH_PATH)
    ped = pd.read_csv(PED_PATH)
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}

    # 1. Preparar Mis_juegos
    mj["key"] = mj["Nombre"].apply(normalize_key)
    # Conservar Consola para distinguir si mismo juego está en Switch y Xbox (ej. NINJA GAIDEN Σ2)
    mj_keys = mj["key"].unique().tolist()

    # 2. Preparar Achievements (agregado por juego canónico)
    ach["UnlockLocal"] = pd.to_datetime(ach["UnlockDate"], utc=True).dt.tz_convert("America/Mexico_City")
    ach["key"] = ach["GameName"].apply(normalize_key).apply(lambda k: fuzzy_match(k, mj_keys))
    g_ach = ach.groupby("key", as_index=False).agg(
        Nombre_Xbox=("GameName", "first"),
        n_logros=("AchievementName", "count"),
        gamerscore=("Gamerscore", "sum"),
        taratio_max=("TARatio", "max"),
        active_days=("UnlockLocal", lambda s: s.dt.date.nunique()),
        ultimo_logro=("UnlockLocal", lambda s: s.max().strftime("%Y-%m-%d")),
    )

    # 3. Preparar Pedidos (filtrando suscripciones/apps/créditos)
    is_non_game = ped["Titulo"].str.contains("|".join(NON_GAME_PATTERNS), case=False, na=False)
    ped_games = ped[~is_non_game].copy()
    all_keys = list(set(mj_keys) | set(g_ach["key"]))
    ped_games["key"] = ped_games["Titulo"].apply(normalize_key).apply(lambda k: fuzzy_match(k, all_keys))
    g_ped = ped_games.groupby("key", as_index=False).agg(
        Titulo_Pedido=("Titulo", "first"),
        gasto_pedidos=("Amount", "sum"),
        n_compras_pedido=("Amount", "count"),
        ultima_compra=("Fecha", "max"),
    )

    # 4. Unificar (respetando juegos multi-consola en Mis_juegos, pero uniendo Xbox/pedidos por key)
    mj_cols = ["key", "ID_Juego", "Nombre", "Consola", "Propietario", "Categoria_Humor", "Duracion_Hrs", "Completado_Pct", "Estatus", "Costo", "Calificacion"]
    # Separar Switch/2DS de Xbox en Mis_juegos para que los logros de Xbox no se peguen a la versión Switch si está duplicada
    mj_xbox = mj[mj["Consola"] == "Xbox"][mj_cols].merge(g_ach, on="key", how="outer")
    mj_other = mj[mj["Consola"] != "Xbox"][mj_cols].copy()
    for c in ["Nombre_Xbox", "n_logros", "gamerscore", "taratio_max", "active_days", "ultimo_logro"]:
        mj_other[c] = np.nan

    combined = pd.concat([mj_xbox, mj_other], ignore_index=True)
    # Pegar pedidos en la fila correspondiente (priorizando Xbox/Microsoft Store, sin duplicar si hay Switch+Xbox)
    combined = combined.merge(g_ped, on="key", how="outer")

    # Nombre estándar limpio
    combined["Nombre_Estandar"] = (
        combined["Nombre"]
        .fillna(combined["Nombre_Xbox"])
        .fillna(combined["Titulo_Pedido"])
    )
    combined["Consola_Estandar"] = combined["Consola"].fillna("Xbox")
    combined["En_Mis_Juegos"] = combined["ID_Juego"].notna()
    combined["Tiene_Logros_Xbox"] = combined["n_logros"].notna()
    combined["En_Pedidos"] = combined["Titulo_Pedido"].notna()
    combined["Estatus_Estandar"] = combined["Estatus"].fillna("Sin registrar en backlog")

    # Pegar metadatos RAWG solo cuando match_sim >= 0.70 (evitar falsos positivos)
    rawg_rows = []
    for _, row in combined.iterrows():
        candidates = [row.get("Nombre"), row.get("Nombre_Xbox"), row.get("Titulo_Pedido")]
        best_r = None
        for cand in candidates:
            if pd.notna(cand) and str(cand) in cache and cache[str(cand)].get("matched"):
                r = cache[str(cand)]
                if (r.get("match_sim") or 0) >= 0.70:
                    best_r = r
                    break
        rawg_rows.append(
            {
                "rawg_name": best_r.get("rawg_name") if best_r else None,
                "rawg_year": best_r.get("rawg_year") if best_r else None,
                "rawg_metacritic": best_r.get("rawg_metacritic") if best_r else None,
                "rawg_primary_genre": best_r.get("rawg_primary_genre") if best_r else None,
                "rawg_tags": best_r.get("rawg_tags") if best_r else None,
            }
        )
    combined = pd.concat([combined, pd.DataFrame(rawg_rows)], axis=1)

    cols_final = [
        "ID_Juego", "Nombre_Estandar", "Consola_Estandar", "Propietario",
        "Categoria_Humor", "rawg_primary_genre", "Estatus_Estandar",
        "Completado_Pct", "Calificacion", "Duracion_Hrs",
        "Costo", "gasto_pedidos", "ultima_compra",
        "n_logros", "gamerscore", "taratio_max", "active_days", "ultimo_logro",
        "rawg_metacritic", "rawg_year", "rawg_tags",
        "En_Mis_Juegos", "Tiene_Logros_Xbox", "En_Pedidos",
    ]
    final_df = combined[cols_final].sort_values(
        by=["En_Mis_Juegos", "Tiene_Logros_Xbox", "gasto_pedidos"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    final_df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print(f"CATÁLOGO ESTANDARIZADO: {OUT_PATH.name}")
    print("=" * 80)
    print(f"Filas totales (antes 307): {len(final_df)}")
    print(f"  En Mis_juegos.csv: {final_df['En_Mis_Juegos'].sum()}")
    print(f"  Solo Logros Xbox (no en Mis_juegos): {(~final_df['En_Mis_Juegos'] & final_df['Tiene_Logros_Xbox']).sum()}")
    print(f"  Solo Pedidos (no en Mis_juegos ni Logros): {(~final_df['En_Mis_Juegos'] & ~final_df['Tiene_Logros_Xbox'] & final_df['En_Pedidos']).sum()}")
    print(f"  Con género RAWG confiable (match>=0.70): {final_df['rawg_primary_genre'].notna().sum()}")
    print(f"  Con Metacritic confiable (match>=0.70): {final_df['rawg_metacritic'].notna().sum()}")
    print("\nVerificación de los casos que estaban sueltos:")
    check = final_df[final_df["Nombre_Estandar"].str.contains("Control|NieR|Black Myth|Sekiro|Wo Long|Metaphor|Like a Dragon", case=False, na=False)]
    print(check[["Nombre_Estandar", "Consola_Estandar", "Costo", "gasto_pedidos", "n_logros", "En_Mis_Juegos", "En_Pedidos"]].to_string(index=False))


if __name__ == "__main__":
    main()
