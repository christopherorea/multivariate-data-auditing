"""Enriquece juegos_unificados.csv con metadatos de RAWG (géneros, tags, Metacritic, lanzamiento)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import time
from typing import Any

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
BRONZE_DIR = BASE_DIR / "bronze"
SILVER_DIR = BASE_DIR / "silver"
ENV_PATH = BASE_DIR / ".env"
IN_PATH = SILVER_DIR / "juegos_unificados.csv"
CACHE_PATH = BRONZE_DIR / "rawg_cache.json"
OUT_PATH = SILVER_DIR / "juegos_unificados_rawg.csv"


def load_rawg_key() -> str:
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("RAWG_API="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("No se encontró RAWG_API en .env")


def clean_query(name: str) -> str:
    s = re.sub(r"\(xbox one\)|\(xbox series x\|s\)|\(pc\)|xbox", "", str(name), flags=re.I)
    s = re.sub(r"[®™]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def fetch_rawg_game(api_key: str, game_name: str) -> dict[str, Any]:
    q = clean_query(game_name)
    url = "https://api.rawg.io/api/games"
    for attempt in range(3):
        try:
            resp = requests.get(
                url,
                params={"key": api_key, "search": q, "page_size": 5},
                timeout=15,
            )
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code != 200:
                return {"query": game_name, "matched": False}
            results = resp.json().get("results", [])
            if not results:
                return {"query": game_name, "matched": False}

            # Elegir mejor coincidencia por similitud de nombre (o el primero si es bueno)
            best = results[0]
            best_score = 0.0
            q_low = q.lower()
            for r in results:
                r_name = (r.get("name") or "").lower()
                sim = SequenceMatcher(None, q_low, r_name).ratio()
                if q_low == r_name:
                    best = r
                    best_score = 1.0
                    break
                if sim > best_score:
                    best_score = sim
                    best = r

            genres = [g["name"] for g in (best.get("genres") or [])]
            tags = [t["name"] for t in (best.get("tags") or []) if t.get("language") == "eng"][:8]
            released = best.get("released") or ""
            return {
                "query": game_name,
                "matched": True,
                "match_sim": round(best_score, 3),
                "rawg_id": best.get("id"),
                "rawg_name": best.get("name"),
                "rawg_released": released,
                "rawg_year": int(released[:4]) if len(released) >= 4 and released[:4].isdigit() else None,
                "rawg_metacritic": best.get("metacritic"),
                "rawg_rating": best.get("rating"),
                "rawg_ratings_count": best.get("ratings_count"),
                "rawg_playtime": best.get("playtime"),
                "rawg_primary_genre": genres[0] if genres else None,
                "rawg_genres": ", ".join(genres),
                "rawg_tags": ", ".join(tags),
            }
        except requests.RequestException:
            time.sleep(1.0)
    return {"query": game_name, "matched": False}


def main() -> None:
    api_key = load_rawg_key()
    df = pd.read_csv(IN_PATH)
    games = df["Juego"].dropna().unique().tolist()

    cache: dict[str, dict[str, Any]] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    to_fetch = [g for g in games if g not in cache or not cache[g].get("matched")]
    print(f"Total juegos: {len(games)} | En caché: {len(games) - len(to_fetch)} | Por consultar: {len(to_fetch)}")

    if to_fetch:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(fetch_rawg_game, api_key, g): g for g in to_fetch}
            done = 0
            for fut in as_completed(futures):
                g = futures[fut]
                cache[g] = fut.result()
                done += 1
                if done % 50 == 0 or done == len(to_fetch):
                    print(f"  Progreso: {done}/{len(to_fetch)}")

        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    enrich_df = pd.DataFrame([cache[g] for g in df["Juego"]])
    cols_keep = [
        "rawg_name", "match_sim", "rawg_year", "rawg_metacritic", "rawg_rating",
        "rawg_ratings_count", "rawg_playtime", "rawg_primary_genre", "rawg_genres", "rawg_tags",
    ]
    merged = pd.concat([df, enrich_df[cols_keep]], axis=1)
    merged.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Exportado {OUT_PATH.name}: {len(merged)} filas | Con género RAWG: {merged['rawg_primary_genre'].notna().sum()} | Con Metacritic: {merged['rawg_metacritic'].notna().sum()}")


if __name__ == "__main__":
    main()
