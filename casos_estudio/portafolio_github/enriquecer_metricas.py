"""Enriquece repos_enriched.json con commits reales, tamaño (KB), lenguajes y señales de ingeniería."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import subprocess
from typing import Any

import requests

BASE_DIR = Path(__file__).resolve().parent
ENRICHED_PATH = BASE_DIR / "repos_enriched.json"
OUT_PATH = BASE_DIR / "repos_metrics.json"


def get_gh_token() -> str:
    return subprocess.check_output(["gh", "auth", "token"], text=True).strip()


def make_session(token: str) -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "github-projects-analyzer",
        }
    )
    return s


def fetch_commit_count(session: requests.Session, full_name: str) -> int:
    resp = session.get(
        f"https://api.github.com/repos/{full_name}/commits",
        params={"per_page": 1},
        timeout=15,
    )
    if resp.status_code != 200:
        return 0
    link = resp.headers.get("Link", "")
    m = re.search(r'[?&]page=(\d+)>;\s*rel="last"', link)
    if m:
        return int(m.group(1))
    data = resp.json()
    return len(data) if isinstance(data, list) else 0


def fetch_languages(session: requests.Session, full_name: str) -> dict[str, int]:
    resp = session.get(f"https://api.github.com/repos/{full_name}/languages", timeout=15)
    if resp.status_code != 200:
        return {}
    return resp.json()


def main() -> None:
    token = get_gh_token()
    session = make_session(token)

    # 1. Traer size_kb directo de /user/repos
    raw_map: dict[str, dict[str, Any]] = {}
    page = 1
    while True:
        r = session.get(
            "https://api.github.com/user/repos",
            params={"per_page": 100, "page": page, "affiliation": "owner"},
            timeout=20,
        )
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        for item in batch:
            raw_map[item["full_name"]] = item
        if len(batch) < 100:
            break
        page += 1

    enriched = json.loads(ENRICHED_PATH.read_text(encoding="utf-8"))

    def process_one(repo: dict[str, Any]) -> dict[str, Any]:
        s = make_session(token)
        fn = repo["full_name"]
        commits = fetch_commit_count(s, fn)
        langs = fetch_languages(s, fn)
        raw_info = raw_map.get(fn, {})
        top_files = [f.lower() for f in (repo.get("top_files") or [])]

        return {
            "name": repo["name"],
            "full_name": fn,
            "size_kb": int(raw_info.get("size", 0)),
            "commit_count": commits,
            "n_languages": len(langs),
            "code_bytes": sum(langs.values()),
            "has_ci": int(".github/" in top_files),
            "has_tests": int(any("test" in f for f in top_files)),
            "has_pkg_manifest": int(
                any(f in top_files for f in ["requirements.txt", "pyproject.toml", "package.json", "build.gradle.kts"])
            ),
        }

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(process_one, r) for r in enriched]
        for fut in as_completed(futs):
            results.append(fut.result())

    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Métricas guardadas en {OUT_PATH.name} ({len(results)} repos)")


if __name__ == "__main__":
    main()
