"""Fetch GitHub repositories, inspect metadata/READMEs, verify GitHub Pages, and export DataFrame."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
ENRICHED_PATH = BASE_DIR / "repos_enriched.json"
DESCRIPTIONS_PATH = BASE_DIR / "ai_descriptions.json"
CSV_PATH = BASE_DIR / "repos_analysis.csv"
XLSX_PATH = BASE_DIR / "repos_analysis.xlsx"


def get_gh_token() -> str:
    """Return the active GitHub CLI token."""
    return subprocess.check_output(["gh", "auth", "token"], text=True).strip()


def make_session(token: str) -> requests.Session:
    """Create a configured requests Session for the GitHub REST API."""
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "github-projects-analyzer",
        }
    )
    return session


def fetch_all_owned_repos(session: requests.Session) -> list[dict[str, Any]]:
    """Fetch all repositories owned by the authenticated user."""
    repos: list[dict[str, Any]] = []
    page = 1
    while True:
        resp = session.get(
            "https://api.github.com/user/repos",
            params={"per_page": 100, "page": page, "affiliation": "owner", "sort": "updated"},
            timeout=20,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        repos.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return repos


def fetch_readme(session: requests.Session, full_name: str) -> str:
    """Fetch and decode the repository README, returning up to 2000 chars."""
    resp = session.get(f"https://api.github.com/repos/{full_name}/readme", timeout=15)
    if resp.status_code != 200:
        return ""
    data = resp.json()
    content = data.get("content", "")
    if data.get("encoding") == "base64" and content:
        try:
            decoded = base64.b64decode(content).decode("utf-8", errors="replace")
            return decoded[:2000]
        except Exception:
            return ""
    return ""


def fetch_top_files(session: requests.Session, full_name: str) -> list[str]:
    """Fetch the top-level file and folder names of a repository."""
    resp = session.get(f"https://api.github.com/repos/{full_name}/contents", timeout=15)
    if resp.status_code != 200:
        return []
    items = resp.json()
    if not isinstance(items, list):
        return []
    return [f"{item['name']}/" if item.get("type") == "dir" else item["name"] for item in items[:30]]


def check_github_pages(
    session: requests.Session, full_name: str, has_pages: bool
) -> dict[str, Any]:
    """Check GitHub Pages configuration and live HTTP availability."""
    if not has_pages:
        return {
            "pages_url": None,
            "pages_build_status": None,
            "pages_available": None,
            "pages_status_code": None,
        }

    pages_url: str | None = None
    pages_build_status: str | None = None

    resp = session.get(f"https://api.github.com/repos/{full_name}/pages", timeout=15)
    if resp.status_code == 200:
        pdata = resp.json()
        pages_url = pdata.get("html_url")
        pages_build_status = pdata.get("status")
    else:
        owner, repo = full_name.split("/", 1)
        pages_url = f"https://{owner}.github.io/{repo}/"

    available = False
    status_code: int | None = None
    if pages_url:
        try:
            site_resp = requests.get(pages_url, timeout=12, allow_redirects=True)
            status_code = site_resp.status_code
            available = 200 <= status_code < 400
        except requests.RequestException:
            available = False

    return {
        "pages_url": pages_url,
        "pages_build_status": pages_build_status,
        "pages_available": available,
        "pages_status_code": status_code,
    }


def enrich_repo(token: str, repo: dict[str, Any]) -> dict[str, Any]:
    """Enrich a single repository dict with README, top files, and Pages check."""
    session = make_session(token)
    full_name = repo["full_name"]
    has_pages = bool(repo.get("has_pages", False))

    readme_snippet = fetch_readme(session, full_name)
    top_files = fetch_top_files(session, full_name)
    pages_info = check_github_pages(session, full_name, has_pages)

    return {
        "name": repo["name"],
        "full_name": full_name,
        "html_url": repo["html_url"],
        "visibility": repo.get("visibility", "private" if repo.get("private") else "public"),
        "is_fork": bool(repo.get("fork", False)),
        "archived": bool(repo.get("archived", False)),
        "language": repo.get("language"),
        "topics": repo.get("topics", []),
        "user_description": repo.get("description"),
        "default_branch": repo.get("default_branch"),
        "stargazers_count": repo.get("stargazers_count", 0),
        "forks_count": repo.get("forks_count", 0),
        "has_pages": has_pages,
        **pages_info,
        "updated_at": repo.get("updated_at"),
        "created_at": repo.get("created_at"),
        "top_files": top_files,
        "readme_snippet": readme_snippet,
    }


def build_dataframe(enriched: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the final pandas DataFrame, merging AI descriptions if available."""
    ai_descriptions: dict[str, str] = {}
    if DESCRIPTIONS_PATH.exists():
        ai_descriptions = json.loads(DESCRIPTIONS_PATH.read_text(encoding="utf-8"))

    rows = []
    for item in enriched:
        rows.append(
            {
                "name": item["name"],
                "html_url": item["html_url"],
                "visibility": item["visibility"],
                "is_fork": item["is_fork"],
                "archived": item["archived"],
                "language": item["language"],
                "topics": ", ".join(item["topics"]) if item["topics"] else "",
                "user_description": item["user_description"] or "",
                "ai_description": ai_descriptions.get(item["name"], ""),
                "has_pages": item["has_pages"],
                "pages_url": item["pages_url"],
                "pages_build_status": item["pages_build_status"],
                "pages_available": item["pages_available"],
                "pages_status_code": item["pages_status_code"],
                "default_branch": item["default_branch"],
                "stargazers_count": item["stargazers_count"],
                "forks_count": item["forks_count"],
                "updated_at": item["updated_at"],
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df["updated_at"] = pd.to_datetime(df["updated_at"])
        df = df.sort_values(by="updated_at", ascending=False).reset_index(drop=True)
    return df


def main() -> None:
    if "--from-cache" in sys.argv and ENRICHED_PATH.exists():
        enriched = json.loads(ENRICHED_PATH.read_text(encoding="utf-8"))
        print(f"Cargados {len(enriched)} repositorios desde {ENRICHED_PATH.name}")
    else:
        token = get_gh_token()
        session = make_session(token)

        print("Obteniendo lista de repositorios...")
        raw_repos = fetch_all_owned_repos(session)
        print(f"Repositorios encontrados: {len(raw_repos)}")

        enriched = []
        with ThreadPoolExecutor(max_workers=10) as pool:
            futures = {pool.submit(enrich_repo, token, repo): repo["name"] for repo in raw_repos}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    enriched.append(future.result())
                except Exception as exc:
                    print(f"Error procesando {name}: {exc}")

        enriched.sort(key=lambda r: r.get("updated_at") or "", reverse=True)
        ENRICHED_PATH.write_text(json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Metadatos enriquecidos guardados en {ENRICHED_PATH.name}")

    df = build_dataframe(enriched)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

    df_excel = df.copy()
    if "updated_at" in df_excel.columns and pd.api.types.is_datetime64_any_dtype(df_excel["updated_at"]):
        df_excel["updated_at"] = df_excel["updated_at"].dt.tz_localize(None)
    df_excel.to_excel(XLSX_PATH, index=False)

    print(f"Exportado: {CSV_PATH.name} y {XLSX_PATH.name} ({len(df)} filas)")
    pages_df = df[df["has_pages"]]
    print(f"Repositorios con GitHub Pages: {len(pages_df)}")
    if not pages_df.empty:
        print(pages_df[["name", "pages_url", "pages_available", "pages_status_code"]].to_string(index=False))


if __name__ == "__main__":
    main()
